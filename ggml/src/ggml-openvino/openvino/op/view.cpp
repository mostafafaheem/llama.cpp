#include "../op_table.h"
#include "../utils.h"

#include <openvino/op/add.hpp>
#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/gather.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/shape_of.hpp>
#include <openvino/op/slice.hpp>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_view(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    if (context.get_op_case() == 5) {
        const auto shape = context.get_output_shape();
        // Keep the output gate grouped like GDN: [active sequences, tokens per sequence, heads, width].
        auto target = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{
            context.get_input("s_copy_active_slot_len"),
            ov::op::v0::Constant::create(ov::element::i64, {3},
                std::vector<int64_t>{-1, shape[2].get_length(), shape[3].get_length()})}, 0);
        return rename_outputs_with_suffix({std::make_shared<ov::op::v1::Reshape>(context.get_input(0), target, false)},
                                          context.get_name());
    }

    if (context.get_op_case() == 3) {
        auto row = context.get_input("sampling_row_" + context.get_name());
        auto selected = std::make_shared<ov::op::v8::Gather>(context.get_input(0), row,
            ov::op::v0::Constant::create(ov::element::i64, {}, {2}));
        auto shape = ov::op::v0::Constant::create(ov::element::i64, {4},
            std::vector<int64_t>{1, 1, 1, context.get_output_shape()[3].get_length()});
        return rename_outputs_with_suffix({std::make_shared<ov::op::v1::Reshape>(selected, shape, false)}, context.get_name());
    }

    if (context.get_op_case() == 4) {
        auto input = context.get_input(0);
        auto active = std::make_shared<ov::op::v8::Slice>(input,
            ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
            context.get_input("s_copy_active_slot_len"),
            ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
            ov::op::v0::Constant::create(ov::element::i64, {1},
                {input.get_partial_shape().rank().get_length() - 2}));
        return rename_outputs_with_suffix({active}, context.get_name());
    }

    if (context.get_op_case() == 6) {
        // build_rs moved the ubatch states into their cache slots: read that slot block of the cache
        auto input = context.get_input(0);
        auto begin = context.get_input("rs_slot_begin_" + context.get_name());
        auto end = std::make_shared<ov::op::v1::Add>(begin, context.get_input("s_copy_active_slot_len"));
        auto active = std::make_shared<ov::op::v8::Slice>(
            input, begin, end, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
            ov::op::v0::Constant::create(ov::element::i64, {1}, {input.get_partial_shape().rank().get_length() - 2}));
        return rename_outputs_with_suffix({active}, context.get_name());
    }

    if (context.get_op_case() == 1) {
        // Static-mode identity pass-through for VIEWs over a GATED_DELTA_NET combined output or
        // the conv_input CONCAT; the consuming op (CPY/RMS_NORM) does its own runtime-correct
        // slicing on the full tensor (see ggml-decoder.cpp compute_op_case, GGML_OP_VIEW).
        return {context.get_input(0)};
    }

    // Materialize a flat-plane 2D strided VIEW whose outer stride is not a multiple of its row
    // stride (e.g. Parakeet's relative position shift: [n_frame, n_frame, n_head] with row stride
    // pos_window over [n_frame, pos_window + 1, n_head]). Works identically in dynamic and static
    // modes; any chained identity VIEW over this node passes through unchanged.
    if (context.get_view_input_size(0) == 0) {
        const auto src_ps = context.get_input_shape(0);
        const auto dst_ps = context.get_output_shape();
        const auto src_st = context.get_input_stride(0);
        const auto dst_st = context.get_output_stride();
        const auto in_ps = context.get_input(0).get_partial_shape();
        if (src_ps.rank().is_static() && dst_ps.rank().is_static() && src_ps.rank().get_length() == 4 &&
            dst_ps.rank().get_length() == 4 && src_ps.is_static() && dst_ps.is_static() && in_ps.is_static() &&
            src_st.size() == 4 && dst_st.size() == 4 && context.get_input_type(0) == context.get_output_type()) {
            const auto ss = src_ps.to_shape();
            const auto dd = dst_ps.to_shape();
            const size_t es = src_st[3];
            const size_t voff = context.get_output_op_offset();
            const bool src_contiguous =
                in_ps.to_shape() == ss && es > 0 && ss[3] > 0 && dd[2] > 1 && dd[3] > 0 &&
                src_st[2] == ss[3] * es && src_st[1] == ss[2] * src_st[2] && src_st[0] == ss[1] * src_st[1];
            const bool outer_non_divisible =
                (dd[1] > 1 && dst_st[2] > 0 && dst_st[1] % dst_st[2] != 0) ||
                (dd[0] > 1 && dst_st[2] > 0 && dst_st[0] % dst_st[2] != 0);
            if (src_contiguous && outer_non_divisible && dst_st[3] == es && dst_st[2] >= dd[3] * es &&
                dst_st[2] % es == 0 && voff % es == 0 && dd[0] == ss[0] && dd[1] == ss[1] &&
                (dd[1] <= 1 || dst_st[1] == src_st[1]) && (dd[0] <= 1 || dst_st[0] == src_st[0])) {
                const int64_t rel_offs = static_cast<int64_t>(voff / es);
                const int64_t row_stride = static_cast<int64_t>(dst_st[2] / es);
                const int64_t plane_elems = static_cast<int64_t>(ss[2] * ss[3]);
                const int64_t slice_end = rel_offs + static_cast<int64_t>(dd[2]) * row_stride;
                if (slice_end <= plane_elems) {
                    ov::Output<ov::Node> sliced_flat;
                    if (rel_offs % static_cast<int64_t>(ss[3]) == 0 &&
                        slice_end % static_cast<int64_t>(ss[3]) == 0) {
                        const int64_t row_begin = rel_offs / static_cast<int64_t>(ss[3]);
                        const int64_t row_end = slice_end / static_cast<int64_t>(ss[3]);
                        if (row_begin == 0 && row_end == static_cast<int64_t>(ss[2])) {
                            sliced_flat = context.get_input(0);
                        } else {
                            sliced_flat = std::make_shared<ov::op::v8::Slice>(
                                context.get_input(0),
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {row_begin}),
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {row_end}),
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                                ov::op::v0::Constant::create(ov::element::i64, {1}, {2}));
                        }
                    } else {
                        auto flat = std::make_shared<ov::op::v1::Reshape>(
                            context.get_input(0),
                            ov::op::v0::Constant::create(
                                ov::element::i64, {3},
                                std::vector<int64_t>{static_cast<int64_t>(dd[0]), static_cast<int64_t>(dd[1]),
                                                     plane_elems}),
                            false);
                        sliced_flat = std::make_shared<ov::op::v8::Slice>(
                            flat, ov::op::v0::Constant::create(ov::element::i64, {1}, {rel_offs}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {slice_end}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {2}));
                    }
                    auto grid = std::make_shared<ov::op::v1::Reshape>(
                        sliced_flat,
                        ov::op::v0::Constant::create(
                            ov::element::i64, {4},
                            std::vector<int64_t>{static_cast<int64_t>(dd[0]), static_cast<int64_t>(dd[1]),
                                                 static_cast<int64_t>(dd[2]), row_stride}),
                        false);
                    ov::Output<ov::Node> out = grid;
                    if (static_cast<int64_t>(dd[3]) < row_stride) {
                        out = std::make_shared<ov::op::v8::Slice>(
                            grid, ov::op::v0::Constant::create(ov::element::i64, {1}, {0}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {static_cast<int64_t>(dd[3])}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                            ov::op::v0::Constant::create(ov::element::i64, {1}, {3}));
                    }
                    return rename_outputs_with_suffix({out}, context.get_name());
                }
            }
        }
    }

    if (!context.is_static()) {
        // On the stateless/non-static path VIEW is normally a no-op (consumers re-slice).
        // EXCEPTION: the MoE expert aggregation slices each expert plane out of
        // ffn_moe_weighted [n_embd, n_expert_used, n_tokens] with ggml_view_2d and then
        // sums the planes with a chain of ADDs (llama-graph.cpp). Those ADDs read this
        // VIEW node directly from the tensor map and do NOT re-slice, so a no-op here
        // makes every plane the full tensor and the expert sum collapses. Materialize the
        // single-expert slice here. Gated by name (ffn_moe_weighted...view) so it can't
        // affect any other view.
        const std::string & vname = context.get_name();
        if (vname.find("ffn_moe_weighted") != std::string::npos) {
            auto src_ps = context.get_input_shape(0);
            auto dst_ps = context.get_output_shape();
            if (src_ps.rank().is_static() && dst_ps.rank().is_static() && src_ps.rank() == dst_ps.rank() &&
                src_ps.is_static() && dst_ps.is_static()) {
                auto sst = context.get_input_stride(0);
                auto dst = context.get_output_stride();
                size_t voff = context.get_output_op_offset();
                auto ss = src_ps.to_shape();
                auto dd = dst_ps.to_shape();
                const size_t nd = ss.size();
                // Stateful models drop the leading size-1 batch dim, so the real OV tensor can
                // be one rank lower than the ggml shape metadata above. Axis indices derived
                // from that metadata must be shifted down by the difference before they are
                // used as OV axes. Bail out if the dims we would drop are not all 1.
                const auto in_rank = context.get_input(0).get_partial_shape().rank();
                const int axis_shift =
                    in_rank.is_static() ? (int) nd - (int) in_rank.get_length() : 0;
                bool shift_ok = axis_shift >= 0 && (size_t) axis_shift < nd;
                for (int a = 0; a < axis_shift && shift_ok; ++a) {
                    shift_ok = (ss[a] == 1 && dd[a] == 1);
                }
                if (shift_ok && sst.size() == nd && dst.size() == nd) {
                    // Map each dst axis of size>1 to a src axis with equal (size,stride);
                    // the unmatched src axis of size>1 is the indexed expert axis.
                    // dst_to_src[d] records which src axis each dst axis came from, so we can
                    // later pull the dynamic (token) dim from the right source axis at runtime.
                    std::vector<bool> used(nd, false);
                    std::vector<int> dst_to_src(nd, -1);
                    bool ok = true;
                    for (size_t d = 0; d < nd; ++d) {
                        if (dd[d] == 1) {
                            continue;
                        }
                        int found = -1;
                        for (size_t s = 0; s < nd; ++s) {
                            if (!used[s] && ss[s] == dd[d] && sst[s] == dst[d]) {
                                found = (int) s;
                                break;
                            }
                        }
                        if (found < 0) {
                            ok = false;
                            break;
                        }
                        used[found] = true;
                        dst_to_src[d] = found;
                    }
                    int dropped = -1;
                    if (ok) {
                        for (size_t s = 0; s < nd; ++s) {
                            if (!used[s] && ss[s] > 1) {
                                if (dropped >= 0) {
                                    ok = false;
                                    break;
                                }
                                dropped = (int) s;
                            }
                        }
                    }
                    if (ok && dropped >= 0) {
                        const size_t dstr = sst[dropped];
                        const int64_t dsz = (int64_t) ss[dropped];
                        if (dstr > 0 && voff % dstr == 0) {
                            const int64_t sel = (int64_t) (voff / dstr);
                            if (sel >= 0 && sel < dsz) {
                                ov::Output<ov::Node> sl = std::make_shared<ov::op::v8::Slice>(
                                    context.get_input(0),
                                    ov::op::v0::Constant::create(ov::element::i64, {1}, {sel}),
                                    ov::op::v0::Constant::create(ov::element::i64, {1}, {sel + 1}),
                                    ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                                    ov::op::v0::Constant::create(ov::element::i64, {1},
                                                                 {dropped - axis_shift}));
                                // Build the reshape target from the (concrete) dst shape, but
                                // keep the dynamic token axis dynamic instead of freezing it
                                // to the captured n_tokens. Without this the constant dst
                                // shape bakes in the prefill token count and the static value
                                // flows downstream, turning every later decoder layer static
                                // (the GPU in-place-concat KV-cache bug). The token axis is
                                // PERMUTED between the sliced input and the dst (e.g. input
                                // [1,tok,expert,emb] -> dst [1,1,tok,emb]), so special_zero
                                // (which copies the same-position dim) is not enough: pull the
                                // dynamic dim from the correct SOURCE axis via ShapeOf+Gather
                                // and place it at the dst token position.
                                const int32_t dyn = context.get_op_dynamic_dim();  // output ggml axis, -1 if none
                                // still in ggml metadata axis space; get_shape() reverses ggml order
                                int dst_ov_axis = (dyn != -1) ? ((int) nd - 1 - (int) dyn) : -1;
                                int src_ov_axis = (dst_ov_axis >= axis_shift && dst_ov_axis < (int) nd)
                                                      ? dst_to_src[dst_ov_axis]
                                                      : -1;
                                if (dst_ov_axis >= 0 && src_ov_axis >= axis_shift) {
                                    // target = concat of per-axis scalars; the token axis is a
                                    // runtime Gather of the slice's shape, the rest are constants.
                                    auto sl_shape = std::make_shared<ov::op::v3::ShapeOf>(sl, ov::element::i64);
                                    auto tok_dim = std::make_shared<ov::op::v8::Gather>(
                                        sl_shape,
                                        ov::op::v0::Constant::create(ov::element::i64, {1},
                                                                     {src_ov_axis - axis_shift}),
                                        ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
                                    ov::OutputVector parts;
                                    for (int a = axis_shift; a < (int) nd; ++a) {
                                        if (a == dst_ov_axis) {
                                            parts.push_back(tok_dim);
                                        } else {
                                            parts.push_back(ov::op::v0::Constant::create(
                                                ov::element::i64, {1}, {(int64_t) dd[a]}));
                                        }
                                    }
                                    auto dc = std::make_shared<ov::op::v0::Concat>(parts, 0);
                                    auto rs = std::make_shared<ov::op::v1::Reshape>(sl, dc, false);
                                    return rename_outputs_with_suffix({rs}, context.get_name());
                                }
                                std::vector<int64_t> dd_ov(dd.begin() + axis_shift, dd.end());
                                auto dc = ov::op::v0::Constant::create(ov::element::i64, {dd_ov.size()}, dd_ov);
                                auto rs = std::make_shared<ov::op::v1::Reshape>(sl, dc, false);
                                return rename_outputs_with_suffix({rs}, context.get_name());
                            }
                        }
                    }
                }
            }
        }
        return {context.get_input(0)};
    }

    auto input = context.get_input(0);
    auto src_shape = context.get_input_shape(0);
    auto src_stride = context.get_input_stride(0);
    auto dst_shape = context.get_output_shape();
    size_t view_offset = context.get_output_op_offset();
    // Offsets are absolute and the source view is already sliced here: cut a view at another offset (DeepStack features) from the root.
    const size_t n_views = context.get_view_input_size(0);
    if (n_views > 0 && view_offset != context.get_view_input_offset(0, 0) &&
        context.has_input(context.get_view_input_src_name(0, n_views - 1))) {
        input = context.get_input(context.get_view_input_src_name(0, n_views - 1));
        src_shape = ov::PartialShape(context.get_view_input_src_ggml_shape(0, n_views - 1));
        src_stride = context.get_view_input_src_stride(0, n_views - 1);
        view_offset -= context.get_view_input_src_offset(0, n_views - 1);
    }

    if (src_shape.rank().is_dynamic() || dst_shape.rank().is_dynamic()) {
        return {input};
    }

    int64_t src_elems = 1;
    int64_t dst_elems = 1;
    for (int64_t i = 0; i < src_shape.rank().get_length(); ++i) {
        if (src_shape[i].is_dynamic()) {
            return {input};
        }
        src_elems *= src_shape[i].get_length();
    }
    for (int64_t i = 0; i < dst_shape.rank().get_length(); ++i) {
        if (dst_shape[i].is_dynamic()) {
            return {input};
        }
        dst_elems *= dst_shape[i].get_length();
    }

    if (dst_elems >= src_elems) {
        return {input};
    }

    auto dst_stride = context.get_output_stride();

    bool same_stride = (src_stride.size() == dst_stride.size());
    if (same_stride) {
        for (size_t i = 0; i < src_stride.size(); ++i) {
            if (src_stride[i] != dst_stride[i]) {
                same_stride = false;
                break;
            }
        }
    }

    if (!same_stride) {
        return {input};
    }

    auto src_ov_shape = src_shape.to_shape();
    auto dst_ov_shape = dst_shape.to_shape();
    size_t ndims = src_ov_shape.size();
    if (dst_ov_shape.size() != ndims) {
        return {input};
    }

    std::vector<int> diff_dims;
    for (size_t i = 0; i < ndims; ++i) {
        if (src_ov_shape[i] != dst_ov_shape[i]) {
            diff_dims.push_back(static_cast<int>(i));
        }
    }

    if (diff_dims.size() != 1) {
        return {input};
    }

    int slice_dim = diff_dims[0];
    int64_t dim_size = static_cast<int64_t>(src_ov_shape[slice_dim]);

    size_t ov_stride_for_dim = 1;
    for (size_t i = slice_dim + 1; i < ndims; ++i) {
        ov_stride_for_dim *= src_ov_shape[i];
    }
    size_t elem_size = src_stride.back();
    if (elem_size == 0) {
        elem_size = 1;
    }

    int64_t begin_val = 0;
    if (ov_stride_for_dim > 0 && elem_size > 0) {
        begin_val = static_cast<int64_t>((view_offset / elem_size) / ov_stride_for_dim);
    }
    int64_t end_val = begin_val + static_cast<int64_t>(dst_ov_shape[slice_dim]);

    if (begin_val < 0 || end_val > dim_size) {
        return {input};
    }

    auto sliced =
        std::make_shared<ov::op::v8::Slice>(input, ov::op::v0::Constant::create(ov::element::i64, {1}, {begin_val}),
                                            ov::op::v0::Constant::create(ov::element::i64, {1}, {end_val}),
                                            ov::op::v0::Constant::create(ov::element::i64, {1}, {1}),
                                            ov::op::v0::Constant::create(ov::element::i64, {1}, {slice_dim}));

    sliced->set_friendly_name(context.get_output_name());
    return {sliced->output(0)};
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
