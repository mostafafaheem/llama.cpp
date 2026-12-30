#include "../node_context.h"
#include "../op_table.h"
#include "../utils.h"

#include <cmath>
#include <memory>
#include <openvino/op/constant.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/sqrt.hpp>
#include <vector>

namespace ov {
namespace frontend {
namespace ggml {
namespace op {

OutputVector translate_sqr(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto input = process_view_input_new(context, 0);
    auto res = std::make_shared<ov::op::v1::Multiply>(input, input);

    return rename_outputs_with_suffix({res}, context.get_name());
}

OutputVector translate_sqrt(const NodeContext & context) {
    num_inputs_check(context, 1, 1);

    auto input = process_view_input_new(context, 0);
    // Fold Sqrt of a static f32 weight Constant (e.g. BatchNorm variance) in f32 before plugin
    // passes or NPUW block folding can compress small variances to f16 and underflow to zero.
    auto cnst = ov::as_type_ptr<ov::op::v0::Constant>(input.get_node_shared_ptr());
    ov::Shape out_shape;
    if (cnst) {
        out_shape = cnst->get_shape();
    } else if (auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(input.get_node_shared_ptr())) {
        if (input.get_partial_shape().is_static()) {
            cnst = ov::as_type_ptr<ov::op::v0::Constant>(reshape->input_value(0).get_node_shared_ptr());
            out_shape = input.get_shape();
        }
    }
    if (cnst && cnst->get_element_type() == ov::element::f32 &&
        ov::shape_size(cnst->get_shape()) == ov::shape_size(out_shape)) {
        const float * src = cnst->get_data_ptr<float>();
        const size_t n = ov::shape_size(out_shape);
        std::vector<float> vals(n);
        for (size_t i = 0; i < n; ++i) {
            vals[i] = std::sqrt(src[i]);
        }
        auto folded = std::make_shared<ov::op::v0::Constant>(ov::element::f32, out_shape, vals);
        return rename_outputs_with_suffix({folded}, context.get_name());
    }
    auto res = std::make_shared<ov::op::v0::Sqrt>(input);

    return rename_outputs_with_suffix({res}, context.get_name());
}

}  // namespace op
}  // namespace ggml
}  // namespace frontend
}  // namespace ov
