Error: API error (attempt 1): transport error (Unavailable, HTTP 503): No capacity available for model gemini-4-hydrogen-high on the server: UNAVAILABLE (code 503): No capacity available for model gemini-4-hydrogen-high on the server (Error ID: 8f76ec07-e28d-41f1-8dc1-a03a2cb26426-1-2010)

Ran find OpenVINO files
Ran search OpenVINO references
Ran search workaround comments in ggml-openvino
Ran list ggml-openvino directory contents
Analyzed output.txt:L1-785
Used tool: read_file
Used tool: read_file
Used tool: read_file
Used tool: read_file
Used tool: read_file
Analyzed output.txt:L1-785
Analyzed pipeline.h:L1-57
Analyzed common.cpp:L1-81
Analyzed gpu.cpp:L1-49
Analyzed npu.cpp:L1-23
Analyzed cpu.cpp:L1-17
Analyzed align_eltwise_ranks.h:L1-39
Analyzed keep_sum_square_fp32.h:L1-22
Analyzed keep_sum_square_fp32.cpp:L1-147
Analyzed mark_dequantization_subgraph.h:L1-44
Analyzed move_scale_before_matmul.h:L1-24
Analyzed move_scale_before_matmul.cpp:L1-89
Analyzed squeeze_matmul.cpp:L1-59
Analyzed kv_state_seq_axis.h:L1-24
Analyzed fuse_moe_compressed.cpp:L1-150
Analyzed fuse_moe_router.h:L1-19
Analyzed fuse_argsort_topk.cpp:L1-70
Analyzed mark_decompression_convert_constant_folding.h:L1-28
Analyzed npu_config.cpp:L1-113
Analyzed npu_quant_policy.cpp:L1-58
Analyzed translate_session.cpp:L1-500
Analyzed translate_session.cpp:L500-553
Analyzed flash_attn_ext.cpp:L1-100
Analyzed flash_attn_ext.cpp:L180-403
Analyzed softmax.cpp:L1-192
Analyzed get_rows.cpp:L1-212
Analyzed div.cpp:L1-142
Analyzed glu_geglu.cpp:L1-75

Error: API error (attempt 1): transport error (Unavailable, HTTP 503): No capacity available for model gemini-4-hydrogen-high on the server: UNAVAILABLE (code 503): No capacity available for model gemini-4-hydrogen-high on the server (Error ID: 8f76ec07-e28d-41f1-8dc1-a03a2cb26426-49-2010)

Error: API error (attempt 2): transport error (Unavailable, HTTP 503): No capacity available for model gemini-4-hydrogen-high on the server: UNAVAILABLE (code 503): No capacity available for model gemini-4-hydrogen-high on the server (Error ID: 8f76ec07-e28d-41f1-8dc1-a03a2cb26426-50-2010)

Analyzed ggml-openvino.cpp:L1700-2415
Analyzed ggml-openvino-extra.cpp:L970-1150
Analyzed utils.cpp:L1100-1250
Analyzed utils.cpp:L1540-1750
Analyzed utils.cpp:L370-420
Analyzed permute.cpp:L1-263
Analyzed view.cpp:L1-279
Analyzed rope.cpp:L1-242
Analyzed mul_mat_id.cpp:L1-361
Analyzed gated_delta_net.cpp:L1-120
Analyzed pad.cpp:L1-134
Analyzed utils.cpp:L290-380
Analyzed ggml-decoder.cpp:L1040-1150
Analyzed ggml-decoder.cpp:L1430-1620
Analyzed ggml-decoder.cpp:L2080-2200
Analyzed set_rows.cpp:L1-346
Analyzed unary.cpp:L1-152
Analyzed mulmat.cpp:L1-123
Analyzed op_table.cpp:L1-123
Analyzed align_eltwise_ranks.cpp:L1-96
Analyzed kv_state_seq_axis.cpp:L1-114
Analyzed rms_norm.cpp:L1-111
Analyzed utils.cpp:L150-370
Analyzed utils.cpp:L3130-3260
Analyzed ggml-openvino.cpp:L140-480
Ran search OpenVINO outside ggml-openvino
Analyzed fuse_moe_compressed.cpp:L150-300
Analyzed fuse_moe_compressed.cpp:L300-553
Analyzed glu_swiglu.cpp:L1-131
Analyzed glu_geglu_quick.cpp:L1-62
Analyzed pool_2d.cpp:L1-53
Analyzed conv.cpp:L1-233
Analyzed add.cpp:L1-67
Analyzed cpy.cpp:L1-373
Analyzed scale.cpp:L1-52
Analyzed ssm_scan.cpp:L1-63
Analyzed ssm_conv.cpp:L1-58
Analyzed ggml-openvino-extra.cpp:L550-970
Analyzed utils.cpp:L2500-3130
Analyzed utils.cpp:L1750-1960
Analyzed utils.cpp:L750-950
Analyzed ggml-openvino-extra.cpp:L320-550
Analyzed concat.cpp:L1-48
Analyzed norm.cpp:L1-31
Analyzed l2_norm.cpp:L1-61
Analyzed add_id.cpp:L1-88
Analyzed gated_delta_net.cpp:L120-300
Analyzed gated_delta_net.cpp:L620-787
Analyzed ggml-quants.cpp:L470-600
Analyzed ggml-quants.cpp:L1150-1335
Analyzed utils.cpp:L1200-1452
Analyzed utils.cpp:L1-120
Analyzed utils.cpp:L1000-1200
Analyzed gated_delta_net.cpp:L380-620
Analyzed ggml-decoder.cpp:L1730-1800
Analyzed ggml-quants.cpp:L900-1220
Analyzed ggml-quants.cpp:L600-900
Analyzed utils.cpp:L750-900
Analyzed recurrent_cache_fusion.cpp:L1-313
Analyzed gather_matmul.hpp:L1-43
Analyzed moe_compressed.hpp:L1-90
Analyzed fuse_moe_router.cpp:L1-120
Analyzed fuse_to_conv.cpp:L1-100
Analyzed pool_1d.cpp:L1-48
Analyzed utils.cpp:L550-750

Error: API error (attempt 1): transport error (Unavailable, HTTP 503): No capacity available for model gemini-4-hydrogen-high on the server: UNAVAILABLE (code 503): No capacity available for model gemini-4-hydrogen-high on the server (Error ID: 8f76ec07-e28d-41f1-8dc1-a03a2cb26426-128-2010)

Error: API error (attempt 2): transport error (Unavailable, HTTP 503): No capacity available for model gemini-4-hydrogen-high on the server: UNAVAILABLE (code 503): No capacity available for model gemini-4-hydrogen-high on the server (Error ID: 8f76ec07-e28d-41f1-8dc1-a03a2cb26426-129-2010)

Most of the OpenVINO workarounds in this repository live inside `ggml/src/ggml-openvino/`. Below is a breakdown of workarounds that could be eliminated by fixes in the **GPU plugin**, **NPU plugin/compiler/NPUW**, **CPU plugin**, or **OpenVINO core/transformations**.

---

### 1. GPU Plugin (`intel_gpu`)

* **Post-op rank mismatch into `rms` primitive**: [AlignEltwiseOperandRanks](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/align_eltwise_ranks.h#L10-L34) unsqueezes the lower-rank operand of `Add`/`Multiply`/`Subtract` to match rank (and avoids unsqueezing the RMS-norm output itself, [align_eltwise_ranks.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/align_eltwise_ranks.cpp#L70-L85)), because the GPU plugin miscomputes rank-mismatched eltwise post-ops fused into `rms` (opt-out: `GGML_OPENVINO_DISABLE_ELTWISE_RANK_ALIGN`).
* **Broadcast `Divide` fused into FFN GEMM producing `inf`**: [ggml-openvino.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L1825-L1836) rejects `GGML_OP_DIV` on GPU when dividing by a weight per-channel scale vector, forcing CPU fallback because GPU GEMM fusion produces `inf`.
* **`GatherMatmul` / `GatherMatmulCompressed` defects & performance**:
  * **Grouped 8-bit `GatherMatmulCompressed` miscomputation**: [ggml-openvino-extra.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino-extra.cpp#L1062-L1076) forces `Q5_1`/`Q8_0` MoE expert weights (`ne[2] > 1`) down to `Q4_0_64` on GPU (losing accuracy) because the GPU plugin miscomputes grouped 8-bit `GatherMatmulCompressed`.
  * **Slow `GatherMatmul` prefill (>16 tokens)**: [ggml-openvino-extra.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino-extra.cpp#L1025-L1030) requantizes `Q4_K`/`Q5_K`/`Q6_K` MoE experts to `Q4_1_64` on GPU so `FuseMoeCompressed` can lower them to `MOECompressed`.
  * **Rank-4 layout misread in `GatherMatmul`**: [ggml-openvino.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L2011-L2019) rejects unbound `GGML_OP_MUL_MAT_ID` tensors on GPU because `GatherMatmul` misreads the rank-4 test layout and silently returns garbage.
  * **Duplicate expert IDs in `GatherMatmul`**: [distinct_ids_for_skipped_slots](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/mul_mat_id.cpp#L124-L161) synthesizes a `CumSum`/`Equal`/`Select` graph to assign distinct unused expert IDs to `-1` slots because `GatherMatmul` computes wrong rows when two slots of a token share an expert ID.
* **Quantized `MatMul` compilation failures**:
  * **U4 weights with `f16` zero point (`CL_OUT_OF_RESOURCES`)**: [ggml-openvino.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L1979-L1986) rejects unbound `Q4_1`/`Q4_K` `MUL_MAT` on GPU, and [ggml-openvino-extra.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino-extra.cpp#L1096-L1101) restricts `GGML_OPENVINO_EXACT_ZERO_POINT` to 2D weights (excluding 3D batched MLA weights).
  * **Static batched quantized `MatMul`**: [ggml-openvino.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L1987-L1994) rejects `ne[2] > 1` quantized `MUL_MAT` on GPU when shapes are static (wrong results or `ProgramBuilder build failed`).
* **Attention / SDPA / KV-cache workarounds**:
  * **Block-masked `-inf` giving `NaN` in fused SDPA**: [flash_attn_ext.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/flash_attn_ext.cpp#L234-L237), [L374-L380](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/flash_attn_ext.cpp#L374-L380), and [softmax.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/softmax.cpp#L86-L92) clamp attention masks with `Maximum(mask, -30000.0f)` so the GPU SDPA kernel does not compute `exp(-inf - -inf) = NaN` on fully masked key blocks.
  * **Lost dimensions after runtime-end `Slice`**: [permute.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/permute.cpp#L195-L230) inserts a `Reshape` after `Slice` to restate `n_heads` and `head_size`, otherwise GPU shape inference loses them and SDPA falls back to its reference kernel.
  * **Mask `ShapeOf` inputs (`GGML_OPENVINO_DISABLE_SHAPE_FROM_MASK`)**: [ggml-decoder.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-decoder.cpp#L1754-L1770) derives `attention_size` and `n_seq_active` from the mask's `ShapeOf` rather than scalar Parameter inputs so GPU shape inference resolves Q/KV shapes without waiting for device values.
  * **KV window bucketing & static-dim leak avoidance**: [ggml_openvino_gpu_kv_window](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino-extra.cpp#L672-L682) rounds KV lengths in coarse steps because the GPU plugin retains device allocations for every KV shape seen; [get_rows.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/get_rows.cpp#L145-L152) and [view.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/view.cpp#L131-L135) work around static token dims propagating into decoder layers and triggering GPU in-place-concat KV-cache corruption.
  * **4D KV-cache oneDNN / `MUL_MAT` breakage**: [is_kvcache_4d](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-decoder.cpp#L2089-L2100) gates off `GGML_OPENVINO_ENABLE_KV_4D` for Phi-3/Phi-4 `MUL_MAT` attention and Gemma-2 soft-capped attention (`"could not construct a memory descriptor using strides"` in oneDNN).
  * **Stateful KV spatial-axis relayout**: [KVStateSeqAxis](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/kv_state_seq_axis.h#L8-L14) transposes stateful KV caches from dim 1 to dim 2 because the GPU plugin only appends tokens in-place along a spatial axis.
  * **Dynamic `Slice` alias optimization bug**: [gated_delta_net.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/gated_delta_net.cpp#L385-L389) uses `Range` + `Gather` instead of `Slice` in `translate_gdn_snapshots` to bypass GPU's dynamic `Slice` alias optimization.
* **USM host output out-of-bounds write**: [utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L1202-L1204) disables output USM staging (`k_stage_outputs = false`) because the GPU plugin writes out of bounds when a dynamic output previously bound to USM host memory is rebound to plain host memory.
* **`ExecutionMode::ACCURACY` bug on Lunar Lake (`CVS-182166`)**: [naive_compute](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L1125-L1130) forces `ExecutionMode::PERFORMANCE` on `GGML_OP_MUL_MAT` to avoid a Lunar Lake GPU plugin/driver bug under `ACCURACY`.
* **FP16 overflow / precision loss under GPU FP16 compression**:
  * [KeepSumSquareFP32](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/keep_sum_square_fp32.h#L10-L12) fences `x*x -> ReduceSum` islands in FP32 to prevent `f16` overflow (>65504).
  * [MoveScaleBeforeMatMul](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/move_scale_before_matmul.h#L10-L15) moves shrinking scalar multiplies before weight `MatMul`s (also used on NPU).
  * [translate_div](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/div.cpp#L122-L135) marks `Divide` inputs and output `Convert` with `mark_as_precision_sensitive` because GPU compresses FP32 `Divide` subgraphs back to FP16.
  * [make_sin_cos](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/utils.cpp#L303-L374) has opt-in `GGML_OPENVINO_ROPE_F32_ANGLE` because GPU compresses FP32 RoPE angle math to FP16, losing radian precision at long context.
* **Miscellaneous GPU op/lowering issues**:
  * Rejected ops/types: `POOL_2D` with padding and kernel < 3 ([ggml-openvino.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L1849-L1860)); odd-width single-input `GLU` (`"triggers bug in ov gpu"`, [L2286-L2289](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L2286-L2289)); `BF16` `CONCAT` with `VIEW`, `PERMUTE`, `REPEAT` ([L1729-L1731](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L1729-L1731), [L1924-L1927](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L1924-L1927), [L2044-L2046](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L2044-L2046)); scalar non-weight `MUL_MAT` and quantized test case ([L1969-L1978](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L1969-L1978)).
  * `Reshape` instead of `Squeeze` in [get_rows.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/get_rows.cpp#L108-L111) because `"GPU Squeeze-to-Reshape can treat a zero dimension as a copy marker"`.
  * Shared `Split` instead of `Slice`/`StridedSlice` in [openvino/utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/utils.cpp#L777-L783) to avoid per-run GPU shape inference overhead.
  * Frontend fusion passes (`FuseMoeRouter`, `FuseMoeCompressed`, `FuseMoeCompressedFusedGateUp`) and Flux-style `RoPE` emission ([rope.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/rope.cpp#L88-L103)) to match GPU plugin pattern matchers, plus working around `MOECompressed` only accepting uniform `group_size`/`has_zp` and integer zero points ([fuse_moe_compressed.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/fuse_moe_compressed.cpp#L192-L216), [L377-L402](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/fuse_moe_compressed.cpp#L377-L402)).

---

### 2. NPU Plugin, Compiler & NPUW (`intel_npu`)

* **NPU 4000 (Lunar Lake) compiler bugs**:
  * **Square-K `ScaledDotProductAttention`**: [flash_attn_ext.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/flash_attn_ext.cpp#L349-L357) falls back to manual `MatMul`/`Softmax` when `num_heads_kv == 1` and `rows == head_size` because NPU 4000 computes `ScaledDotProductAttention` wrongly.
  * **`GatedDeltaNet` unsupported & batched eltwise broadcast bug**: [ggml-openvino-extra.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino-extra.cpp#L584-L586) enables chunked `MatMul` decomposition by default on NPU 4000; [make_gated_delta_net_chunked](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/gated_delta_net.cpp#L240) must keep `Batch == 1` because `"a batched eltwise is split per batch and mis-broadcasts"`.
  * **Driver vs. Plugin compiler split**: [npu_config.h](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/device/npu_config.h#L20-L22) and [npu_config.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/device/npu_config.cpp#L69-L79) switch GDN graphs to `NPU_COMPILER_TYPE=PLUGIN` because the `DRIVER` compiler produces wrong output, while keeping `DRIVER` elsewhere for prefill performance.
* **NPUW (`intel_npu` wrapper) defects & constraints**:
  * **`NPUW_FUNCALL_FOR_ALL=YES` TDR hang**: [npu_config.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/device/npu_config.cpp#L44-L46) documents NPU hangs (TDR) at context `>= ~786` on the 2026.3 in-plugin compiler.
  * **`CACHE_MODE=OPTIMIZE_SIZE` failure**: [npu_config.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/device/npu_config.cpp#L25-L29) avoids `OPTIMIZE_SIZE` because compiling NPUW submodels with weights separation fails.
  * **Manual `WeightlessCacheAttribute` tagging**: [translate_session.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/translate_session.cpp#L457-L516) manually attaches `WeightlessCacheAttribute` to constants >= 16 elements so NPUW's `LazyTensor` does not `memcpy` every constant per `compile_model`.
  * **Shared weights-bank pointer-reuse bug**: [gdn_chunk_mask](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/gated_delta_net.cpp#L136-L150) permanently caches mask constants for the process because `NPUW_WEIGHTS_BANK=shared` identifies constants by data pointer after freeing owning models (noted as fixed in OpenVINO 2026.4).
  * **3D activation requirement for NPUW `DQ`**: [SqueezeMatmul](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/squeeze_matmul.cpp#L21-L54) wraps 4D x 2D `MatMul` in `Squeeze`/`Unsqueeze` for NPUW dynamic quantization (`DQMatMulGQ2i`).
  * **`Split` instead of `Slice` for `NPUW_FOLD`**: [openvino/utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/utils.cpp#L777-L780) emits a shared `Split` so `NPUW_FOLD` does not parameterize per-layer slice indices into dynamic shapes.
  * **NPUW fails on cacheless (encoder) graphs**: [ggml_openvino_npu_without_npuw](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/device/npu_config.cpp#L81-L90) strips all `NPUW*` properties for cacheless graphs.
* **NPU runtime / op limitations**:
  * **Slow `ScatterUpdate` on KV caches**: [set_rows.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/set_rows.cpp#L194-L198) (`GGML_OPENVINO_KV_SCATTER_ELEMENTS`) and [L228-L233](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/set_rows.cpp#L228-L233) + [utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L2878-L2906) offload transposed-V prefill scatter to the host because NPU `ScatterUpdate` copies the entire destination or is very slow along the innermost axis.
  * **Multi-variant NPU memory exhaustion**: [utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L2728-L2760) manually evicts other prefill models/requests to avoid `ZE_RESULT_ERROR_UNINITIALIZED`.
  * **Zero-size tensors, FP16 GEGLU overflow, and missing F32 unary paths**: [cpy.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/cpy.cpp#L139-L154) short-circuits empty defrag remainders; [glu_geglu.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/glu_geglu.cpp#L56-L65) clamps `[-10, 10]` on static/NPU; [unary.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/unary.cpp#L66-L68) and [L100-L102](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/unary.cpp#L100-L102) skip FP32 upcasting on NPU for `HARDSIGMOID` and `EXPM1`.

---

### 3. CPU Plugin (`intel_cpu`)

* **Exports `GatherMatmulCompressed` but fails `import_model`**: [utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L385-L397) (`ggml_openvino_cpu_blob_importable`) and [L1625-L1637](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L1625-L1637) block compiled-model caching for CPU MoE graphs because `import_model` fails with `"unsupported opset"` (OpenVINO 2026.4 / 2026.5).
* **4D `Gather` bug when `shape[1] == 1`**: [get_rows.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/get_rows.cpp#L118-L123) reshapes `[d0, 1, d2, d3]` to 2D `[d2, d3]` as a workaround for a CPU plugin bug in `test-backend-ops`.
* **`UNARY_EXP` F32 test failures**: [ggml-openvino.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/ggml-openvino.cpp#L2272-L2275) rejects `GGML_UNARY_OP_EXP` (`F32`) on CPU/NPU (`"OV GPU matches ggml, CPU fails some tests"`).
* **`Result` renaming on `export_model`/`import_model`**: [utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L1571-L1575) saves input/output names in a sidecar manifest because CPU serialization renames `Result` nodes that share a name with a `Parameter`.

---

### 4. Core OpenVINO & Transformations (`openvino` / `transformations`)

* **Unexported transformation APIs & incomplete decompression allowlists**:
  * [mark_dequantization_subgraph.h](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/mark_dequantization_subgraph.h#L4-L12), [mark_decompression_convert_constant_folding.h](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/mark_decompression_convert_constant_folding.h#L1-L28), and [keep_sum_square_fp32.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/keep_sum_square_fp32.cpp#L28-L31) locally mirror internal OpenVINO declarations (`MarkDequantization`, `MarkCompressedFloatConstants`, `ov::disable_conversion`) that are not shipped in the runtime package headers.
  * [common.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass_registry/common.cpp#L37-L43) runs `MarkDequantization` manually because plugins' `is_decompression_multiply()` allowlists do not recognize `GatherMatmul` as a valid consumer.
* **`CommonOptimizations` `Slice` -> `StridedSlice` rewrite & `u4`/`i4` crash**: [slice_experts_dim1](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/fuse_moe_compressed.cpp#L90-L126) slices quantized weights/scales/zps via raw `memcpy` into new `Constant`s because `CommonOptimizations` rewrites `v8::Slice` to `v1::StridedSlice` ignoring `disable_constant_folding`, and the `StridedSlice` reference evaluator crashes on `u4`/`i4`.
* **`ov::op::v4::SoftPlus` precision loss**: [translate_unary_softplus](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/unary.cpp#L116-L147) replaces `v4::SoftPlus` with a `ReLU + Exp + Taylor series` decomposition by default (`GGML_OPENVINO_NATIVE_SOFTPLUS=0`) because `log(1 + exp(x))` loses precision for negative inputs (`x < -16` in `f32`).
* **`ConvertPrecision` / `MarkSubgraphsToKeepInMixedPrecision` propagation & boundary gaps**:
  * [keep_island_in_fp32](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/pass/keep_sum_square_fp32.cpp#L50-L93) must wrap FP32 islands with redundant no-op `Convert`s on every edge to stop mixed-precision propagation from turning most of the graph FP32.
  * [make_sin_cos](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/utils.cpp#L342-L374) must explicitly mark sibling constants and insert an `f16 -> f32` round-trip boundary `Convert` because `ConvertPrecision` fails with `"Arguments do not have the same element type"` when only one operand is `mark_as_precision_sensitive` and does not insert boundary `Convert`s.
* **Runtime / Core API gaps**:
  * **Stream import heap double-buffering**: [utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L1561-L1563) uses `ov::read_tensor_data` + `import_model(ov::Tensor)` because `import_model(std::istream&)` reads the entire blob into a heap buffer.
  * **Throwing `ov::Tensor` remote check**: [utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L1193) tracks host/remote tensors separately because querying an `ov::Tensor` throws for host tensors.
  * **Opaque property-rejection errors**: [utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L3151) logs env config overrides on `ov::Exception` because plugins reject invalid properties with an internal check that does not name the property.
  * **Missing/incomplete core op capabilities**: `ScaledDotProductAttention` lacks a transposed-V mode ([flash_attn_ext.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/flash_attn_ext.cpp#L359-L360)); `MakeStateful` cannot initialize state from an existing non-zero KV position without external state injection ([utils.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/utils.cpp#L1750-L1781)); `GatherMatmul`'s `element::dynamic` empty bias causes `element_type().size() == 0` unless guarded ([translate_session.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/translate_session.cpp#L477-L479)); and `GatedDeltaNet` per-key gate support must be probed via `query_model` ([gated_delta_net.cpp](file:///home/mostafa/projects/llama.cpp/ggml/src/ggml-openvino/openvino/op/gated_delta_net.cpp#L57-L80)).