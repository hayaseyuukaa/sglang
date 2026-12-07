#pragma once
#include "hc_combine.cuh"

namespace sglang {
// Expose the existing two stock stages separately; all arithmetic is unchanged.
template <int64_t kHiddenSize>
struct HcCombineDecode {
  static constexpr int64_t kRowSize = 4 * kHiddenSize;
  static constexpr uint32_t kApplyThreads = hc_combine_split_detail::get_apply_threads<4, kHiddenSize>();

  static void gate(tvm::ffi::TensorView normed, tvm::ffi::TensorView weight, tvm::ffi::TensorView partials) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, kRowSize}).with_dtype<bf16_t>().with_device(dev).verify(normed);
    TensorMatcher({4, kRowSize}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    TensorMatcher({m, 8, 4}).with_dtype<fp32_t>().with_device(dev).verify(partials);
    const HcCombineSplitParams params{
        .block_output = nullptr,
        .residual = nullptr,
        .normed_residual = normed.data_ptr(),
        .inject_weight = weight.data_ptr(),
        .output = nullptr,
        .partials = static_cast<float*>(partials.data_ptr())};
    LaunchKernel(dim3(m.unwrap(), 32, 1), 32, dev.unwrap())
        .enable_pdl(true)(hc_combine_gate_kernel<4, kHiddenSize, true, bf16_t>, params);
  }
  static void apply(
      tvm::ffi::TensorView block,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView out) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, kHiddenSize}).with_dtype<bf16_t>().with_device(dev).verify(block);
    TensorMatcher({m, kRowSize}).with_dtype<bf16_t>().with_device(dev).verify(residual).verify(out);
    TensorMatcher({m, 8, 4}).with_dtype<fp32_t>().with_device(dev).verify(partials);
    const HcCombineSplitParams params{
        .block_output = block.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = nullptr,
        .inject_weight = nullptr,
        .output = out.data_ptr(),
        .partials = static_cast<float*>(partials.data_ptr())};
    LaunchKernel(dim3(m.unwrap(), 8, 1), kApplyThreads, dev.unwrap())
        .enable_pdl(true)(hc_combine_apply_kernel<4, kHiddenSize, true, bf16_t>, params);
  }
};

struct HcCombineNormDecodeParams {
  const bf16_t* block;
  const bf16_t* residual;
  const float* partials;
  const bf16_t* weight;
  bf16_t* combined;
  bf16_t* normalized;
  float eps;
};

template <int64_t kHiddenSize, bool kPerBranchNorm, int kParts>
__global__ __launch_bounds__(kHiddenSize / 16) void hc_combine_norm_decode_kernel(
    const HcCombineNormDecodeParams __grid_constant__ params) {
  using namespace device;
  using BFloat16x2 = packed_t<bf16_t>;
  // Use 32B (8 pairs = 16 bf16) vectors on SM100+ (Blackwell) and
  // 16B (4 pairs = 8 bf16) vectors over 2 steps on SM90 (Hopper).
  constexpr uint32_t kVecPairs = kMaxVecBytes / sizeof(BFloat16x2);
  using Storage = AlignedVector<BFloat16x2, kVecPairs>;
  constexpr uint32_t kThreads = kHiddenSize / 16;
  constexpr uint32_t kSteps = 8 / kVecPairs;
  constexpr uint32_t kWarps = kThreads / kWarpThreads;
  static_assert(kHiddenSize % 16 == 0);
  static_assert(kThreads % kWarpThreads == 0);
  static_assert(kThreads % kParts == 0);
  static_assert(8 % kVecPairs == 0);
  static_assert(kWarps <= kWarpThreads);

  const uint32_t row = blockIdx.x / (4 * kParts);
  const uint32_t branch = (blockIdx.x / kParts) % 4;
  const uint32_t part = blockIdx.x % kParts;
  const uint32_t tid = threadIdx.x;
  const auto gmem = tile::Memory<Storage>::cta(kThreads);
  const auto residual = params.residual + (static_cast<int64_t>(row) * 4 + branch) * kHiddenSize;
  const auto block_output = params.block + static_cast<int64_t>(row) * kHiddenSize;
  const auto norm_weight = params.weight + (kPerBranchNorm ? branch * kHiddenSize : 0);
  __shared__ float warp_sums[kWarpThreads];
  PDLWaitPrimary<true>();
  float total = 0.0f;
#pragma unroll
  for (uint32_t split = 0; split < 8; ++split)
    total += params.partials[(static_cast<int64_t>(row) * 8 + split) * 4 + branch];
  const float gate = 2.0f / (1.0f + math::exp(-total / 4));
  Storage residual_values[kSteps];
  Storage block_values[kSteps];
  Storage weight_values[kSteps];
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s) {
    residual_values[s] = gmem.load(residual, s);
    block_values[s] = gmem.load(block_output, s);
    weight_values[s] = gmem.load(norm_weight, s);
  }
  Storage combined[kSteps];
  float sum = 0.0f;
#pragma unroll
  for (uint32_t s = 0; s < kSteps; ++s) {
#pragma unroll
    for (uint32_t i = 0; i < kVecPairs; ++i) {
      const auto [rx, ry] = cast<fp32x2_t>(residual_values[s][i]);
      const auto [yx, yy] = cast<fp32x2_t>(block_values[s][i]);
      // Match the stock apply's FMA and its BF16 store before normalization.
      combined[s][i] = cast<BFloat16x2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
      const auto [x, y] = cast<fp32x2_t>(combined[s][i]);
      sum += x * x + y * y;
    }
  }
  sum = warp::reduce_sum(sum);
  const auto warp_id = tid / kWarpThreads;
  if (tid % kWarpThreads == 0) {
    warp_sums[warp_id] = sum;
  }
  __syncthreads();
  if (warp_id == 0) {
    const auto local_sum = tid < kWarps ? warp_sums[tid] : 0.0f;
    sum = warp::reduce_sum(local_sum);
    warp_sums[tid] = math::rsqrt(sum / kHiddenSize + params.eps);
  }
  __syncthreads();
  const float inv_rms = warp_sums[warp_id];
  if (tid >= part * (kThreads / kParts) && tid < (part + 1) * (kThreads / kParts)) {
#pragma unroll
    for (uint32_t s = 0; s < kSteps; ++s) {
      Storage normalized;
#pragma unroll
      for (uint32_t i = 0; i < kVecPairs; ++i) {
        const auto [x, y] = cast<fp32x2_t>(combined[s][i]);
        const auto [wx, wy] = cast<fp32x2_t>(weight_values[s][i]);
        normalized[i] = cast<BFloat16x2>(fp32x2_t{x * inv_rms * (1.0f + wx), y * inv_rms * (1.0f + wy)});
      }
      gmem.store(params.combined + (static_cast<int64_t>(row) * 4 + branch) * kHiddenSize, combined[s], s);
      gmem.store(params.normalized + (static_cast<int64_t>(row) * 4 + branch) * kHiddenSize, normalized, s);
    }
  }
  PDLTriggerSecondary<true>();
}

template <int64_t kHiddenSize, bool kPerBranchNorm, int kParts>
struct HcCombineNormDecode {
  static constexpr int64_t kRowSize = 4 * kHiddenSize;
  static constexpr uint32_t kThreads = kHiddenSize / 16;

  static void
  run(tvm::ffi::TensorView block,
      tvm::ffi::TensorView residual,
      tvm::ffi::TensorView partials,
      tvm::ffi::TensorView weight,
      tvm::ffi::TensorView combined,
      tvm::ffi::TensorView normalized,
      float eps) {
    using namespace host;
    SymbolicSize m{"rows"};
    SymbolicDevice dev;
    dev.set_options<kDLGPU>();
    TensorMatcher({m, kHiddenSize}).with_dtype<bf16_t>().with_device(dev).verify(block);
    TensorMatcher({m, kRowSize})
        .with_dtype<bf16_t>()
        .with_device(dev)
        .verify(residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({kPerBranchNorm ? kRowSize : kHiddenSize}).with_dtype<bf16_t>().with_device(dev).verify(weight);
    TensorMatcher({m, 8, 4}).with_dtype<fp32_t>().with_device(dev).verify(partials);
    CHECK_HOST(m.unwrap() > 0 && m.unwrap() <= (kParts > 1 ? 4 : 32));
    const HcCombineNormDecodeParams p{
        static_cast<const bf16_t*>(block.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(partials.data_ptr()),
        static_cast<const bf16_t*>(weight.data_ptr()),
        static_cast<bf16_t*>(combined.data_ptr()),
        static_cast<bf16_t*>(normalized.data_ptr()),
        eps};
    LaunchKernel(m.unwrap() * 4 * kParts, kThreads, dev.unwrap())
        .enable_pdl(true)(hc_combine_norm_decode_kernel<kHiddenSize, kPerBranchNorm, kParts>, p);
  }
};
}  // namespace sglang
