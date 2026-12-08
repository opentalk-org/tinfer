// Shared by every kernel module. Parameters arrive as one struct per kernel; its Rust mirror
// in `src/gpu/ops` must keep the identical layout.
#pragma once

#include <cuda_fp16.h>
#include <cstdint>

// A batch of row-major [rows, cols] matrices; `halo` zero rows pad each item on both sides.
struct View {
  unsigned long long ptr;
  int batch;
  int rows;
  int cols;
  int halo;
};

__device__ __forceinline__ long long offset(const View& view, int item, int row, int col) {
  return ((long long)item * (view.rows + 2 * view.halo) + view.halo + row) * view.cols + col;
}

__device__ __forceinline__ float load_f32(const View& view, int item, int row, int col) {
  return reinterpret_cast<const float*>(view.ptr)[offset(view, item, row, col)];
}

__device__ __forceinline__ float load_f16(const View& view, int item, int row, int col) {
  return __half2float(reinterpret_cast<const __half*>(view.ptr)[offset(view, item, row, col)]);
}

__device__ __forceinline__ void store_f32(const View& view, int item, int row, int col, float value) {
  reinterpret_cast<float*>(view.ptr)[offset(view, item, row, col)] = value;
}

__device__ __forceinline__ void store_f16(const View& view, int item, int row, int col, float value) {
  reinterpret_cast<__half*>(view.ptr)[offset(view, item, row, col)] = __float2half(value);
}

// Activation kinds: 0 none, 1 leaky ReLU with `slope`, 2 Snake with per-channel `alpha`,
// 3 GELU (erf), 4 GELU with the tanh approximation (`gelu_new`).
struct Activation {
  int kind;
  float slope;
  unsigned long long alpha;
};

__device__ __forceinline__ float activate(const Activation& activation, int channel, float value) {
  if (activation.kind == 1) return value > 0.0f ? value : value * activation.slope;
  if (activation.kind == 3) return 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
  if (activation.kind == 4) {
    return 0.5f * value * (1.0f + tanhf(0.7978845608028654f * (value + 0.044715f * value * value * value)));
  }
  if (activation.kind == 2) {
    const float alpha = reinterpret_cast<const float*>(activation.alpha)[channel];
    const float wave = sinf(alpha * value);
    return value + wave * wave / alpha;
  }
  return value;
}

__device__ __forceinline__ float load(const View& view, bool half, int item, int row, int col) {
  return half ? load_f16(view, item, row, col) : load_f32(view, item, row, col);
}

__device__ __forceinline__ void store(const View& view, bool half, int item, int row, int col, float value) {
  if (half) store_f16(view, item, row, col, value);
  else store_f32(view, item, row, col, value);
}

// An item's real rows: its entry of the int32 `lengths`, or all `rows` without them.
__device__ __forceinline__ int length_of(unsigned long long lengths, int item, int rows) {
  return lengths == 0 ? rows : reinterpret_cast<const int*>(lengths)[item];
}

// Block-wide sum over up to 256 threads; every thread gets the total.
__device__ float block_sum(float value) {
  __shared__ float partial[8];
  __shared__ float total;
  for (int offset = 16; offset > 0; offset /= 2) value += __shfl_xor_sync(0xffffffffu, value, offset);
  if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = value;
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (int warp = 0; warp < blockDim.x / 32; ++warp) sum += partial[warp];
    total = sum;
  }
  __syncthreads();
  const float result = total;
  __syncthreads();
  return result;
}
