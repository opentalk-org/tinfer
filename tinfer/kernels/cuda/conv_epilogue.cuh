// The store of `conv_mma.cu`: the block's result goes through shared memory 64 positions at a
// time so each thread writes whole 4-channel vectors of output rows, with the bias, residual
// sum, scaling and the next norm's per-64-row statistics applied on the way.
#pragma once

#include "conv_mma.cuh"

constexpr int kPassRows = 64;
constexpr int kStageStride = kTileM + 4;
// Vectors each thread carries per pass: 64 rows × 128 channels over 128 threads, 4 channels each.
constexpr int kVectors = kPassRows * kTileM / 4 / kThreads;

__device__ __forceinline__ float4 load4(const View& view, bool half, int item, int row, int col) {
  const long long at = offset(view, item, row, col);
  if (!half) return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(view.ptr) + at);
  const uint2 packed = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(view.ptr) + at);
  const float2 low = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
  const float2 high = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
  return make_float4(low.x, low.y, high.x, high.y);
}

__device__ __forceinline__ float4 operator+(float4 a, float4 b) { return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w); }

__device__ __forceinline__ void store4(const View& view, bool half, int item, int row, int col, float4 value) {
  const long long at = offset(view, item, row, col);
  if (half) {
    __align__(8) __half2 pair[2] = {__floats2half2_rn(value.x, value.y), __floats2half2_rn(value.z, value.w)};
    *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(view.ptr) + at) = *reinterpret_cast<const uint2*>(pair);
  } else {
    *reinterpret_cast<float4*>(reinterpret_cast<float*>(view.ptr) + at) = value;
  }
}

// The addend and previous output at `row`, as the residual part of the sum.
__device__ __forceinline__ float4 residual(const ConvParams& p, int item, int row, int col) {
  float4 extra = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (p.addend.ptr != 0) extra = extra + load4(p.addend, p.addend_half, item, row, col);
  if (p.accumulate) extra = extra + load4(p.output, p.output_half, item, row, col);
  return extra;
}

// Sums each thread's 4 channels over the 4 warps, which hold the same channels.
__device__ __forceinline__ float4 warp_total(float4 value, float* scratch) {
  const int col = (threadIdx.x % 32) * 4;
  *reinterpret_cast<float4*>(&scratch[(threadIdx.x / 32) * kTileM + col]) = value;
  __syncthreads();
  float4 total = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int warp = 0; warp < kThreads / 32; ++warp) total = total + *reinterpret_cast<const float4*>(&scratch[warp * kTileM + col]);
  __syncthreads();
  return total;
}

// Writes the staged positions [first, first + 64) of the block's 128 channels from `m0`.
template <bool kTransposed>
__device__ __forceinline__ void write_rows(const ConvParams& p, int item, int phase, int first, int m0, const float* stage, float* scratch) {
  const int col = (threadIdx.x % 32) * 4;
  const int times = p.output.rows - p.reflect_left;
  float4 values[kVectors];
  int rows[kVectors];
#pragma unroll
  for (int index = 0; index < kVectors; ++index) {
    const int local = threadIdx.x / 32 + index * (kThreads / 32);
    const int n = first + local;
    const int time = n * p.phases + phase - p.output_padding;
    const bool inside = n < p.positions && (!kTransposed || (time >= 0 && time < times));
    rows[index] = !inside ? -1 : kTransposed ? time + p.reflect_left : n;
    values[index] = *reinterpret_cast<const float4*>(&stage[local * kStageStride + col]);
    if (inside) values[index] = values[index] + residual(p, item, rows[index], m0 + col);
  }
#pragma unroll
  for (int index = 0; index < kVectors; ++index) {
    const float4 value = values[index];
    if (rows[index] >= 0) store4(p.output, p.output_half, item, rows[index], m0 + col, make_float4(value.x * p.scale, value.y * p.scale, value.z * p.scale, value.w * p.scale));
    // ReflectionPad1d((1, 0)): output row 0 is time 1 (row 2) again, with row 0's residual.
    if (kTransposed && p.reflect_left && rows[index] == 2) {
      const int local = threadIdx.x / 32 + index * (kThreads / 32);
      const float4 again = *reinterpret_cast<const float4*>(&stage[local * kStageStride + col]) + residual(p, item, 0, m0 + col);
      store4(p.output, p.output_half, item, 0, m0 + col, make_float4(again.x * p.scale, again.y * p.scale, again.z * p.scale, again.w * p.scale));
    }
  }
  if (kTransposed || p.partials == 0 || first >= p.positions) return;

  // The next norm's statistics over this pass's real rows: mean, then squared deviations.
  const float count = (float)min(kPassRows, p.positions - first);
  float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int index = 0; index < kVectors; ++index) {
    if (rows[index] >= 0) sum = sum + values[index];
  }
  const float4 total = warp_total(sum, scratch);
  const float4 mean = make_float4(total.x / count, total.y / count, total.z / count, total.w / count);
  float4 squares = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int index = 0; index < kVectors; ++index) {
    const float4 v = values[index];
    const float4 d = make_float4(v.x - mean.x, v.y - mean.y, v.z - mean.z, v.w - mean.w);
    if (rows[index] >= 0) squares = squares + make_float4(d.x * d.x, d.y * d.y, d.z * d.z, d.w * d.w);
  }
  const float4 deviation = warp_total(squares, scratch);
  if (threadIdx.x >= 32) return;
  const int outputs = p.output.cols;
  const int chunks = (p.positions + kPassRows - 1) / kPassRows;
  float* partials = reinterpret_cast<float*>(p.partials) + ((long long)item * chunks + first / kPassRows) * 2 * outputs;
  *reinterpret_cast<float4*>(&partials[m0 + col]) = mean;
  *reinterpret_cast<float4*>(&partials[outputs + m0 + col]) = deviation;
}
