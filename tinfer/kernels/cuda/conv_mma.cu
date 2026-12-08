// Conv1d as an implicit GEMM on tensor cores, with the preceding norm and activation fused into
// its input load and the residual sum and next norm's statistics into its store. Stride 1 with
// "same" padding, or a transposed convolution split into its stride's output phases, each a
// short stride-1 convolution over the input.
//
// A block of four warps (2 × 2) computes 128 output channels × `kTileN` positions of one item
// (and phase). For each chunk of 32 input channels it stages the rows its taps reach once in
// shared memory, applying `a * x + b` and the activation per channel on the way, then runs
// every tap against that staged chunk; the next chunk is read into registers meanwhile. The
// weights stream through shared memory per (chunk, tap) with cp.async in three stages.
#include "conv_epilogue.cuh"

template <int kTileN, bool kTransposed>
__device__ __forceinline__ void conv(const ConvParams& p) {
  constexpr int kRows = Tile<kTileN>::rows;
  constexpr int kPieces = Tile<kTileN>::pieces;
  constexpr int kWarpN = kTileN / 2;
  constexpr int kColumns = kWarpN / 8;
  // The staged input and weights, and afterwards the result staged for the store.
  __shared__ __align__(16) __half storage[kRows * kStride + kStages * kTileM * kStride];
  static_assert(sizeof(storage) >= (kPassRows * kStageStride + 4 * kTileM) * sizeof(float), "store stage fits");
  __half(*inputs)[kStride] = reinterpret_cast<__half(*)[kStride]>(storage);
  __half(*weights)[kTileM][kStride] = reinterpret_cast<__half(*)[kTileM][kStride]>(storage + kRows * kStride);
  const int item = blockIdx.z / p.phases;
  const int phase = blockIdx.z % p.phases;
  const int n0 = blockIdx.x * kTileN;
  const int m0 = blockIdx.y * kTileM;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int warp_m = warp / 2;
  const int warp_n = warp % 2;
  const int needed = kTileN + (p.taps - 1) * p.dilation;
  const int first = n0 - p.padding;
  const int chunks = p.input.cols / kTileK;
  const int steps = chunks * p.taps;

  unsigned sums[4][kColumns][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int ni = 0; ni < kColumns; ++ni) sums[mi][ni][0] = sums[mi][ni][1] = 0u;

  uint4 raw[kPieces][2];
  uint4 packed[kPieces];
  unsigned real = load_input(p, item, first, needed, 0, raw);
  transform_input(p, item, 0, raw, real, packed);
#pragma unroll
  for (int stage = 0; stage < kStages - 1; ++stage) {
    if (stage < steps) load_weights(p, weight_tap<kTransposed>(p, phase, stage % p.taps), m0, (stage / p.taps) * kTileK, weights[stage]);
    else asm volatile("cp.async.commit_group;\n" ::);
  }
  store_input(packed, inputs);
  for (int step = 0; step < steps; ++step) {
    const int chunk = step / p.taps;
    const int tap = step % p.taps;
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kStages - 2));
    __syncthreads();
    const int ahead = step + kStages - 1;
    if (ahead < steps) load_weights(p, weight_tap<kTransposed>(p, phase, ahead % p.taps), m0, (ahead / p.taps) * kTileK, weights[ahead % kStages]);
    else asm volatile("cp.async.commit_group;\n" ::);
    // The next chunk loads during the first tap and is transformed after the second.
    if (tap == 0 && chunk + 1 < chunks) real = load_input(p, item, first, needed, (chunk + 1) * kTileK, raw);
    const __half(*a)[kStride] = weights[step % kStages];
    const int shift = tap * p.dilation;
#pragma unroll
    for (int k = 0; k < kTileK; k += 16) {
      unsigned a_fragments[4][4];
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) load_matrices(a_fragments[mi], &a[warp_m * 64 + mi * 16 + lane % 16][k + (lane / 16) * 8]);
#pragma unroll
      for (int nj = 0; nj < kColumns / 2; ++nj) {
        unsigned b_fragments[4];
        const int n = warp_n * kWarpN + nj * 16 + lane % 8 + (lane / 16) * 8;
        load_matrices(b_fragments, &inputs[n + shift][k + ((lane / 8) % 2) * 8]);
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          multiply(sums[mi][nj * 2], a_fragments[mi], b_fragments[0], b_fragments[1]);
          multiply(sums[mi][nj * 2 + 1], a_fragments[mi], b_fragments[2], b_fragments[3]);
        }
      }
    }
    if (tap == min(1, p.taps - 1) && chunk + 1 < chunks) transform_input(p, item, (chunk + 1) * kTileK, raw, real, packed);
    if (tap == p.taps - 1 && chunk + 1 < chunks) {
      __syncthreads();
      store_input(packed, inputs);
    }
  }
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  float* stage = reinterpret_cast<float*>(storage);
  float* scratch = stage + kPassRows * kStageStride;
  const float* bias = reinterpret_cast<const float*>(p.bias);
#pragma unroll
  for (int pass = 0; pass < kTileN / kPassRows; ++pass) {
    __syncthreads();
    if (warp_n * kWarpN / kPassRows == pass) {
      const int base = warp_n * kWarpN - pass * kPassRows;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int m = warp_m * 64 + mi * 16 + lane / 4 + half * 8;
          const float shift = p.bias != 0 ? bias[m0 + m] : 0.0f;
#pragma unroll
          for (int ni = 0; ni < kColumns; ++ni) {
            const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&sums[mi][ni][half]));
            const int n = base + ni * 8 + (lane % 4) * 2;
            stage[n * kStageStride + m] = pair.x + shift;
            stage[(n + 1) * kStageStride + m] = pair.y + shift;
          }
        }
      }
    }
    __syncthreads();
    write_rows<kTransposed>(p, item, phase, n0 + pass * kPassRows, m0, stage, scratch);
  }
}

extern "C" __global__ void __launch_bounds__(kThreads, 2) conv_mma_128(ConvParams p) { conv<128, false>(p); }

extern "C" __global__ void __launch_bounds__(kThreads, 2) conv_mma_64(ConvParams p) { conv<64, false>(p); }

extern "C" __global__ void __launch_bounds__(kThreads, 2) conv_transposed_128(ConvParams p) { conv<128, true>(p); }

extern "C" __global__ void __launch_bounds__(kThreads, 2) conv_transposed_64(ConvParams p) { conv<64, true>(p); }
