// A matrix product over 8-bit weights on tensor cores: Y[rows, outputs] = X[rows, inputs] · W
// · scale, W int8 `[inputs, outputs]` with one fp32 scale per output. A decode step of a few
// rows spends its time reading weights, and these are half the bytes of bf16.
//
// A block of eight warps computes `kOutputs` outputs for up to `kRows` rows over one share of
// the inputs; the row tile follows the step's rows, so a step of a few rows does not pay for
// many, and one of many still reads the weights once. For each chunk of 64 inputs it stages
// the weights and the rows in shared memory as fp16, then each warp multiplies its eighth of
// the outputs against every row; the next chunks are read into registers meanwhile. Sums are
// fp32. With the inputs split into shares, every share stores its part of the sum on its own:
// added into one place as they finish, the parts would round differently from run to run.
#include "mma.cuh"
#include <cuda_bf16.h>

constexpr int kChunk = 64;
constexpr int kThreads = 256;

struct W8Params {
  unsigned long long x;      // bf16 [rows, inputs]
  unsigned long long w;      // int8 [inputs, outputs]
  unsigned long long scale;  // f32 [outputs]
  unsigned long long y;      // f32 [split, rows, outputs]
  int rows;
  int start;                 // the rows this launch computes: tiles of the grid from `start`
  int end;
  int outputs;
  int inputs;
  int split;                 // shares the inputs are cut into, one block each
};

// The 8-value pieces of a staged chunk each thread carries, of the weights and of the rows.
template <int kRows, int kOutputs>
struct Raw {
  static constexpr int weight_pieces = kChunk * kOutputs / 8 / kThreads;
  static constexpr int row_total = kRows * kChunk / 8;
  // The smallest row tile has fewer pieces than the block has threads.
  static constexpr int row_pieces = (row_total + kThreads - 1) / kThreads;
  unsigned long long weights[weight_pieces];
  uint4 rows[row_pieces];
  unsigned real;
};

template <int kRows, int kOutputs>
__device__ __forceinline__ void load(const W8Params& p, int m0, int n0, int column, Raw<kRows, kOutputs>& raw) {
  const signed char* w = reinterpret_cast<const signed char*>(p.w);
#pragma unroll
  for (int index = 0; index < Raw<kRows, kOutputs>::weight_pieces; ++index) {
    const int piece = threadIdx.x + index * kThreads;
    const int k = piece / (kOutputs / 8);
    raw.weights[index] = *reinterpret_cast<const unsigned long long*>(w + (long long)(column + k) * p.outputs + m0 + (piece % (kOutputs / 8)) * 8);
  }
  raw.real = 0;
#pragma unroll
  for (int index = 0; index < Raw<kRows, kOutputs>::row_pieces; ++index) {
    const int piece = threadIdx.x + index * kThreads;
    const int row = n0 + piece / (kChunk / 8);
    if (piece >= Raw<kRows, kOutputs>::row_total || row >= p.end) continue;
    raw.real |= 1u << index;
    raw.rows[index] = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.x) + (long long)row * p.inputs + column + (piece % (kChunk / 8)) * 8);
  }
}

// Stages the pieces as fp16; rows past the last are zero.
template <int kRows, int kOutputs>
__device__ __forceinline__ void stage(const Raw<kRows, kOutputs>& raw, __half (*weights)[kOutputs + 8], __half (*rows)[kChunk + 8]) {
#pragma unroll
  for (int index = 0; index < Raw<kRows, kOutputs>::weight_pieces; ++index) {
    const int piece = threadIdx.x + index * kThreads;
    const signed char* bytes = reinterpret_cast<const signed char*>(&raw.weights[index]);
    __align__(16) __half values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) values[j] = __int2half_rn(bytes[j]);
    *reinterpret_cast<uint4*>(&weights[piece / (kOutputs / 8)][(piece % (kOutputs / 8)) * 8]) = *reinterpret_cast<const uint4*>(values);
  }
#pragma unroll
  for (int index = 0; index < Raw<kRows, kOutputs>::row_pieces; ++index) {
    const int piece = threadIdx.x + index * kThreads;
    if (piece >= Raw<kRows, kOutputs>::row_total) continue;
    const __nv_bfloat16* wide = reinterpret_cast<const __nv_bfloat16*>(&raw.rows[index]);
    const bool real = raw.real >> index & 1u;
    __align__(16) __half values[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) values[j] = __float2half(real ? __bfloat162float(wide[j]) : 0.0f);
    *reinterpret_cast<uint4*>(&rows[piece / (kChunk / 8)][(piece % (kChunk / 8)) * 8]) = *reinterpret_cast<const uint4*>(values);
  }
}

// Grid (outputs / kOutputs, split, tiles of kRows over the launch's rows).
template <int kRows, int kOutputs>
__device__ __forceinline__ void product(const W8Params& p) {
  constexpr int kWarp = kOutputs / 8;
  // 8-output columns a warp holds: one or two.
  constexpr int kColumns = kWarp / 8;
  // Staged rows are a little longer than their values, so fragment loads do not collide on banks.
  __shared__ __align__(16) __half weights[kChunk][kOutputs + 8];
  __shared__ __align__(16) __half rows[kRows][kChunk + 8];
  const int m0 = blockIdx.x * kOutputs;
  const int n0 = p.start + blockIdx.z * kRows;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int share = p.inputs / p.split;
  const int first = blockIdx.y * share;

  float sums[kRows / 16][kColumns][4];
#pragma unroll
  for (int mi = 0; mi < kRows / 16; ++mi)
#pragma unroll
    for (int ni = 0; ni < kColumns; ++ni)
#pragma unroll
      for (int j = 0; j < 4; ++j) sums[mi][ni][j] = 0.0f;

  // Chunks are read this many ahead of the one being multiplied: a step of a few rows spends
  // its time waiting for weights, and one chunk in flight leaves the memory mostly idle. More
  // rows carry more per chunk, so fewer are held.
  constexpr int kAhead = kRows == 16 ? (kOutputs == 64 ? 6 : 4) : kRows == 32 ? 3 : 2;
  const int end = first + share;
  Raw<kRows, kOutputs> raw[kAhead];
#pragma unroll
  for (int stage_index = 0; stage_index < kAhead; ++stage_index) {
    if (first + stage_index * kChunk < end) load(p, m0, n0, first + stage_index * kChunk, raw[stage_index]);
  }
  for (int base = first; base < end; base += kAhead * kChunk) {
#pragma unroll
    for (int stage_index = 0; stage_index < kAhead; ++stage_index) {
      const int column = base + stage_index * kChunk;
      if (column >= end) break;
      stage(raw[stage_index], weights, rows);
      __syncthreads();
      if (column + kAhead * kChunk < end) load(p, m0, n0, column + kAhead * kChunk, raw[stage_index]);
#pragma unroll
      for (int k = 0; k < kChunk; k += 16) {
        unsigned a[kRows / 16][4];
#pragma unroll
        for (int mi = 0; mi < kRows / 16; ++mi) load_matrices(a[mi], &rows[mi * 16 + lane % 16][k + (lane / 16) * 8]);
        // Four 8 by 8 pieces: two columns of 8 outputs. A warp with one column reads past
        // it into its neighbour's, or the row's padding, and leaves that half unused.
        unsigned b[4];
        load_matrices_transposed(b, &weights[k + lane % 8 + ((lane / 8) % 2) * 8][warp * kWarp + (lane / 16) * 8]);
#pragma unroll
        for (int mi = 0; mi < kRows / 16; ++mi) {
          multiply_f32(sums[mi][0], a[mi], b[0], b[1]);
          if (kColumns == 2) multiply_f32(sums[mi][kColumns - 1], a[mi], b[2], b[3]);
        }
      }
      __syncthreads();
    }
  }

  // A thread holds rows `lane / 4` and `lane / 4 + 8` of each 16, for two outputs of each 8.
  const float* scale = reinterpret_cast<const float*>(p.scale);
  float* y = reinterpret_cast<float*>(p.y);
#pragma unroll
  for (int mi = 0; mi < kRows / 16; ++mi) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const int row = n0 + mi * 16 + lane / 4 + half * 8;
      if (row >= p.end) continue;
#pragma unroll
      for (int ni = 0; ni < kColumns; ++ni) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int output = m0 + warp * kWarp + ni * 8 + (lane % 4) * 2 + j;
          const float value = sums[mi][ni][half * 2 + j] * scale[output];
          y[((long long)blockIdx.y * p.rows + row) * p.outputs + output] = value;
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_16_64(W8Params p) { product<16, 64>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_32_64(W8Params p) { product<32, 64>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_64_64(W8Params p) { product<64, 64>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_128_64(W8Params p) { product<128, 64>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_16_128(W8Params p) { product<16, 128>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_32_128(W8Params p) { product<32, 128>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_64_128(W8Params p) { product<64, 128>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_128_128(W8Params p) { product<128, 128>(p); }
