// A matrix product over 8-bit weights on tensor cores: Y[rows, outputs] = X[rows, inputs] · W
// · scale, W int8 `[inputs, outputs]` with one fp32 scale per output. A decode step of a few
// rows spends its time reading weights, and these are half the bytes of bf16.
//
// A block of eight warps computes `kOutputs` outputs for up to `kRows` rows over one share of
// the inputs. The tile balances reuse across rows against the number of blocks that can
// work in parallel. For each chunk of 64 inputs it stages
// the weights and the rows in shared memory as fp16, then each warp multiplies its eighth of
// the outputs against every row; the next chunks are read into registers meanwhile. Sums are
// fp32. With the inputs split into shares, every share stores its part of the sum on its own:
// added into one place as they finish, the parts would round differently from run to run.
#include "weights.cuh"

constexpr int kChunk = 64;
constexpr int kThreads = 256;

struct W8Params {
  unsigned long long x;      // fp16 [rows, inputs]
  unsigned long long w;      // int8 [inputs, outputs]
  unsigned long long scale;  // f32 [outputs]
  unsigned long long y;      // f32 [split, rows, outputs]
  int rows;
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
};

template <bool Async, int kRows, int kOutputs>
__device__ __forceinline__ void load(const W8Params& p, int m0, int n0, int column, Raw<kRows, kOutputs>& raw) {
  const signed char* w = reinterpret_cast<const signed char*>(p.w);
#pragma unroll
  for (int index = 0; index < Raw<kRows, kOutputs>::weight_pieces; ++index) {
    const int piece = threadIdx.x + index * kThreads;
    const int k = piece / (kOutputs / 8);
    raw.weights[index] = *reinterpret_cast<const unsigned long long*>(w + (column + k) * p.outputs + m0 + (piece % (kOutputs / 8)) * 8);
  }
  if constexpr (!Async) {
#pragma unroll
    for (int index = 0; index < Raw<kRows, kOutputs>::row_pieces; ++index) {
      const int piece = threadIdx.x + index * kThreads;
      const int row = n0 + piece / (kChunk / 8);
      if (piece >= Raw<kRows, kOutputs>::row_total) continue;
      const int at = row * p.inputs + column + (piece % (kChunk / 8)) * 8;
      const auto* x = reinterpret_cast<const __half*>(p.x);
      raw.rows[index] = row < p.rows ? *reinterpret_cast<const uint4*>(x + at) : make_uint4(0, 0, 0, 0);
    }
  }
}

// Stages the pieces as fp16; rows past the last are zero.
template <bool Async, int kRows, int kOutputs>
__device__ __forceinline__ void stage(const Raw<kRows, kOutputs>& raw, __half (*weights)[kOutputs + 8], __half (*rows)[kChunk + 8]) {
#pragma unroll
  for (int index = 0; index < Raw<kRows, kOutputs>::weight_pieces; ++index) {
    const int piece = threadIdx.x + index * kThreads;
    const unsigned long long bytes = raw.weights[index];
    *reinterpret_cast<uint4*>(&weights[piece / (kOutputs / 8)][(piece % (kOutputs / 8)) * 8]) = expand_weights(bytes, bytes >> 32);
  }
  if constexpr (!Async) {
#pragma unroll
    for (int index = 0; index < Raw<kRows, kOutputs>::row_pieces; ++index) {
      const int piece = threadIdx.x + index * kThreads;
      if (piece >= Raw<kRows, kOutputs>::row_total) continue;
      *reinterpret_cast<uint4*>(&rows[piece / (kChunk / 8)][(piece % (kChunk / 8)) * 8]) = raw.rows[index];
    }
  }
}

// With several row tiles, stream the reused activations straight from L2 to
// shared memory. A zero-byte source fills the end of a partial tile with zeros.
template <int Rows>
__device__ __forceinline__ void prefetch(const W8Params& p, int start, int column, __half (*rows)[kChunk + 8]) {
  const auto* x = reinterpret_cast<const __half*>(p.x);
#pragma unroll
  for (int piece = threadIdx.x; piece < Rows * 8; piece += kThreads) {
    const int row = piece / 8;
    const int offset = piece % 8 * 8;
    const auto* src = x + (start + row) * p.inputs + column + offset;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(shared_address(&rows[row][offset])), "l"(src), "r"(start + row < p.rows ? 16 : 0) : "memory");
  }
}

template <int kRows, int kOutputs, bool Async, int Chunks, int kBuffers, int Height>
__device__ __forceinline__ void tile(const W8Params& p, int n0,
                                     __half (&weights)[kBuffers][kChunk][kOutputs + 8],
                                     __half (*rows)[Height][kChunk + 8]) {
  constexpr int kWarp = kOutputs / 8;
  // 8-output columns a warp holds: one or two.
  constexpr int kColumns = kWarp / 8;
  const int m0 = blockIdx.x * kOutputs;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int share = Chunks ? Chunks * kChunk : p.inputs / p.split;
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
  constexpr int kAhead = kRows == 16 && kOutputs == 64 ? 6 : kRows <= 32 ? 4 : 2;
  static_assert(kAhead % kBuffers == 0);
  const int end = first + share;
  if constexpr (Async) {
    prefetch<kRows>(p, n0, first, rows[0]);
    asm volatile("cp.async.commit_group;");
  }
  Raw<kRows, kOutputs> raw[kAhead];
#pragma unroll
  for (int stage_index = 0; stage_index < kAhead; ++stage_index) {
    if (first + stage_index * kChunk < end) load<Async>(p, m0, n0, first + stage_index * kChunk, raw[stage_index]);
  }
#pragma unroll
  for (int base = first; base < end; base += kAhead * kChunk) {
#pragma unroll
    for (int stage_index = 0; stage_index < kAhead; ++stage_index) {
      const int column = base + stage_index * kChunk;
      if (column >= end) break;
      auto w = weights[stage_index % kBuffers];
      auto x = rows[stage_index % (Async ? 2 : kBuffers)];
      if constexpr (Async) {
        if (column + kChunk < end) prefetch<kRows>(p, n0, column + kChunk, rows[1 - stage_index % 2]);
        asm volatile("cp.async.commit_group;");
      }
      stage<Async>(raw[stage_index], w, x);
      if constexpr (Async) asm volatile("cp.async.wait_group 1;" ::: "memory");
      __syncthreads();
      if (column + kAhead * kChunk < end) load<Async>(p, m0, n0, column + kAhead * kChunk, raw[stage_index]);
#pragma unroll
      for (int k = 0; k < kChunk; k += 16) {
        unsigned a[kRows / 16][4];
#pragma unroll
        for (int mi = 0; mi < kRows / 16; ++mi) load_matrices(a[mi], &x[mi * 16 + lane % 16][k + (lane / 16) * 8]);
        unsigned b[2 * kColumns];
        if constexpr (kColumns == 1) {
          load_weight_pair(b, &w[k + lane % 16][warp * kWarp]);
        } else {
          load_matrices_transposed(b, &w[k + lane % 8 + ((lane / 8) % 2) * 8][warp * kWarp + (lane / 16) * 8]);
        }
#pragma unroll
        for (int mi = 0; mi < kRows / 16; ++mi) {
          multiply_f32(sums[mi][0], a[mi], b[0], b[1]);
          if constexpr (kColumns == 2) multiply_f32(sums[mi][1], a[mi], b[2], b[3]);
        }
      }
      if constexpr (kBuffers == 1) __syncthreads();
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
      if (row >= p.rows) continue;
#pragma unroll
      for (int ni = 0; ni < kColumns; ++ni) {
        const int col = m0 + warp * kWarp + ni * 8 + (lane % 4) * 2;
        const float2 factor = *reinterpret_cast<const float2*>(scale + col);
        const auto values = make_float2(sums[mi][ni][half * 2] * factor.x, sums[mi][ni][half * 2 + 1] * factor.y);
        *reinterpret_cast<float2*>(y + (blockIdx.y * p.rows + row) * p.outputs + col) = values;
      }
    }
  }
}

// Grid (outputs / kOutputs, split, tiles of kRows over the launch's rows).
template <int kRows, int kOutputs, bool Async, int Chunks = 0>
__device__ __forceinline__ void product(const W8Params& p) {
  // Short tiles can reuse the previous iteration's barrier between buffer
  // swaps. Async copies start before staging, so they also need a barrier
  // after the last read, even when the row buffers alternate.
  constexpr int kBuffers = !Async && (kRows <= 32 || (kRows == 64 && kOutputs == 64)) ? 2 : 1;
  __shared__ __align__(16) __half weights[kBuffers][kChunk][kOutputs + 8];
  __shared__ __align__(16) __half rows[Async ? 2 : kBuffers][kRows][kChunk + 8];
  const int n0 = blockIdx.z * kRows;
  // The last block can skip whole 16-row fragments without fetching all the
  // weights again in a separate launch. All warps take the same branch.
  if constexpr (Async && kRows >= 64) {
    if (p.rows - n0 <= kRows - 32) return tile<kRows - 32, kOutputs, Async, Chunks>(p, n0, weights, rows);
    if (p.rows - n0 <= kRows - 16) return tile<kRows - 16, kOutputs, Async, Chunks>(p, n0, weights, rows);
  }
  tile<kRows, kOutputs, Async, Chunks>(p, n0, weights, rows);
}

extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_16_64(W8Params p) { product<16, 64, false>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_32_64(W8Params p) { product<32, 64, false>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_64_64(W8Params p) { product<64, 64, false>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_16_128(W8Params p) { product<16, 128, false>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_32_128(W8Params p) { product<32, 128, false>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_48_128(W8Params p) { product<48, 128, false>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_64_128(W8Params p) { product<64, 128, false>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_async_16(W8Params p) { product<16, 128, true, 40>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_async_32(W8Params p) { product<32, 128, true, 40>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_async_48(W8Params p) { product<48, 128, true>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_async_64(W8Params p) { product<64, 128, true>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_async_80(W8Params p) { product<80, 128, true>(p); }

// Short row tiles are bandwidth-bound. Unrolling a fixed number of chunks
// per share lets the compiler issue later reads while a chunk is in flight.
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_16_64_k40(W8Params p) { product<16, 64, false, 40>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_32_64_k40(W8Params p) { product<32, 64, false, 40>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_16_128_k8(W8Params p) { product<16, 128, false, 8>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_32_64_k8(W8Params p) { product<32, 64, false, 8>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_16_128_k19(W8Params p) { product<16, 128, false, 19>(p); }
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_w8_32_64_k19(W8Params p) { product<32, 64, false, 19>(p); }
