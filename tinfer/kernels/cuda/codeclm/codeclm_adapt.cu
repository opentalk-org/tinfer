// A low-rank addition to a matrix product, for the rows of a pass that have an adapter:
// D[row] = ((X[row] · A · a_scale) · B) · b_scale, which the kernel that reads the product
// adds to it: nothing here waits for the product, so all of it runs beside it. A int8 `[inputs, rank]` and B int8
// `[rank, outputs]` of the row's adapter, each with one fp32 scale per output. Ranks are
// multiples of 16, so a row of either matrix is read in whole 16-byte pieces.
//
// The host lists the rows that have an adapter, those of one adapter next to each other, and
// each position's adapter. A block takes a tile of 16 positions and, for each run of them
// that shares an adapter, stages that adapter's weights once: rows of one adapter read it
// together. The tiles in use come first, and the grid has a lane of blocks for only some of
// them: a block goes on to every tile its lane's count further, until one is empty, so the
// tiles a pass rarely uses start no blocks. Three kernels make the sum:
//   `down` writes X · A as parts, one per share of 256 inputs: A has few outputs, which
//          make few blocks, and a block per share keeps the device reading;
//   `sum`  adds the parts in a fixed order, so the result is the same on every run, into
//          one fp16 row per position: `up` has a block per 64 outputs, and each would read
//          every part again;
//   `up`   multiplies that by B. Every row is at one position, so no two blocks write to
//          one place.
#include "mma.cuh"
#include <cuda_bf16.h>

constexpr int kChunk = 64;
constexpr int kTile = 16;
constexpr int kOutputs = 64;
constexpr int kThreads = 256;
// Chunks of a share: a block reads them all at once and then multiplies one after another.
constexpr int kShare = 4;

// One matrix of one adapter.
struct Entry {
  unsigned long long a;        // int8 [inputs, rank]
  unsigned long long a_scale;  // f32 [rank]
  unsigned long long b;        // int8 [rank, outputs]
  unsigned long long b_scale;  // f32 [outputs]
};

struct Adapting {
  unsigned long long order;   // int32 [positions]: the row at each position
  unsigned long long slots;   // int32 [positions]: its adapter, negative past the last row
  unsigned long long rows;    // int32 [rows]: each row's adapter, for the kernels that add
  unsigned long long table;   // Entry [adapters, matrices]
  unsigned long long ranks;   // int32 [adapters]
  int rank;                   // the largest rank: the width of a part
  int matrices;
};

struct AdaptParams {
  unsigned long long x;      // bf16 [rows, inputs]
  unsigned long long added;  // f32 [rows, outputs]: written for the rows that have an adapter
  unsigned long long parts;  // f32 [shares, positions, rank]
  unsigned long long low;    // fp16 [positions, rank]: the parts summed
  Adapting adapting;
  int positions;
  int inputs;
  int outputs;
  int matrix;
};

// The positions of a tile from `from` on that share its adapter end before this one.
__device__ __forceinline__ int run_end(const int* slots, int from) {
  int end = from + 1;
  while (end < kTile && slots[end] == slots[from]) ++end;
  return end;
}

__device__ __forceinline__ Entry entry_of(const AdaptParams& p, int slot) {
  return reinterpret_cast<const Entry*>(p.adapting.table)[(long long)slot * p.adapting.matrices + p.matrix];
}

// A thread's 16 weights of a chunk: row `threadIdx.x / 4`, piece `threadIdx.x % 4` of the 64
// columns from `column`; zero past `row_limit` and `column_limit`.
__device__ __forceinline__ uint4 load_weights(const signed char* w, int stride, int row, int row_limit, int column, int column_limit) {
  row += threadIdx.x / 4;
  column += (threadIdx.x % 4) * 16;
  if (row >= row_limit || column >= column_limit) return make_uint4(0, 0, 0, 0);
  return *reinterpret_cast<const uint4*>(w + (long long)row * stride + column);
}

__device__ __forceinline__ void stage_weights(const uint4& raw, __half (*weights)[kOutputs + 8]) {
  const signed char* bytes = reinterpret_cast<const signed char*>(&raw);
  __align__(16) __half values[16];
#pragma unroll
  for (int index = 0; index < 16; ++index) values[index] = __int2half_rn(bytes[index]);
  __half* staged = &weights[threadIdx.x / 4][(threadIdx.x % 4) * 16];
  *reinterpret_cast<uint4*>(staged) = *reinterpret_cast<const uint4*>(values);
  *reinterpret_cast<uint4*>(staged + 8) = *reinterpret_cast<const uint4*>(values + 8);
}

// sums += rows · weights over one staged chunk: a warp holds 8 of the 64 outputs for all 16 rows.
__device__ __forceinline__ void multiply(float (&sums)[4], const __half (*rows)[kChunk + 8], const __half (*weights)[kOutputs + 8]) {
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
#pragma unroll
  for (int k = 0; k < kChunk; k += 16) {
    unsigned a[4];
    load_matrices(a, &rows[lane % 16][k + (lane / 16) * 8]);
    // Only the first two pieces are this warp's outputs; the others are its neighbour's, or
    // the row's padding.
    unsigned b[4];
    load_matrices_transposed(b, &weights[k + lane % 8 + ((lane / 8) % 2) * 8][warp * 8 + (lane / 16) * 8]);
    multiply_f32(sums, a, b[0], b[1]);
  }
}

// Grid (rank / 64, inputs / 256, lanes): each share's part of X · A, scaled.
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_adapt_down(AdaptParams p) {
  __shared__ __align__(16) __half weights[kChunk][kOutputs + 8];
  __shared__ __align__(16) __half rows[kTile][kChunk + 8];
  const int j0 = blockIdx.x * kOutputs;
  const int first = blockIdx.y * kShare * kChunk;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int row = threadIdx.x / 16;
  const int at = (threadIdx.x % 16) * 4;
  const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(p.x);

  for (int n0 = blockIdx.z * kTile; n0 < p.positions && reinterpret_cast<const int*>(p.adapting.slots)[n0] >= 0; n0 += gridDim.z * kTile) {
    const int* order = reinterpret_cast<const int*>(p.adapting.order) + n0;
    const int* slots = reinterpret_cast<const int*>(p.adapting.slots) + n0;
    float* parts = reinterpret_cast<float*>(p.parts) + ((long long)blockIdx.y * p.positions + n0) * p.adapting.rank;
    for (int from = 0; from < kTile && slots[from] >= 0;) {
      const int to = run_end(slots, from);
      const int rank = reinterpret_cast<const int*>(p.adapting.ranks)[slots[from]];
      const Entry entry = entry_of(p, slots[from]);
      if (j0 < rank) {
        const bool real = row >= from && row < to;
        // Every chunk of the share is asked for before the first is multiplied: a block spends
        // its time waiting for memory, and waits for all of them at once.
        uint4 raw_weights[kShare];
        unsigned long long raw_rows[kShare];
#pragma unroll
        for (int chunk = 0; chunk < kShare; ++chunk) {
          const int column = first + chunk * kChunk;
          raw_weights[chunk] = load_weights(reinterpret_cast<const signed char*>(entry.a), rank, column, p.inputs, j0, rank);
          raw_rows[chunk] = real ? *reinterpret_cast<const unsigned long long*>(x + (long long)order[row] * p.inputs + column + at) : 0ull;
        }
        float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int chunk = 0; chunk < kShare; ++chunk) {
          stage_weights(raw_weights[chunk], weights);
          const __nv_bfloat16* wide = reinterpret_cast<const __nv_bfloat16*>(&raw_rows[chunk]);
#pragma unroll
          for (int index = 0; index < 4; ++index) rows[row][at + index] = __float2half(__bfloat162float(wide[index]));
          __syncthreads();
          multiply(sums, rows, weights);
          __syncthreads();
        }
        // A thread holds rows `lane / 4` and `lane / 4 + 8`, for two of its warp's outputs.
        const float* scale = reinterpret_cast<const float*>(entry.a_scale);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int mine = lane / 4 + half * 8;
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int output = j0 + warp * 8 + (lane % 4) * 2 + j;
            if (mine >= from && mine < to && output < rank) parts[(long long)mine * p.adapting.rank + output] = sums[half * 2 + j] * scale[output];
          }
        }
      }
      from = to;
    }
  }
}

// One thread per position and column of the low-rank product: its parts summed, as fp16.
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_adapt_sum(AdaptParams p) {
  const long long element = (long long)blockIdx.x * kThreads + threadIdx.x;
  const int position = element / p.adapting.rank;
  const int column = element % p.adapting.rank;
  if (position >= p.positions) return;
  const int slot = reinterpret_cast<const int*>(p.adapting.slots)[position];
  if (slot < 0 || column >= reinterpret_cast<const int*>(p.adapting.ranks)[slot]) return;
  const float* parts = reinterpret_cast<const float*>(p.parts) + (long long)position * p.adapting.rank + column;
  float sum = 0.0f;
  for (int share = 0; share < p.inputs / (kShare * kChunk); ++share) sum += parts[(long long)share * p.positions * p.adapting.rank];
  reinterpret_cast<__half*>(p.low)[element] = __float2half(sum);
}

// Grid (outputs / 64, 1, lanes): the low-rank product times B, scaled.
extern "C" __global__ void __launch_bounds__(kThreads) codeclm_adapt_up(AdaptParams p) {
  __shared__ __align__(16) __half weights[kChunk][kOutputs + 8];
  __shared__ __align__(16) __half rows[kTile][kChunk + 8];
  const int m0 = blockIdx.x * kOutputs;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  // The first half of the threads each stage 8 values of a row.
  const int row = threadIdx.x / 8;
  const int at = (threadIdx.x % 8) * 8;
  float* added = reinterpret_cast<float*>(p.added);

  for (int n0 = blockIdx.z * kTile; n0 < p.positions && reinterpret_cast<const int*>(p.adapting.slots)[n0] >= 0; n0 += gridDim.z * kTile) {
    const int* order = reinterpret_cast<const int*>(p.adapting.order) + n0;
    const int* slots = reinterpret_cast<const int*>(p.adapting.slots) + n0;
    const __half* low = reinterpret_cast<const __half*>(p.low) + (long long)n0 * p.adapting.rank;
    for (int from = 0; from < kTile && slots[from] >= 0;) {
      const int to = run_end(slots, from);
      const int rank = reinterpret_cast<const int*>(p.adapting.ranks)[slots[from]];
      const Entry entry = entry_of(p, slots[from]);
      float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int column = 0; column < rank; column += kChunk) {
        stage_weights(load_weights(reinterpret_cast<const signed char*>(entry.b), p.outputs, column, rank, m0, p.outputs), weights);
        if (row < kTile) {
          const bool real = row >= from && row < to && column + at < rank;
          *reinterpret_cast<uint4*>(&rows[row][at]) = real ? *reinterpret_cast<const uint4*>(low + (long long)row * p.adapting.rank + column + at) : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        multiply(sums, rows, weights);
        __syncthreads();
      }
      const float* scale = reinterpret_cast<const float*>(entry.b_scale);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int mine = lane / 4 + half * 8;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int output = m0 + warp * 8 + (lane % 4) * 2 + j;
          if (mine >= from && mine < to) added[(long long)order[mine] * p.outputs + output] = sums[half * 2 + j] * scale[output];
        }
      }
      from = to;
    }
  }
}
