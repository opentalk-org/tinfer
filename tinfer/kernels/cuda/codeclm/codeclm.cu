// The codec language model's own kernels: a batch of rows, each one position of some stream,
// goes through a transformer layer whose keys and values live in pages of a shared pool.
//
// A row attends to two runs of positions, each listed by a page table: a voice's prefix, which
// every stream of that voice reads, and the row's own stream up to and including itself.
#include "codeclm.cuh"

// A row's input: a text token's embedding, or the sum of its codes' rows of `table`, one
// codebook after another in it. `tokens` is absent for rows that are all codes.
struct EmbedParams {
  unsigned long long tokens;
  unsigned long long text;
  unsigned long long codes;
  unsigned long long table;
  unsigned long long output;
  int rows;
  int width;
  int codebooks;
  int codebook_size;
  int table_bf16;
};

extern "C" __global__ void codeclm_embed(EmbedParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (long long)p.rows * p.width) return;
  const int row = index / p.width;
  const int col = index % p.width;
  const int token = p.tokens == 0 ? -1 : reinterpret_cast<const int*>(p.tokens)[row];
  float value = 0.0f;
  if (token >= 0) {
    value = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.text)[(long long)token * p.width + col]);
  } else {
    const int* codes = reinterpret_cast<const int*>(p.codes) + (long long)row * p.codebooks;
    for (int codebook = 0; codebook < p.codebooks; ++codebook) {
      const long long at = ((long long)codebook * p.codebook_size + codes[codebook]) * p.width + col;
      value += p.table_bf16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p.table)[at]) : reinterpret_cast<const float*>(p.table)[at];
    }
  }
  reinterpret_cast<float*>(p.output)[index] = value;
}

// RMS norm of fp32 rows with a scale per column. With `parts`, the parts of a product that
// the rows are owed are added to them first, in order, and the rows are written back;
// without `output`, that is all. What an adapter adds to the product goes into its first
// part before that.
//
// A step of a few rows runs this 75 times, and one block a row kept one multiprocessor a
// row busy while the rest stood idle, for as long as a small product takes. So a row is
// eight blocks, or four when the rows are many. The squares are summed as one block of 256
// threads would: thread `t` over its columns `t + 256 i` in order, a warp over its threads,
// then the warps in order. A block stands for one or two of those warps, warp `w` being the
// columns `c` with `c % 256 / 32 == w`, and the blocks of a row meet to add their sums, so
// they must all be resident.
//
// A thread reads everything it adds before it stores anything, so no load waits for a store.
constexpr int kNormShares = 8;
constexpr int kNormWarps = 8;
// Warps a block takes at most.
constexpr int kNormTurns = 2;
constexpr int kNormLanes = 32;
constexpr int kNormThreads = 128;
constexpr int kNormGroups = kNormThreads / kNormLanes;
constexpr int kNormStride = kNormWarps * kNormLanes;
// Columns of a lane: rows of up to 4096 values. The threads of a lane take them in turn.
constexpr int kNormColumns = 16;
constexpr int kNormTakes = kNormColumns / kNormGroups;

// Where the blocks of a row meet. All zero between launches.
struct Meeting {
  int arrived;
  int left;
  float squares[kNormWarps];
  int unused[6];
};

struct NormParams {
  unsigned long long input;
  unsigned long long scale;
  unsigned long long output;
  unsigned long long parts;  // f32 [kNormShares, rows, width] or 0
  unsigned long long meet;   // Meeting [rows], or 0 without `output`
  Added added;
  int rows;
  int width;
  int output_bf16;
};

// Counts this block in at its row's meeting once its sums of squares are left there, waits
// for the others, and gives the sum of all in the order of the warps. The last to leave
// clears the meeting.
__device__ __forceinline__ float met(Meeting* meeting) {
  __threadfence();
  atomicAdd(&meeting->arrived, 1);
  while (*reinterpret_cast<volatile int*>(&meeting->arrived) < (int)gridDim.x) {
  }
  __threadfence();
  float sum = 0.0f;
  for (int warp = 0; warp < kNormWarps; ++warp) sum += meeting->squares[warp];
  if (atomicAdd(&meeting->left, 1) == (int)gridDim.x - 1) {
    meeting->arrived = 0;
    meeting->left = 0;
  }
  return sum;
}

// Grid (8 or 4, rows): with 4, a block takes two of the warps, one after the other.
extern "C" __global__ void __launch_bounds__(kNormThreads) codeclm_norm(NormParams p) {
  __shared__ float staged[kNormColumns][kNormLanes];
  __shared__ float shared_factor;
  const int row = blockIdx.y;
  const int lane = threadIdx.x % kNormLanes;
  const int group = threadIdx.x / kNormLanes;
  const int turns = kNormWarps / gridDim.x;
  float* input = reinterpret_cast<float*>(p.input) + (long long)row * p.width;
  const float* parts = reinterpret_cast<const float*>(p.parts);
  const float* added = parts == nullptr ? nullptr : added_to(p.added, row, p.width);
  Meeting* meeting = reinterpret_cast<Meeting*>(p.meet) + row;
  float values[kNormTurns][kNormTakes];
#pragma unroll
  for (int turn = 0; turn < kNormTurns; ++turn) {
    if (turn >= turns) break;
    const int warp = blockIdx.x + turn * gridDim.x;
    const int first = warp * kNormLanes + lane;
#pragma unroll
    for (int take = 0; take < kNormTakes; ++take) {
      const int col = first + (group + take * kNormGroups) * kNormStride;
      values[turn][take] = col < p.width ? input[col] : 0.0f;
    }
    if (parts != nullptr) {
#pragma unroll
      for (int take = 0; take < kNormTakes; ++take) {
        const int col = first + (group + take * kNormGroups) * kNormStride;
        if (col >= p.width) continue;
        float owed[kNormShares];
#pragma unroll
        for (int share = 0; share < kNormShares; ++share) owed[share] = parts[((long long)share * p.rows + row) * p.width + col];
        if (added != nullptr) owed[0] += added[col];
#pragma unroll
        for (int share = 0; share < kNormShares; ++share) values[turn][take] += owed[share];
      }
#pragma unroll
      for (int take = 0; take < kNormTakes; ++take) {
        const int col = first + (group + take * kNormGroups) * kNormStride;
        if (col < p.width) input[col] = values[turn][take];
      }
    }
    if (p.output == 0) continue;
#pragma unroll
    for (int take = 0; take < kNormTakes; ++take) staged[group + take * kNormGroups][lane] = values[turn][take];
    __syncthreads();
    if (group == 0) {
      float squares = 0.0f;
#pragma unroll
      for (int index = 0; index < kNormColumns; ++index) squares += staged[index][lane] * staged[index][lane];
      for (int offset = 16; offset > 0; offset /= 2) squares += __shfl_xor_sync(0xffffffffu, squares, offset);
      if (lane == 0) meeting->squares[warp] = squares;
    }
    __syncthreads();
  }
  if (p.output == 0) return;
  if (threadIdx.x == 0) shared_factor = rsqrtf(met(meeting) / p.width + 1e-6f);
  __syncthreads();
  const float factor = shared_factor;
  const float* scale = reinterpret_cast<const float*>(p.scale);
#pragma unroll
  for (int turn = 0; turn < kNormTurns; ++turn) {
    if (turn >= turns) break;
    const int first = (blockIdx.x + turn * gridDim.x) * kNormLanes + lane;
#pragma unroll
    for (int take = 0; take < kNormTakes; ++take) {
      const int col = first + (group + take * kNormGroups) * kNormStride;
      if (col >= p.width) continue;
      const float value = values[turn][take] * factor * scale[col];
      const long long at = (long long)row * p.width + col;
      if (p.output_bf16) reinterpret_cast<__nv_bfloat16*>(p.output)[at] = __float2bfloat16(value);
      else reinterpret_cast<float*>(p.output)[at] = value;
    }
  }
}

// Splits a row's projection `[32 + 8 + 8 heads, 128]` into its queries, key and value: queries
// and keys are normed per head and rotated to the row's position, and the key and value go
// straight into the row's place in the pool. One block of 64 threads per (head, row), each
// thread a pair of rotated dimensions.
struct ProjectParams {
  unsigned long long input;
  unsigned long long queries;
  RowIndex index;
  Cache cache;
  unsigned long long query_scale;
  unsigned long long key_scale;
  unsigned long long frequencies;
  Added added;
};

extern "C" __global__ void codeclm_project(ProjectParams p) {
  const int head = blockIdx.x;
  const int row = blockIdx.y;
  const int half = kHeadDim / 2;
  const float* source = reinterpret_cast<const float*>(p.input) + ((long long)row * (kQueryHeads + 2 * kKeyHeads) + head) * kHeadDim;
  float low = source[threadIdx.x];
  float high = source[threadIdx.x + half];
  const float* added = added_to(p.added, row, (kQueryHeads + 2 * kKeyHeads) * kHeadDim);
  if (added != nullptr) {
    low += added[head * kHeadDim + threadIdx.x];
    high += added[head * kHeadDim + threadIdx.x + half];
  }
  const bool value_head = head >= kQueryHeads + kKeyHeads;
  if (!value_head) {
    const float factor = rsqrtf(block_sum(low * low + high * high) / kHeadDim + 1e-6f);
    const float* scale = reinterpret_cast<const float*>(head < kQueryHeads ? p.query_scale : p.key_scale);
    low *= factor * scale[threadIdx.x];
    high *= factor * scale[threadIdx.x + half];
    const float angle = reinterpret_cast<const int*>(p.index.rotary)[row] * reinterpret_cast<const float*>(p.frequencies)[threadIdx.x];
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    const float rotated = low * cosine - high * sine;
    high = low * sine + high * cosine;
    low = rotated;
  }
  if (head < kQueryHeads) {
    float* queries = reinterpret_cast<float*>(p.queries) + ((long long)row * kQueryHeads + head) * kHeadDim;
    queries[threadIdx.x] = low;
    queries[threadIdx.x + half] = high;
    return;
  }
  const int table = reinterpret_cast<const int*>(p.index.own_table)[row];
  const int position = reinterpret_cast<const int*>(p.index.position)[row];
  const int key_head = (head - kQueryHeads) % kKeyHeads;
  __nv_bfloat16* target = reinterpret_cast<__nv_bfloat16*>(value_head ? p.cache.values : p.cache.keys) + page_offset(p.cache, table, position, key_head);
  target[threadIdx.x] = __float2bfloat16(low);
  target[threadIdx.x + half] = __float2bfloat16(high);
}

// The MLP's gate: `silu(gate) * up` over a row's `[gate, up]` halves.
struct GateParams {
  unsigned long long input;
  unsigned long long output;
  Added added;
  int rows;
  int width;
};

extern "C" __global__ void codeclm_gate(GateParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (long long)p.rows * p.width) return;
  const int row = index / p.width;
  const int col = index % p.width;
  const float* input = reinterpret_cast<const float*>(p.input) + (long long)row * 2 * p.width;
  float gate = input[col];
  float up = input[p.width + col];
  const float* added = added_to(p.added, row, 2 * p.width);
  if (added != nullptr) {
    gate += added[col];
    up += added[p.width + col];
  }
  reinterpret_cast<__nv_bfloat16*>(p.output)[index] = __float2bfloat16(gate / (1.0f + __expf(-gate)) * up);
}
