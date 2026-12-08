// The codec language model's own kernels: a batch of rows, each one position of some stream,
// goes through a transformer layer whose keys and values live in pages of a shared pool.
//
// A row attends to two runs of positions, each listed by a page table: a voice's prefix, which
// every stream of that voice reads, and the row's own stream up to and including itself.
#include "common.cuh"
#include <cuda_bf16.h>

constexpr int kHeadDim = 128;
constexpr int kQueryHeads = 32;
constexpr int kKeyHeads = 8;
constexpr int kGroup = kQueryHeads / kKeyHeads;
constexpr int kPage = 64;

// Per-row int32 arrays: the table and length of the prefix a row reads, its own table, its
// position in it, and the position its rotary embedding takes.
struct RowIndex {
  unsigned long long prefix_table;
  unsigned long long prefix_length;
  unsigned long long own_table;
  unsigned long long position;
  unsigned long long rotary;
  int rows;
};

// One layer's keys and values, bf16 `[pages, 8, 64, 128]`, and the int32 page tables,
// `table_pages` page numbers a table.
struct Cache {
  unsigned long long keys;
  unsigned long long values;
  unsigned long long tables;
  int table_pages;
};

__device__ __forceinline__ long long page_offset(const Cache& cache, int table, int position, int head) {
  const int page = reinterpret_cast<const int*>(cache.tables)[(long long)table * cache.table_pages + position / kPage];
  return (((long long)page * kKeyHeads + head) * kPage + position % kPage) * kHeadDim;
}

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

// RMS norm of fp32 rows with a scale per column; one block per row.
struct NormParams {
  unsigned long long input;
  unsigned long long scale;
  unsigned long long output;
  int rows;
  int width;
  int output_bf16;
};

extern "C" __global__ void codeclm_norm(NormParams p) {
  const float* input = reinterpret_cast<const float*>(p.input) + (long long)blockIdx.x * p.width;
  float squares = 0.0f;
  for (int col = threadIdx.x; col < p.width; col += blockDim.x) squares += input[col] * input[col];
  const float factor = rsqrtf(block_sum(squares) / p.width + 1e-6f);
  const float* scale = reinterpret_cast<const float*>(p.scale);
  for (int col = threadIdx.x; col < p.width; col += blockDim.x) {
    const float value = input[col] * factor * scale[col];
    const long long at = (long long)blockIdx.x * p.width + col;
    if (p.output_bf16) reinterpret_cast<__nv_bfloat16*>(p.output)[at] = __float2bfloat16(value);
    else reinterpret_cast<float*>(p.output)[at] = value;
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
};

extern "C" __global__ void codeclm_project(ProjectParams p) {
  const int head = blockIdx.x;
  const int row = blockIdx.y;
  const int half = kHeadDim / 2;
  const float* source = reinterpret_cast<const float*>(p.input) + ((long long)row * (kQueryHeads + 2 * kKeyHeads) + head) * kHeadDim;
  float low = source[threadIdx.x];
  float high = source[threadIdx.x + half];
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

// Attention of one row's four query heads of a key head over its prefix and then its own
// positions, a page at a time with a running softmax. A block of four warps, one per query
// head; a lane scores two positions of the page and sums four output dimensions.
struct AttendParams {
  unsigned long long queries;
  RowIndex index;
  Cache cache;
  unsigned long long output;
  float scale;
};

__device__ __forceinline__ float warp_max(float value) {
  for (int offset = 16; offset > 0; offset /= 2) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
  return value;
}

__device__ __forceinline__ float warp_sum(float value) {
  for (int offset = 16; offset > 0; offset /= 2) value += __shfl_xor_sync(0xffffffffu, value, offset);
  return value;
}

extern "C" __global__ void __launch_bounds__(128) codeclm_attend(AttendParams p) {
  __shared__ float query[kGroup][kHeadDim];
  __shared__ __align__(16) __nv_bfloat16 key[kPage][kHeadDim];
  __shared__ __align__(16) __nv_bfloat16 value[kPage][kHeadDim];
  __shared__ float weight[kGroup][kPage];
  const int head = blockIdx.x;
  const int row = blockIdx.y;
  const int group = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const float* queries = reinterpret_cast<const float*>(p.queries) + ((long long)row * kQueryHeads + head * kGroup) * kHeadDim;
  for (int at = threadIdx.x; at < kGroup * kHeadDim; at += blockDim.x) query[at / kHeadDim][at % kHeadDim] = queries[at];
  float largest = -INFINITY;
  float total = 0.0f;
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int own_length = reinterpret_cast<const int*>(p.index.position)[row] + 1;
  for (int run = 0; run < 2; ++run) {
    const int table = reinterpret_cast<const int*>(run == 0 ? p.index.prefix_table : p.index.own_table)[row];
    const int length = run == 0 ? reinterpret_cast<const int*>(p.index.prefix_length)[row] : own_length;
    for (int start = 0; start < length; start += kPage) {
      const long long base = page_offset(p.cache, table, start, head);
      const int filled = min(kPage, length - start);
      __syncthreads();
      for (int piece = threadIdx.x; piece < filled * kHeadDim / 8; piece += blockDim.x) {
        const int position = piece / (kHeadDim / 8);
        const int dim = (piece % (kHeadDim / 8)) * 8;
        const long long at = base + (long long)position * kHeadDim + dim;
        *reinterpret_cast<uint4*>(&key[position][dim]) = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.cache.keys) + at);
        *reinterpret_cast<uint4*>(&value[position][dim]) = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.cache.values) + at);
      }
      __syncthreads();
      float score[2] = {-INFINITY, -INFINITY};
#pragma unroll
      for (int side = 0; side < 2; ++side) {
        const int position = lane + side * 32;
        if (position >= filled) continue;
        float dot = 0.0f;
        for (int dim = 0; dim < kHeadDim; ++dim) dot += query[group][dim] * __bfloat162float(key[position][dim]);
        score[side] = dot * p.scale;
      }
      const float next = fmaxf(largest, warp_max(fmaxf(score[0], score[1])));
      const float decay = __expf(largest - next);
      const float first = __expf(score[0] - next);
      const float second = __expf(score[1] - next);
      total = total * decay + warp_sum(first + second);
      weight[group][lane] = first;
      weight[group][lane + 32] = second;
      __syncwarp();
#pragma unroll
      for (int dim = 0; dim < 4; ++dim) sum[dim] *= decay;
      for (int position = 0; position < filled; ++position) {
        const float share = weight[group][position];
#pragma unroll
        for (int dim = 0; dim < 4; ++dim) sum[dim] += share * __bfloat162float(value[position][lane * 4 + dim]);
      }
      largest = next;
    }
  }
  __nv_bfloat16* output = reinterpret_cast<__nv_bfloat16*>(p.output) + ((long long)row * kQueryHeads + head * kGroup + group) * kHeadDim + lane * 4;
#pragma unroll
  for (int dim = 0; dim < 4; ++dim) output[dim] = __float2bfloat16(sum[dim] / total);
}

// The MLP's gate: `silu(gate) * up` over a row's `[gate, up]` halves.
struct GateParams {
  unsigned long long input;
  unsigned long long output;
  int rows;
  int width;
};

extern "C" __global__ void codeclm_gate(GateParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (long long)p.rows * p.width) return;
  const float* input = reinterpret_cast<const float*>(p.input) + (index / p.width) * 2 * p.width;
  const float gate = input[index % p.width];
  reinterpret_cast<__nv_bfloat16*>(p.output)[index] = __float2bfloat16(gate / (1.0f + __expf(-gate)) * input[p.width + index % p.width]);
}
