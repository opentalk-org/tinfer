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

// RMS norm of fp32 rows with a scale per column; one block per row. With `parts`, the
// parts of a product that the rows are owed are added to them first, in order, and the rows
// are written back; without `output`, that is all.
//
// A thread reads everything it adds before it stores anything: a step of a few rows runs
// this 75 times, and with a load waiting for the store before it, each took as long as a
// small product.
constexpr int kNormShares = 8;
// Columns a thread takes at most: rows of up to 4096 values.
constexpr int kNormColumns = 16;

struct NormParams {
  unsigned long long input;
  unsigned long long scale;
  unsigned long long output;
  unsigned long long parts;  // f32 [kNormShares, rows, width] or 0
  int rows;
  int width;
  int output_bf16;
};

extern "C" __global__ void codeclm_norm(NormParams p) {
  float* input = reinterpret_cast<float*>(p.input) + (long long)blockIdx.x * p.width;
  const float* parts = reinterpret_cast<const float*>(p.parts);
  float values[kNormColumns];
#pragma unroll
  for (int index = 0; index < kNormColumns; ++index) {
    const int col = threadIdx.x + index * blockDim.x;
    values[index] = col < p.width ? input[col] : 0.0f;
  }
  if (parts != nullptr) {
#pragma unroll
    for (int index = 0; index < kNormColumns; ++index) {
      const int col = threadIdx.x + index * blockDim.x;
      if (col >= p.width) continue;
      float owed[kNormShares];
#pragma unroll
      for (int share = 0; share < kNormShares; ++share) owed[share] = parts[((long long)share * p.rows + blockIdx.x) * p.width + col];
#pragma unroll
      for (int share = 0; share < kNormShares; ++share) values[index] += owed[share];
    }
#pragma unroll
    for (int index = 0; index < kNormColumns; ++index) {
      const int col = threadIdx.x + index * blockDim.x;
      if (col < p.width) input[col] = values[index];
    }
  }
  if (p.output == 0) return;
  float squares = 0.0f;
#pragma unroll
  for (int index = 0; index < kNormColumns; ++index) squares += values[index] * values[index];
  const float factor = rsqrtf(block_sum(squares) / p.width + 1e-6f);
  const float* scale = reinterpret_cast<const float*>(p.scale);
#pragma unroll
  for (int index = 0; index < kNormColumns; ++index) {
    const int col = threadIdx.x + index * blockDim.x;
    if (col >= p.width) continue;
    const float value = values[index] * factor * scale[col];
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
