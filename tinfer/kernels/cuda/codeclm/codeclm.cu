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
// A block reads the whole hidden row in aligned groups of four, so the
// reduction needs no inter-block synchronization or global scratch space.
constexpr int kNormThreads = 640;
constexpr int kNormShares = 8;

struct NormParams {
  unsigned long long input;
  unsigned long long scale;
  unsigned long long output;
  unsigned long long parts;  // f32 [kNormShares, rows, width] or 0
  Added added;
  int rows;
  int width;
  int output_f16;
};

__device__ __forceinline__ void add_values(float4& a, float4 b) {
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
}

extern "C" __global__ void __launch_bounds__(kNormThreads) codeclm_norm(NormParams p) {
  constexpr int width = 4 * kNormThreads;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int at = row * kNormThreads + tid;
  auto* input = reinterpret_cast<float4*>(p.input);
  const auto* parts = reinterpret_cast<const float4*>(p.parts);
  const auto* scale = reinterpret_cast<const float4*>(p.scale);
  float4 value = input[at];
  if (parts) {
    const auto* delta = reinterpret_cast<const float4*>(added_to(p.added, row, width));
    float4 owed[kNormShares];
#pragma unroll
    for (int j = 0; j < kNormShares; ++j) owed[j] = parts[j * p.rows * kNormThreads + at];
    if (delta) add_values(owed[0], delta[tid]);
#pragma unroll
    for (int j = 0; j < kNormShares; ++j) add_values(value, owed[j]);
    input[at] = value;
  }
  if (!p.output) return;
  const float4 scales = scale[tid];
  // The RMS sum's rounding depends on the column sequence for each of the
  // 256 lanes, the warp tree, and the order of the eight warp sums.
  __shared__ __align__(16) float staged[width];
  __shared__ float squares[8];
  reinterpret_cast<float4*>(staged)[tid] = value;
  __syncthreads();
  if (tid < 256) {
    float sum = 0;
#pragma unroll
    for (int col = tid; col < width; col += 256) sum += staged[col] * staged[col];
    for (int shift = 16; shift > 0; shift /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, shift);
    if (tid % 32 == 0) squares[tid / 32] = sum;
  }
  __syncthreads();
  // Broadcast the eight sums instead of synchronizing the block again.
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) sum += squares[i];
  const float factor = rsqrtf(sum / p.width + 1e-6f);
  value.x *= factor;
  value.y *= factor;
  value.z *= factor;
  value.w *= factor;
  const float4 out = make_float4(value.x * scales.x, value.y * scales.y, value.z * scales.z, value.w * scales.w);
  if (p.output_f16) {
    auto* pairs = reinterpret_cast<__half2*>(p.output) + at * 2;
    pairs[0] = __halves2half2(product_input(out.x), product_input(out.y));
    pairs[1] = __halves2half2(product_input(out.z), product_input(out.w));
  } else {
    reinterpret_cast<float4*>(p.output)[at] = out;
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
  reinterpret_cast<__half*>(p.output)[index] = product_input(gate / (1.0f + __expf(-gate)) * up);
}
