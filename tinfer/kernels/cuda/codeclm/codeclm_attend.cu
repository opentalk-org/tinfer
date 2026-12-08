#include "codeclm.cuh"

// Attention of one row's four query heads of a key head over its prefix and then its own
// positions, a page at a time with a running softmax, on tensor cores: the scores are the
// heads' queries times the page's keys, the output their shares times its values.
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

// Reads this thread's pieces of page `page` of a row's positions, the prefix's pages first
// and then its own, and returns how many positions the page holds. Positions past the last
// are zeros: whatever the page holds there must not meet the tensor cores, even at a share
// of zero.
__device__ __forceinline__ int attend_load(const AttendParams& p, int head, int prefix_table, int prefix_length, int own_table,
                                           int own_length, int prefix_pages, int page, uint4* keys, uint4* values) {
  const bool prefix = page < prefix_pages;
  const int start = (prefix ? page : page - prefix_pages) * kPage;
  const int filled = min(kPage, (prefix ? prefix_length : own_length) - start);
  const long long base = page_offset(p.cache, prefix ? prefix_table : own_table, start, head);
#pragma unroll
  for (int index = 0; index < kPage * kHeadDim / 8 / 128; ++index) {
    const int piece = threadIdx.x + index * 128;
    const int position = piece / (kHeadDim / 8);
    const long long at = base + (long long)position * kHeadDim + (piece % (kHeadDim / 8)) * 8;
    const bool real = position < filled;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    keys[index] = real ? *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.cache.keys) + at) : zero;
    values[index] = real ? *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.cache.values) + at) : zero;
  }
  return filled;
}

extern "C" __global__ void __launch_bounds__(128) codeclm_attend(AttendParams p) {
  // Staged rows are a little longer than their values, so fragment loads do not collide on
  // banks. The tensor cores take 16 rows at a time: the group's 4 heads and 12 of zeros.
  constexpr int kWide = kHeadDim + 8;
  __shared__ __align__(16) __nv_bfloat16 query[16][kWide];
  __shared__ __align__(16) __nv_bfloat16 key[kPage][kWide];
  __shared__ __align__(16) __nv_bfloat16 value[kPage][kWide];
  __shared__ __align__(16) __nv_bfloat16 share[16][kPage + 8];
  __shared__ float score[kGroup][kPage];
  __shared__ float decays[kGroup];
  __shared__ float totals[kGroup];
  const int head = blockIdx.x;
  const int row = blockIdx.y;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const float* queries = reinterpret_cast<const float*>(p.queries) + ((long long)row * kQueryHeads + head * kGroup) * kHeadDim;
  for (int at = threadIdx.x; at < 16 * kHeadDim; at += blockDim.x) {
    query[at / kHeadDim][at % kHeadDim] = __float2bfloat16(at < kGroup * kHeadDim ? queries[at] : 0.0f);
  }
  for (int at = threadIdx.x; at < 16 * kPage; at += blockDim.x) share[at / kPage][at % kPage] = __float2bfloat16(0.0f);
  // Warp `w` keeps the softmax of head `w`; in the products it holds a quarter of the
  // positions or dimensions of all four heads, in its first 16 lanes.
  float largest = -INFINITY;
  float total = 0.0f;
  float sums[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni)
#pragma unroll
    for (int j = 0; j < 4; ++j) sums[ni][j] = 0.0f;
  const int prefix_table = reinterpret_cast<const int*>(p.index.prefix_table)[row];
  const int prefix_length = reinterpret_cast<const int*>(p.index.prefix_length)[row];
  const int own_table = reinterpret_cast<const int*>(p.index.own_table)[row];
  const int own_length = reinterpret_cast<const int*>(p.index.position)[row] + 1;
  const int prefix_pages = (prefix_length + kPage - 1) / kPage;
  const int pages = prefix_pages + (own_length + kPage - 1) / kPage;
  // A page is read into registers while the one before it is multiplied, all of a thread's
  // pieces at once: read one by one behind the stores to shared memory, each would wait for
  // the one before.
  constexpr int kPieces = kPage * kHeadDim / 8 / 128;
  uint4 next_keys[kPieces];
  uint4 next_values[kPieces];
  int filled = 0;
  int next_filled = attend_load(p, head, prefix_table, prefix_length, own_table, own_length, prefix_pages, 0, next_keys, next_values);
  for (int page = 0; page < pages; ++page) {
    filled = next_filled;
    __syncthreads();
#pragma unroll
    for (int index = 0; index < kPieces; ++index) {
      const int piece = threadIdx.x + index * 128;
      *reinterpret_cast<uint4*>(&key[piece / (kHeadDim / 8)][(piece % (kHeadDim / 8)) * 8]) = next_keys[index];
      *reinterpret_cast<uint4*>(&value[piece / (kHeadDim / 8)][(piece % (kHeadDim / 8)) * 8]) = next_values[index];
    }
    if (page + 1 < pages) {
      next_filled = attend_load(p, head, prefix_table, prefix_length, own_table, own_length, prefix_pages, page + 1, next_keys, next_values);
    }
    __syncthreads();
    float dots[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
    for (int k = 0; k < kHeadDim; k += 16) {
      unsigned a[4];
      unsigned b[4];
      load_matrices(a, &query[lane % 16][k + (lane / 16) * 8]);
      load_matrices(b, &key[warp * 16 + lane % 8 + (lane / 16) * 8][k + ((lane / 8) % 2) * 8]);
      multiply_wide(dots[0], a, b[0], b[1]);
      multiply_wide(dots[1], a, b[2], b[3]);
    }
    if (lane < 16) {
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int position = warp * 16 + ni * 8 + (lane % 4) * 2 + j;
          score[lane / 4][position] = position < filled ? dots[ni][j] * p.scale : -INFINITY;
        }
      }
    }
    __syncthreads();
    const float first_score = score[warp][lane];
    const float second_score = score[warp][lane + 32];
    const float next = fmaxf(largest, warp_max(fmaxf(first_score, second_score)));
    const float decay = __expf(largest - next);
    const float first = __expf(first_score - next);
    const float second = __expf(second_score - next);
    total = total * decay + warp_sum(first + second);
    share[warp][lane] = __float2bfloat16(first);
    share[warp][lane + 32] = __float2bfloat16(second);
    if (lane == 0) decays[warp] = decay;
    largest = next;
    __syncthreads();
    const float fade = decays[(lane / 4) % kGroup];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int j = 0; j < 4; ++j) sums[ni][j] *= fade;
#pragma unroll
    for (int k = 0; k < kPage; k += 16) {
      unsigned a[4];
      load_matrices(a, &share[lane % 16][k + (lane / 16) * 8]);
#pragma unroll
      for (int nj = 0; nj < 2; ++nj) {
        unsigned b[4];
        load_matrices_transposed(b, &value[k + lane % 8 + ((lane / 8) % 2) * 8][warp * 32 + nj * 16 + (lane / 16) * 8]);
        multiply_wide(sums[nj * 2], a, b[0], b[1]);
        multiply_wide(sums[nj * 2 + 1], a, b[2], b[3]);
      }
    }
  }
  if (lane == 0) totals[warp] = total;
  __syncthreads();
  if (lane >= 16) return;
  const int group = lane / 4;
  __nv_bfloat16* output = reinterpret_cast<__nv_bfloat16*>(p.output) + ((long long)row * kQueryHeads + head * kGroup + group) * kHeadDim;
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
    for (int j = 0; j < 2; ++j) output[warp * 32 + ni * 8 + (lane % 4) * 2 + j] = __float2bfloat16(sums[ni][j] / totals[group]);
  }
}
