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

// A 16-byte copy per lane brings a page straight to shared memory. Keep the
// prefix in L1 when several queries read it. Unfilled positions must be zero
// even in the value product, where multiplying an old NaN by zero could leak it.
constexpr int kPitch = kHeadDim + 8;

__device__ __forceinline__ void stage_page(__nv_bfloat16 (*page)[kPitch], unsigned long long data, long long base, int filled) {
  constexpr int pieces = kHeadDim / 8;
  const int column = threadIdx.x % pieces * 8;
  const auto* source = reinterpret_cast<const __nv_bfloat16*>(data) + base;
#pragma unroll
  for (int i = 0; i < kPage * pieces / 128; ++i) {
    const int row = threadIdx.x / pieces + i * (128 / pieces);
    const auto* at = source + row * kHeadDim + column;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;"
                 :: "r"(shared_address(&page[row][column])), "l"(at), "r"(row < filled ? 16 : 0) : "memory");
  }
  asm volatile("cp.async.commit_group;");
}

extern "C" __global__ void __launch_bounds__(128) codeclm_attend(AttendParams p) {
  // Padding keeps the tensor-core fragments in different banks.
  __shared__ __align__(16) __nv_bfloat16 key[kPage][kPitch];
  __shared__ __align__(16) __nv_bfloat16 value[kPage][kPitch];
  __shared__ __align__(16) __nv_bfloat16 share[kGroup][kPage + 8];
  __shared__ float score[kGroup][kPage + 8];
  __shared__ float decays[kGroup];
  __shared__ float totals[kGroup];
  const int head = blockIdx.x;
  const int row = blockIdx.y;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int prefix_table = reinterpret_cast<const int*>(p.index.prefix_table)[row];
  const int prefix_length = reinterpret_cast<const int*>(p.index.prefix_length)[row];
  const int own_table = reinterpret_cast<const int*>(p.index.own_table)[row];
  const int own_length = reinterpret_cast<const int*>(p.index.position)[row] + 1;
  const int prefix_pages = (prefix_length + kPage - 1) / kPage;
  const int pages = prefix_pages + (own_length + kPage - 1) / kPage;
  // Alternate groups of keys and values. The score product waits for the
  // current keys while values arrive. The value product overlaps the next keys.
  int filled = min(kPage, prefix_pages ? prefix_length : own_length);
  long long base = page_offset(p.cache, prefix_pages ? prefix_table : own_table, 0, head);
  stage_page(key, p.cache.keys, base, filled);
  const float* queries = reinterpret_cast<const float*>(p.queries) + ((long long)row * kQueryHeads + head * kGroup) * kHeadDim;
  // Place the four heads on the shorter, 8-column side of both m16n8 products.
  // K × Q^T and V^T × shares^T keep the reduction order and halve the number
  // of fragments. The repeated heads in columns 4–7 have no outputs.
  const int group = lane / 4 % kGroup;
  unsigned query[kHeadDim / 16][2];
#pragma unroll
  for (int i = 0; i < kHeadDim / 16; ++i) {
    const float* q = queries + group * kHeadDim + 16 * i + (lane % 4) * 2;
    const auto first = __floats2bfloat162_rn(q[0], q[1]);
    const auto last = __floats2bfloat162_rn(q[8], q[9]);
    query[i][0] = *reinterpret_cast<const unsigned*>(&first);
    query[i][1] = *reinterpret_cast<const unsigned*>(&last);
  }
  // Warp w keeps the softmax of head w. In the products it handles a quarter
  // of the positions or dimensions for all heads, two heads per lane.
  float largest = -INFINITY;
  float total = 0.0f;
  float sums[2][4] = {};
  for (int page = 0; page < pages; ++page) {
    const bool prefix = page + 1 < prefix_pages;
    const int start = (prefix ? page + 1 : page + 1 - prefix_pages) * kPage;
    const long long next_base = page + 1 < pages ? page_offset(p.cache, prefix ? prefix_table : own_table, start, head) : 0;
    stage_page(value, p.cache.values, base, filled);
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    float dots[4] = {};
#pragma unroll
    for (int k = 0; k < kHeadDim; k += 16) {
      unsigned a[4];
      load_matrices(a, &key[warp * 16 + lane % 16][k + (lane / 16) * 8]);
      multiply_wide(dots, a, query[k / 16][0], query[k / 16][1]);
    }
    if (lane % 4 < 2) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int position = warp * 16 + lane / 4 + j / 2 * 8;
        score[lane % 4 * 2 + j % 2][position] = position < filled ? dots[j] * p.scale : -INFINITY;
      }
    }
    __syncthreads();
    if (page + 1 < pages) {
      filled = min(kPage, (prefix ? prefix_length : own_length) - start);
      base = next_base;
      stage_page(key, p.cache.keys, base, filled);
    } else {
      // The final empty group makes the same wait cover the last values.
      asm volatile("cp.async.commit_group;");
    }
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
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int ni = 0; ni < 2; ++ni)
#pragma unroll
      for (int j = 0; j < 4; ++j) sums[ni][j] *= decays[lane % 2 * 2 + j % 2];
#pragma unroll
    for (int k = 0; k < kPage; k += 16) {
      const auto* row_share = &share[group][k + (lane % 4) * 2];
      const unsigned b0 = *reinterpret_cast<const unsigned*>(row_share);
      const unsigned b1 = *reinterpret_cast<const unsigned*>(row_share + 8);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        unsigned a[4];
        load_matrices_transposed(a, &value[k + lane % 8 + (lane / 16) * 8][warp * 32 + ni * 16 + ((lane / 8) % 2) * 8]);
        multiply_wide(sums[ni], a, b0, b1);
      }
    }
    __syncthreads();
  }
  if (lane == 0) totals[warp] = total;
  __syncthreads();
  if (lane % 4 >= 2) return;
  auto* output = reinterpret_cast<__half*>(p.output) + ((long long)row * kQueryHeads + head * kGroup) * kHeadDim;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int g = lane % 4 * 2 + j % 2;
      output[g * kHeadDim + warp * 32 + ni * 16 + lane / 4 + j / 2 * 8] = product_input(sums[ni][j] / totals[g]);
    }
  }
}
