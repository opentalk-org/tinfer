// Multi-head attention over an item's real tokens, on tensor cores in the flash-attention form.
// q, k and v are column ranges (`*_col`) of fp32 projections; the output is fp16
// `[B, T, heads * 64]` for the output projection, its rows past the item's length zero.
//
// A block of four warps takes 64 queries of one (item, head), each warp 16 of them. Key and
// value tiles of 64 rows go through shared memory as fp16; each warp computes its scores with
// fp32 accumulation, keeps a running softmax per query in registers, and multiplies the
// probabilities, which are already laid out as the next product's operand, into its output.
#include "mma.cuh"

struct AttentionParams {
  View q;
  View k;
  View v;
  int q_col;
  int k_col;
  int v_col;
  View output;
  int heads;
  float scale;
  unsigned long long lengths;
};

constexpr int kHeadDim = 64;
constexpr int kTile = 64;
constexpr int kPad = kHeadDim + 8;

// Rows [first, first + 64) of one head's columns as fp16, scaled; rows past `length` are zero.
__device__ __forceinline__ void stage(const View& view, int item, int first, int length, int column, float scale, __half (*tile)[kPad]) {
  for (int piece = threadIdx.x; piece < kTile * kHeadDim / 8; piece += blockDim.x) {
    const int row = piece / (kHeadDim / 8);
    const int dim = (piece % (kHeadDim / 8)) * 8;
    const int source = first + row;
    float4 low = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 high = low;
    if (source < length) {
      const float4* values = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(view.ptr) + offset(view, item, source, column + dim));
      low = values[0];
      high = values[1];
    }
    uint4 packed;
    packed.x = pack_half2(low.x * scale, low.y * scale);
    packed.y = pack_half2(low.z * scale, low.w * scale);
    packed.z = pack_half2(high.x * scale, high.y * scale);
    packed.w = pack_half2(high.z * scale, high.w * scale);
    *reinterpret_cast<uint4*>(&tile[row][dim]) = packed;
  }
}

extern "C" __global__ void __launch_bounds__(128) attention(AttentionParams p) {
  __shared__ __align__(16) __half query[kTile][kPad];
  __shared__ __align__(16) __half key[kTile][kPad];
  __shared__ __align__(16) __half value[kTile][kPad];
  const int first = blockIdx.x * kTile;
  const int head = blockIdx.y;
  const int item = blockIdx.z;
  const int length = length_of(p.lengths, item, p.q.rows);
  const int base = head * kHeadDim;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int group = lane / 4;
  const int pair = (lane % 4) * 2;

  float out[8][4];
#pragma unroll
  for (int ni = 0; ni < 8; ++ni) out[ni][0] = out[ni][1] = out[ni][2] = out[ni][3] = 0.0f;
  float largest[2] = {-INFINITY, -INFINITY};
  float total[2] = {0.0f, 0.0f};
  if (first < length) {
    stage(p.q, item, first, length, p.q_col + base, p.scale, query);
    __syncthreads();
    unsigned queries[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) load_matrices(queries[ks], &query[warp * 16 + lane % 16][ks * 16 + (lane / 16) * 8]);
    for (int tile = 0; tile < length; tile += kTile) {
      __syncthreads();
      stage(p.k, item, tile, length, p.k_col + base, 1.0f, key);
      stage(p.v, item, tile, length, p.v_col + base, 1.0f, value);
      __syncthreads();
      float scores[8][4];
#pragma unroll
      for (int ni = 0; ni < 8; ++ni) scores[ni][0] = scores[ni][1] = scores[ni][2] = scores[ni][3] = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          unsigned keys[4];
          load_matrices(keys, &key[nj * 16 + lane % 8 + (lane / 16) * 8][ks * 16 + ((lane / 8) % 2) * 8]);
          multiply_f32(scores[nj * 2], queries[ks], keys[0], keys[1]);
          multiply_f32(scores[nj * 2 + 1], queries[ks], keys[2], keys[3]);
        }
      }
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float tile_largest = -INFINITY;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            if (tile + ni * 8 + pair + j >= length) scores[ni][half * 2 + j] = -INFINITY;
            tile_largest = fmaxf(tile_largest, scores[ni][half * 2 + j]);
          }
        }
        tile_largest = fmaxf(tile_largest, __shfl_xor_sync(0xffffffffu, tile_largest, 1));
        tile_largest = fmaxf(tile_largest, __shfl_xor_sync(0xffffffffu, tile_largest, 2));
        const float next = fmaxf(largest[half], tile_largest);
        const float factor = __expf(largest[half] - next);
        float sum = 0.0f;
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const float weight = __expf(scores[ni][half * 2 + j] - next);
            scores[ni][half * 2 + j] = weight;
            sum += weight;
          }
          out[ni][half * 2] *= factor;
          out[ni][half * 2 + 1] *= factor;
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        total[half] = total[half] * factor + sum;
        largest[half] = next;
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        const unsigned weights[4] = {
            pack_half2(scores[2 * kk][0], scores[2 * kk][1]),
            pack_half2(scores[2 * kk][2], scores[2 * kk][3]),
            pack_half2(scores[2 * kk + 1][0], scores[2 * kk + 1][1]),
            pack_half2(scores[2 * kk + 1][2], scores[2 * kk + 1][3]),
        };
#pragma unroll
        for (int dj = 0; dj < 4; ++dj) {
          unsigned values[4];
          load_matrices_transposed(values, &value[kk * 16 + lane % 16][dj * 16 + (lane / 16) * 8]);
          multiply_f32(out[dj * 2], weights, values[0], values[1]);
          multiply_f32(out[dj * 2 + 1], weights, values[2], values[3]);
        }
      }
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int row = first + warp * 16 + group + half * 8;
    if (row >= p.output.rows) continue;
    const bool real = row < length;
#pragma unroll
    for (int ni = 0; ni < 8; ++ni) {
      const float low = real ? out[ni][half * 2] / total[half] : 0.0f;
      const float high = real ? out[ni][half * 2 + 1] / total[half] : 0.0f;
      *reinterpret_cast<unsigned*>(reinterpret_cast<__half*>(p.output.ptr) + offset(p.output, item, row, base + ni * 8 + pair)) = pack_half2(low, high);
    }
  }
}
