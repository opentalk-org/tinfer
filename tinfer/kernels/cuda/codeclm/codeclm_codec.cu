#include "mma.cuh"

// The activation kind is constant so the decoder only compiles the Snake path.
constexpr int kSnake = 2;

struct CodecOperand {
  unsigned long long input;
  unsigned long long output;
  unsigned long long alpha;
  unsigned width;
  unsigned elements;
  unsigned halo;
};

// Each block stays in one codec window. Its rows are contiguous, so only
// the Snake coefficient needs a column number. The halo is zero on both sides.
extern "C" __global__ void codeclm_operand(CodecOperand p) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned stride = p.elements + 2 * p.halo;
  if (index >= stride) return;
  const unsigned at = index - p.halo;
  float value = 0.0f;
  if (at < p.elements) {
    value = reinterpret_cast<const float*>(p.input)[blockIdx.y * p.elements + at];
    if (p.alpha) value = activate({kSnake, 0.0f, p.alpha}, at % p.width, value);
  }
  reinterpret_cast<__half*>(p.output)[blockIdx.y * stride + index] = __float2half(value);
}

struct Filter {
  unsigned long long input;
  unsigned long long weights;
  unsigned long long bias;
  unsigned long long alpha;
  unsigned long long output;
  int rows;
  int dilation;
};

// Preserve the separate convolutions' rounding. Each tap starts from zero
// and is added to the bias in order. Keeping these sums in registers saves
// six round trips through the full output window.
template <int Channels, int taps>
__device__ __forceinline__ void filter(Filter p) {
  constexpr int rows = 64;
  constexpr int columns = 32;
  static_assert(taps == 1 || taps == 7);
  constexpr int reach = (taps - 1) * 9;  // Largest dilation in the decoder.
  constexpr int width = Channels < 64 ? Channels : 64;
  constexpr int per_warp = 16;
  constexpr int pieces = width / 8;
  __shared__ __align__(16) __half input[rows + reach][width + 8];
  __shared__ __align__(16) __half weights[taps][columns][width];
  const int start = blockIdx.x * rows;
  const int first = blockIdx.z * columns;
  const int extra = (taps - 1) * p.dilation;
  const auto* padded = reinterpret_cast<const __half*>(p.input) + (blockIdx.y * (p.rows + extra) + start) * Channels;
  const auto* w = reinterpret_cast<const __half*>(p.weights) + first * Channels;
  // Two warps cover each 16-row stripe. The complete 7-tap panel fits in
  // shared memory for up to 64 input channels at a time.
  const int stripe = threadIdx.x / 64 * 16;
  const int side = threadIdx.x / 32 % 2 * per_warp;
  const int lane = threadIdx.x % 32;
  const float* bias = reinterpret_cast<const float*>(p.bias) + first + side + (lane % 4) * 2;
  float sums[per_warp / 8][4];
#pragma unroll
  for (int i = 0; i < per_warp / 8; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) sums[i][j] = bias[i * 8 + j % 2];
  const int end = min(rows, p.rows - start);
  float partial[taps][per_warp / 8][4] = {};
#pragma unroll 2
  for (int chunk = 0; chunk < Channels; chunk += width) {
    for (int i = threadIdx.x; i < (end + extra) * pieces; i += blockDim.x) {
      const int row = i / pieces;
      const int col = i % pieces * 8;
      copy_async(&input[row][col], padded + row * Channels + chunk + col);
    }
    asm volatile("cp.async.commit_group;");
    // Rotate rows by 16-byte segments to keep fragment loads in different banks.
#pragma unroll
    for (int i = threadIdx.x; i < taps * columns * pieces; i += 256) {
      const int tap = i / (columns * pieces);
      const int row = i / pieces % columns;
      const int col = i % pieces;
      copy_async(&weights[tap][row][(col ^ (row % pieces)) * 8], w + (tap * Channels + row) * Channels + chunk + col * 8);
    }
    asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
#pragma unroll
    for (int tap = 0; tap < taps; ++tap) {
      if (stripe < end) {
#pragma unroll
        for (int k = 0; k < width; k += 16) {
          unsigned a[4];
          load_matrices(a, &input[stripe + tap * p.dilation + lane % 16][k + lane / 16 * 8]);
          unsigned b[4];
          const int col = (k / 8 + lane / 16) ^ (lane % pieces);
          load_matrices(b, &weights[tap][side + lane % 16][col * 8]);
          multiply_f32(partial[tap][0], a, b[0], b[2]);
          multiply_f32(partial[tap][1], a, b[1], b[3]);
        }
      }
    }
    if constexpr (Channels > width) __syncthreads();
  }
  if (stripe >= end) return;
  const int column = first + side + (lane % 4) * 2;
  const int at = (blockIdx.y * p.rows + start + stripe + lane / 4) * Channels + column;
  if constexpr (taps == 1) {
    auto* out = reinterpret_cast<float*>(p.output) + at;
#pragma unroll
    for (int i = 0; i < per_warp / 8; ++i) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        auto* pair = reinterpret_cast<float2*>(out + i * 8 + j * 8 * Channels);
        const float x = pair->x + partial[0][i][j * 2] + sums[i][j * 2];
        const float y = pair->y + partial[0][i][j * 2 + 1] + sums[i][j * 2 + 1];
        *pair = make_float2(x, y);
      }
    }
    return;
  }
#pragma unroll
  for (int tap = 0; tap < taps; ++tap)
#pragma unroll
    for (int i = 0; i < per_warp / 8; ++i)
#pragma unroll
      for (int j = 0; j < 4; ++j) sums[i][j] += partial[tap][i][j];
  // The next pointwise convolution needs only the rounded Snake outputs.
  const Activation snake{kSnake, 0.0f, p.alpha};
  auto* output = reinterpret_cast<__half*>(p.output) + at;
#pragma unroll
  for (int i = 0; i < per_warp / 8; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float x = activate(snake, column + i * 8, sums[i][j * 2]);
      const float y = activate(snake, column + i * 8 + 1, sums[i][j * 2 + 1]);
      *reinterpret_cast<__half2*>(output + i * 8 + j * 8 * Channels) = __floats2half2_rn(x, y);
    }
  }
}

extern "C" __global__ void codeclm_filter_32(Filter p) { filter<32, 7>(p); }
extern "C" __global__ void codeclm_filter_64(Filter p) { filter<64, 7>(p); }
extern "C" __global__ void codeclm_filter_128(Filter p) { filter<128, 7>(p); }
extern "C" __global__ void codeclm_filter_256(Filter p) { filter<256, 7>(p); }
extern "C" __global__ void codeclm_filter_512(Filter p) { filter<512, 7>(p); }

extern "C" __global__ void codeclm_pointwise_32(Filter p) { filter<32, 1>(p); }
extern "C" __global__ void codeclm_pointwise_64(Filter p) { filter<64, 1>(p); }
extern "C" __global__ void codeclm_pointwise_128(Filter p) { filter<128, 1>(p); }
extern "C" __global__ void codeclm_pointwise_256(Filter p) { filter<256, 1>(p); }
extern "C" __global__ void codeclm_pointwise_512(Filter p) { filter<512, 1>(p); }

struct Raise {
  unsigned long long input;
  unsigned long long weights;
  unsigned long long bias;
  unsigned long long output;
  int rows;
  int channels;
  int stride;
  int padding;
};

// A phase of the upsampler draws from two consecutive input rows. The
// lower-numbered tap takes the later row and includes the bias.
struct Panel {
  __half input[33][72];
  __half weights[2][32][64];
};

__device__ __forceinline__ void stage_panel(Panel& panel, const Raise& p, int chunk) {
  const int width = 2 * p.channels;
  if (chunk < width) {
    const int first = blockIdx.z / p.stride * 32;
    const int phase = blockIdx.z % p.stride + p.padding;
    const int start = blockIdx.x * 32;
    const int end = min(32, p.rows - start);
    const int row = blockIdx.y * (p.rows + 2) + start + phase / p.stride;
    const auto* x = reinterpret_cast<const __half*>(p.input) + row * width + chunk;
    const auto* w = reinterpret_cast<const __half*>(p.weights) + first * width + chunk;
#pragma unroll
    for (int i = threadIdx.x; i < 33 * 8; i += 128) {
      const auto* src = x + (i / 8) * width + (i % 8) * 8;
      const auto dst = shared_address(&panel.input[i / 8][i % 8 * 8]);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                   :: "r"(dst), "l"(src), "r"(i / 8 <= end ? 16 : 0) : "memory");
    }
#pragma unroll
    for (int i = threadIdx.x; i < 2 * 32 * 8; i += 128) {
      const int tap = phase % p.stride + i / 256 * p.stride;
      const int channel = i / 8 % 32;
      const int col = i % 8;
      copy_async(&panel.weights[i / 256][channel][(col ^ (channel % 8)) * 8], w + (tap * p.channels + channel) * width + col * 8);
    }
  }
  asm volatile("cp.async.commit_group;");
}

extern "C" __global__ void __launch_bounds__(128) codeclm_raise(Raise p) {
  // A third panel lets copies start after the barrier and run alongside
  // both products, without overwriting a panel another warp still reads.
  __shared__ __align__(16) Panel panel[3];
  const int lane = threadIdx.x % 32;
  const int stripe = threadIdx.x / 64 * 16;
  const int side = threadIdx.x / 32 % 2 * 16;
  float partial[2][2][4] = {};
  stage_panel(panel[0], p, 0);
  stage_panel(panel[1], p, 64);
  for (int i = 0; i * 64 < 2 * p.channels; ++i) {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();
    stage_panel(panel[(i + 2) % 3], p, (i + 2) * 64);
    const Panel& current = panel[i % 3];
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
#pragma unroll
      for (int k = 0; k < 64; k += 16) {
        unsigned a[4], b[4];
        load_matrices(a, &current.input[stripe + 1 - tap + lane % 16][k + lane / 16 * 8]);
        const int col = (k / 8 + lane / 16) ^ (lane % 8);
        load_matrices(b, &current.weights[tap][side + lane % 16][col * 8]);
        multiply_f32(partial[tap][0], a, b[0], b[2]);
        multiply_f32(partial[tap][1], a, b[1], b[3]);
      }
    }
  }
  const int phase = blockIdx.z % p.stride;
  const int column = blockIdx.z / p.stride * 32 + side + (lane % 4) * 2;
  const auto* bias = reinterpret_cast<const float*>(p.bias) + column;
  auto* output = reinterpret_cast<float*>(p.output) + column;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = blockIdx.x * 32 + stripe + lane / 4 + 8 * i;
    if (row >= p.rows) continue;
    const int at = ((blockIdx.y * p.rows + row) * p.stride + phase) * p.channels;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float x = bias[j * 8] + partial[0][j][i * 2] + partial[1][j][i * 2];
      const float y = bias[j * 8 + 1] + partial[0][j][i * 2 + 1] + partial[1][j][i * 2 + 1];
      *reinterpret_cast<float2*>(output + at + j * 8) = make_float2(x, y);
    }
  }
}
