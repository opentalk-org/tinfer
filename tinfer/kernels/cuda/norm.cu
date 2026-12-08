// Normalizations over fp32 activations, fused with their style affine and activation.
#include "common.cuh"

// Instance norm over time per (item, channel), then `(1 + gamma) * x + beta` with gamma and beta
// from the item's style row `[gamma | beta]`, then the activation. Long inputs (the generator's
// run at 21k rows over 128 channels) would leave a per-channel reduction a handful of blocks,
// so time is split into chunks of `chunk_rows`: `adain_stats` (or the epilogue of the
// convolution producing the input) writes each chunk's mean and squared deviations, and they
// are merged (Chan et al.) either by `adain`, which normalizes its own chunk, or by
// `adain_coefficients`, which leaves the per-channel affine to the next convolution's load.
struct AdaInStatsParams {
  View input;
  int input_half;
  unsigned long long partials;  // [B, chunks, 2, C]: chunk means, then squared deviations
  int chunks;
  int chunk_rows;
};

struct AdaInParams {
  View input;
  View output;
  int output_half;
  unsigned long long style;
  Activation activation;
  float eps;
  unsigned long long partials;
  int chunks;
  int chunk_rows;
};

struct AdaInCoefficientsParams {
  unsigned long long partials;
  int chunks;
  int chunk_rows;
  int rows;
  int channels;
  int batch;
  unsigned long long style;         // [B, style_stride]: this norm's gamma then beta first
  int style_stride;
  float eps;
  unsigned long long coefficients;  // [B, 2, C]: scale then shift
};

constexpr int kColumns = 32;
constexpr int kLanes = 8;

__device__ float lane_sum(float (*shared)[kColumns], float value) {
  shared[threadIdx.x / kColumns][threadIdx.x % kColumns] = value;
  __syncthreads();
  float total = 0.0f;
  for (int lane = 0; lane < kLanes; ++lane) total += shared[lane][threadIdx.x % kColumns];
  __syncthreads();
  return total;
}

__device__ __forceinline__ int chunk_start(int chunk, int rows, int chunk_rows) {
  return min(chunk * chunk_rows, rows);
}

// The mean and `rsqrt(variance + eps)` of one (item, channel) from its chunk partials.
__device__ float2 merge(const float* partials, int chunks, int chunk_rows, int rows, int channels, int channel, float eps) {
  float mean = 0.0f;
  for (int index = 0; index < chunks; ++index) {
    const float count = (float)(chunk_start(index + 1, rows, chunk_rows) - chunk_start(index, rows, chunk_rows));
    mean += partials[index * 2 * channels + channel] * count;
  }
  mean /= (float)rows;
  float deviation = 0.0f;
  for (int index = 0; index < chunks; ++index) {
    const float count = (float)(chunk_start(index + 1, rows, chunk_rows) - chunk_start(index, rows, chunk_rows));
    const float offset = partials[index * 2 * channels + channel] - mean;
    deviation += partials[index * 2 * channels + channels + channel] + count * offset * offset;
  }
  return make_float2(mean, rsqrtf(deviation / (float)rows + eps));
}

extern "C" __global__ void adain_stats(AdaInStatsParams p) {
  __shared__ float shared[kLanes][kColumns];
  const int channel = blockIdx.x * kColumns + threadIdx.x % kColumns;
  const int lane = threadIdx.x / kColumns;
  const int chunk = blockIdx.y;
  const int item = blockIdx.z;
  const int channels = p.input.cols;
  const bool active = channel < channels;
  const int first = chunk_start(chunk, p.input.rows, p.chunk_rows);
  const int last = chunk_start(chunk + 1, p.input.rows, p.chunk_rows);
  float sum = 0.0f;
  for (int row = first + lane; active && row < last; row += kLanes) sum += load(p.input, p.input_half, item, row, channel);
  const float mean = lane_sum(shared, sum) / (float)(last - first);
  float squares = 0.0f;
  for (int row = first + lane; active && row < last; row += kLanes) {
    const float centered = load(p.input, p.input_half, item, row, channel) - mean;
    squares += centered * centered;
  }
  const float deviation = lane_sum(shared, squares);
  if (!active || lane != 0) return;
  float* partials = reinterpret_cast<float*>(p.partials) + ((long long)item * p.chunks + chunk) * 2 * channels;
  partials[channel] = mean;
  partials[channels + channel] = deviation;
}

extern "C" __global__ void adain(AdaInParams p) {
  const int channel = blockIdx.x * kColumns + threadIdx.x % kColumns;
  const int lane = threadIdx.x / kColumns;
  const int chunk = blockIdx.y;
  const int item = blockIdx.z;
  const int channels = p.input.cols;
  const int rows = p.input.rows;
  if (channel >= channels) return;
  const float* partials = reinterpret_cast<const float*>(p.partials) + (long long)item * p.chunks * 2 * channels;
  const float2 merged = merge(partials, p.chunks, p.chunk_rows, rows, channels, channel, p.eps);
  const float mean = merged.x;
  const float scale = merged.y;
  const float* style = reinterpret_cast<const float*>(p.style) + (long long)item * 2 * channels;
  const float gamma = 1.0f + style[channel];
  const float beta = style[channels + channel];
  const int first = chunk == 0 ? -p.output.halo : chunk_start(chunk, rows, p.chunk_rows);
  const int last = chunk == p.chunks - 1 ? rows + p.output.halo : chunk_start(chunk + 1, rows, p.chunk_rows);
  for (int row = first + lane; row < last; row += kLanes) {
    float value = 0.0f;
    if (row >= 0 && row < rows) {
      value = activate(p.activation, channel, gamma * (load_f32(p.input, item, row, channel) - mean) * scale + beta);
    }
    store(p.output, p.output_half, item, row, channel, value);
  }
}

// One warp per (item, channel): lanes merge strided chunks, then combine across the warp.
extern "C" __global__ void adain_coefficients(AdaInCoefficientsParams p) {
  const int index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (index >= p.batch * p.channels) return;
  const int item = index / p.channels;
  const int channel = index % p.channels;
  const int channels = p.channels;
  const float* partials = reinterpret_cast<const float*>(p.partials) + (long long)item * p.chunks * 2 * channels;
  float sum = 0.0f;
  for (int chunk = lane; chunk < p.chunks; chunk += 32) {
    const float count = (float)(chunk_start(chunk + 1, p.rows, p.chunk_rows) - chunk_start(chunk, p.rows, p.chunk_rows));
    sum += partials[chunk * 2 * channels + channel] * count;
  }
  for (int offset = 16; offset > 0; offset /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, offset);
  const float mean = sum / (float)p.rows;
  float deviation = 0.0f;
  for (int chunk = lane; chunk < p.chunks; chunk += 32) {
    const float count = (float)(chunk_start(chunk + 1, p.rows, p.chunk_rows) - chunk_start(chunk, p.rows, p.chunk_rows));
    const float offset = partials[chunk * 2 * channels + channel] - mean;
    deviation += partials[chunk * 2 * channels + channels + channel] + count * offset * offset;
  }
  for (int offset = 16; offset > 0; offset /= 2) deviation += __shfl_xor_sync(0xffffffffu, deviation, offset);
  if (lane != 0) return;
  const float* style = reinterpret_cast<const float*>(p.style) + (long long)item * p.style_stride;
  const float scale = (1.0f + style[channel]) * rsqrtf(deviation / (float)p.rows + p.eps);
  float* coefficients = reinterpret_cast<float*>(p.coefficients) + (long long)item * 2 * channels;
  coefficients[channel] = scale;
  coefficients[channels + channel] = style[channels + channel] - scale * mean;
}
