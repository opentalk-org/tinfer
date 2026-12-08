// The style diffusion's per-item vector steps: time conditioning, guided denoising, and the
// blend of the sampled style with the reference.
#include "common.cuh"

// GELU(Linear([t, sin(2π t w), cos(2π t w)])): the learned Fourier time embedding with its
// projection, the same for every item. One thread per (item, output feature).
struct TimeMappingParams {
  float time;
  unsigned long long frequencies;
  unsigned long long weight;
  unsigned long long bias;
  View output;
};

extern "C" __global__ void time_mapping(TimeMappingParams p) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= p.output.batch * p.output.cols) return;
  const int feature = index % p.output.cols;
  const int item = index / p.output.cols;
  const int half = 128;
  const float* frequencies = reinterpret_cast<const float*>(p.frequencies);
  const __half* weight = reinterpret_cast<const __half*>(p.weight) + (long long)feature * (2 * half + 1);
  float value = reinterpret_cast<const float*>(p.bias)[feature] + __half2float(weight[0]) * p.time;
  for (int k = 0; k < half; ++k) {
    const float angle = p.time * frequencies[k] * 2.0f * 3.14159265358979323846f;
    value += __half2float(weight[1 + k]) * sinf(angle) + __half2float(weight[1 + half + k]) * cosf(angle);
  }
  const Activation gelu = {3, 0.0f, 0};
  store_f32(p.output, item, 0, feature, activate(gelu, feature, value));
}

// skip * x + out * (u + (c - u) * scale[item]): classifier-free guidance, then the denoiser's
// skip connection, over `[B, width]` vectors.
struct DenoiseParams {
  unsigned long long conditional;
  unsigned long long unconditional;
  unsigned long long value;
  unsigned long long scale;
  float skip;
  float out;
  unsigned long long output;
  int batch;
  int width;
};

extern "C" __global__ void denoise(DenoiseParams p) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= p.batch * p.width) return;
  const float conditional = reinterpret_cast<const float*>(p.conditional)[index];
  const float unconditional = reinterpret_cast<const float*>(p.unconditional)[index];
  const float guided = unconditional + (conditional - unconditional) * reinterpret_cast<const float*>(p.scale)[index / p.width];
  reinterpret_cast<float*>(p.output)[index] = p.skip * reinterpret_cast<const float*>(p.value)[index] + p.out * guided;
}

// Per item: the sampled 256-vector, unless diffusion is off or the sample is not finite or has
// norm over 10, in which case the reference; mixed with the previous sentence's when there is
// one; then blended with the reference into the acoustic half (`alpha`) and the prosodic half
// (`beta`). One block of 256 threads per item.
struct StyleBlendParams {
  unsigned long long candidate;
  unsigned long long reference;
  unsigned long long previous;
  unsigned long long use_diffusion;
  unsigned long long has_previous;
  unsigned long long interpolation;
  unsigned long long alpha;
  unsigned long long beta;
  unsigned long long acoustic;
  unsigned long long prosodic;
};

extern "C" __global__ void style_blend(StyleBlendParams p) {
  const int item = blockIdx.x;
  const int index = item * 256 + threadIdx.x;
  const float* floats[] = {reinterpret_cast<const float*>(p.candidate), reinterpret_cast<const float*>(p.reference),
                           reinterpret_cast<const float*>(p.previous)};
  const float sample = floats[0][index];
  const float reference = floats[1][index];
  const float invalid = block_sum(isfinite(sample) ? 0.0f : 1.0f);
  const float norm = sqrtf(block_sum(sample * sample));
  const bool use = reinterpret_cast<const int*>(p.use_diffusion)[item] != 0;
  float value = use && invalid == 0.0f && norm <= 10.0f ? sample : reference;
  if (use && reinterpret_cast<const int*>(p.has_previous)[item] != 0) {
    const float weight = reinterpret_cast<const float*>(p.interpolation)[item];
    value = weight * floats[2][index] + (1.0f - weight) * value;
  }
  if (threadIdx.x < 128) {
    const float alpha = reinterpret_cast<const float*>(p.alpha)[item];
    reinterpret_cast<float*>(p.acoustic)[item * 128 + threadIdx.x] = alpha * value + (1.0f - alpha) * reference;
  } else {
    const float beta = reinterpret_cast<const float*>(p.beta)[item];
    reinterpret_cast<float*>(p.prosodic)[item * 128 + threadIdx.x - 128] = beta * value + (1.0f - beta) * reference;
  }
}
