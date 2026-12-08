// The parts of convolutions that are not matrix products.
#include "common.cuh"

// Depthwise ConvTranspose1d(kernel 3, stride 2, padding 1, output_padding 1): doubles the rate.
// Weight `[C, 1, 3]` in fp16, bias fp32. Writes the halo rows as zeros.
struct DepthwiseUpsampleParams {
  View input;
  View output;
  int output_half;
  unsigned long long weight;
  unsigned long long bias;
};

extern "C" __global__ void depthwise_upsample(DepthwiseUpsampleParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const int channels = p.output.cols;
  const int padded = p.output.rows + 2 * p.output.halo;
  if (index >= (long long)p.output.batch * padded * channels) return;
  const int channel = index % channels;
  const int row = (index / channels) % padded - p.output.halo;
  const int item = index / channels / padded;
  float value = 0.0f;
  if (row >= 0 && row < p.output.rows) {
    const __half* weight = reinterpret_cast<const __half*>(p.weight) + channel * 3;
    value = reinterpret_cast<const float*>(p.bias)[channel];
    for (int tap = 0; tap < 3; ++tap) {
      const int shifted = row + 1 - tap;
      if (shifted < 0 || shifted % 2 != 0 || shifted / 2 >= p.input.rows) continue;
      value += __half2float(weight[tap]) * load_f32(p.input, item, shifted / 2, channel);
    }
  }
  store(p.output, p.output_half, item, row, channel, value);
}
