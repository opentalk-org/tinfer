// StyleTTS2's signal path: the harmonic-plus-noise source, its STFT, and the output iSTFT.
#include "common.cuh"

constexpr float kTau = 6.283185307179586f;
constexpr int kHarmonics = 9;
constexpr int kFft = 20;
constexpr int kHop = 5;
constexpr int kBins = kFft / 2 + 1;

// Per (item, harmonic): the running phase of each F0 frame. Windows overlap, and each predicts
// its own F0 over the overlap, so the phase is handed over where the previous window's core ends:
// `start` is the phase before the core, which starts at window frame `cores[item][0]` (F0 row
// twice that), the window's first rows are worked back from it, and `next` is the phase after
// the core's `cores[item][1]` frames, wrapped to [0, 2π), the next window's start.
struct HarmonicPhasesParams {
  View f0;
  unsigned long long start;
  unsigned long long cores;
  unsigned long long phases;
  unsigned long long next;
};

extern "C" __global__ void harmonic_phases(HarmonicPhasesParams p) {
  const int item = blockIdx.x;
  const int harmonic = threadIdx.x;
  if (harmonic >= kHarmonics) return;
  const int frames = p.f0.rows;
  const int* core = reinterpret_cast<const int*>(p.cores) + item * 2;
  const int seam = 2 * core[0];
  const int last = 2 * (core[0] + core[1]) - 1;
  const float step = (float)(harmonic + 1) * (kTau / 24000.0f);
  float before_core = 0.0f;
  for (int frame = 0; frame < seam; ++frame) before_core += load_f32(p.f0, item, frame, 0) * step;
  float phase = reinterpret_cast<const float*>(p.start)[item * kHarmonics + harmonic] - before_core;
  float* phases = reinterpret_cast<float*>(p.phases) + (long long)item * frames * kHarmonics;
  for (int frame = 0; frame < frames; ++frame) {
    phase += load_f32(p.f0, item, frame, 0) * step;
    phases[frame * kHarmonics + harmonic] = phase;
    if (frame == last) {
      reinterpret_cast<float*>(p.next)[item * kHarmonics + harmonic] = phase - floorf(phase / kTau) * kTau;
    }
  }
}

// Shifts each item's pitch: its F0 curve times the item's factor, before the source and the
// decoder read it.
struct ScaleF0Params {
  View f0;
  unsigned long long factors;
};

extern "C" __global__ void scale_f0(ScaleF0Params p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (long long)p.f0.batch * p.f0.rows) return;
  const int item = index / p.f0.rows;
  const int row = index % p.f0.rows;
  store_f32(p.f0, item, row, 0, load_f32(p.f0, item, row, 0) * reinterpret_cast<const float*>(p.factors)[item]);
}

__device__ __forceinline__ unsigned int hash32(unsigned int value) {
  value ^= value >> 16;
  value *= 0x7feb352dU;
  value ^= value >> 15;
  value *= 0x846ca68bU;
  return value ^ (value >> 16);
}

// The seeded Gaussian noise of one (sample, harmonic); the seed counts from the window start.
__device__ __forceinline__ float normal(unsigned int seed) {
  const float first = (float)(hash32(seed) & 0xFFFFFF) / 16777216.0f + 1e-7f;
  const float second = (float)(hash32(seed * 2654435761U + 1U) & 0xFFFFFF) / 16777216.0f;
  return sqrtf(-2.0f * logf(first)) * cosf(kTau * second);
}

// Per sample: phases interpolated linearly from frames to samples (align_corners=False), sines
// where the nearest frame is voiced (F0 > 10), seeded noise, then Linear(9 -> 1) and tanh.
struct HarmonicSourceParams {
  View f0;
  unsigned long long phases;
  unsigned long long seeds;
  unsigned long long weight;
  unsigned long long bias;
  unsigned long long source;
  int samples;
};

extern "C" __global__ void harmonic_source(HarmonicSourceParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const int frames = p.f0.rows;
  if (index >= (long long)p.f0.batch * p.samples) return;
  const int sample = index % p.samples;
  const int item = index / p.samples;
  const float scale = (float)frames / (float)p.samples;
  const float position = fmaxf(((float)sample + 0.5f) * scale - 0.5f, 0.0f);
  const int low = (int)position;
  const int high = min(low + 1, frames - 1);
  const float fraction = position - (float)low;
  const int nearest = min((int)((float)sample * scale), frames - 1);
  const bool voiced = load_f32(p.f0, item, nearest, 0) > 10.0f;
  const float* phases = reinterpret_cast<const float*>(p.phases) + (long long)item * frames * kHarmonics;
  const unsigned long long seed = reinterpret_cast<const unsigned long long*>(p.seeds)[item] + (unsigned long long)sample * kHarmonics;
  const __half* weight = reinterpret_cast<const __half*>(p.weight);
  float merged = reinterpret_cast<const float*>(p.bias)[0];
  for (int harmonic = 0; harmonic < kHarmonics; ++harmonic) {
    const float phase = ((1.0f - fraction) * phases[low * kHarmonics + harmonic] + fraction * phases[high * kHarmonics + harmonic]) * 300.0f;
    const float noise = normal((unsigned int)(seed + harmonic));
    const float value = voiced ? sinf(phase) * 0.1f + noise * 0.003f : noise * (0.1f / 3.0f);
    merged += __half2float(weight[harmonic]) * value;
  }
  reinterpret_cast<float*>(p.source)[index] = tanhf(merged);
}

// STFT with n_fft 20, hop 5, the given window, and reflect padding of 10: per frame, the 11
// magnitudes then the 11 phases, written as an fp16 operand with a zero halo.
struct StftParams {
  unsigned long long source;
  unsigned long long window;
  View output;
  int samples;
};

extern "C" __global__ void stft20(StftParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const int padded = p.output.rows + 2 * p.output.halo;
  if (index >= (long long)p.output.batch * padded) return;
  const int frame = index % padded - p.output.halo;
  const int item = index / padded;
  if (frame < 0 || frame >= p.output.rows) {
    for (int column = 0; column < 2 * kBins; ++column) store_f16(p.output, item, frame, column, 0.0f);
    return;
  }
  const float* source = reinterpret_cast<const float*>(p.source) + (long long)item * p.samples;
  const float* window = reinterpret_cast<const float*>(p.window);
  float values[kFft];
  for (int tap = 0; tap < kFft; ++tap) {
    int position = frame * kHop + tap - kFft / 2;
    if (position < 0) position = -position;
    if (position >= p.samples) position = 2 * (p.samples - 1) - position;
    values[tap] = source[position] * window[tap];
  }
  for (int bin = 0; bin < kBins; ++bin) {
    float real = 0.0f;
    float imaginary = 0.0f;
    for (int tap = 0; tap < kFft; ++tap) {
      const float angle = kTau * (float)bin * (float)tap / (float)kFft;
      real += values[tap] * cosf(angle);
      imaginary -= values[tap] * sinf(angle);
    }
    // DC and Nyquist are real for a real signal: an exact zero, as torch.stft gives the model in
    // training, keeps their phase at 0 or +π instead of a rounding-noise sign of ±π.
    if (bin == 0 || bin == kBins - 1) imaginary = 0.0f;
    store_f16(p.output, item, frame, bin, sqrtf(real * real + imaginary * imaginary));
    store_f16(p.output, item, frame, kBins + bin, atan2f(imaginary, real));
  }
}

// The inverse: per frame, magnitudes exp(x[0:11]) and phases sin(x[11:22]), real inverse FFT,
// window, overlap-add with window-square normalization, centred (n_fft / 2 trimmed), and only
// `count` output samples kept from the first of the item's core, `cores[item][0]` frames of
// `frame_samples` in.
struct IstftParams {
  View spectrum;
  unsigned long long window;
  unsigned long long cores;
  unsigned long long audio;
  int frame_samples;
  int count;
};

extern "C" __global__ void istft20(IstftParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (long long)p.spectrum.batch * p.count) return;
  const int item = index / p.count;
  const int first = reinterpret_cast<const int*>(p.cores)[item * 2] * p.frame_samples;
  const int sample = first + index % p.count;
  // The centred inverse ends with the window: a core ending at the window's end reads no further.
  if (sample >= (p.spectrum.rows - 1) * kHop) {
    reinterpret_cast<float*>(p.audio)[index] = 0.0f;
    return;
  }
  const int position = sample + kFft / 2;
  const float* window = reinterpret_cast<const float*>(p.window);
  float sum = 0.0f;
  float envelope = 0.0f;
  for (int frame = max(0, (position - kFft + kHop) / kHop); frame <= position / kHop && frame < p.spectrum.rows; ++frame) {
    const int tap = position - frame * kHop;
    if (tap < 0 || tap >= kFft) continue;
    float value = 0.0f;
    for (int bin = 0; bin < kBins; ++bin) {
      const float magnitude = expf(load_f32(p.spectrum, item, frame, bin));
      const float phase = sinf(load_f32(p.spectrum, item, frame, kBins + bin));
      const float angle = kTau * (float)bin * (float)tap / (float)kFft;
      const float real = magnitude * cosf(phase) * cosf(angle) - magnitude * sinf(phase) * sinf(angle);
      value += (bin == 0 || bin == kBins - 1) ? magnitude * cosf(phase) * cosf(angle) : 2.0f * real;
    }
    sum += window[tap] * value / (float)kFft;
    envelope += window[tap] * window[tap];
  }
  reinterpret_cast<float*>(p.audio)[index] = sum / fmaxf(envelope, 1e-8f);
}
