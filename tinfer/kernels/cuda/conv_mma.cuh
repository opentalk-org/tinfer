// Parameters, tiling and the staging steps of `conv_mma.cu`.
#pragma once

#include "mma.cuh"

struct ConvParams {
  View input;
  int input_half;
  unsigned long long coefficients;  // f32 [B, 2, Cin]: scale then shift; 0 for none
  Activation activation;
  unsigned long long weight;        // f16 [K, Cout, Cin]
  unsigned long long bias;          // f32 [Cout] or 0
  View output;
  int output_half;
  View addend;                      // added to the result; ptr 0 for none
  int addend_half;
  int accumulate;                   // add the output's previous value too
  float scale;                      // applied to the sum, after statistics are taken of it
  unsigned long long partials;      // f32 [B, row tiles, 2, Cout] mean and M2; 0 for none
  int taps;
  int dilation;
  int padding;
  // Positions the convolution runs over: the output rows, or for a transposed convolution
  // the input-rate positions of each of its `phases` (its stride) output phases.
  int positions;
  int phases;
  int output_padding;               // a transposed convolution's padding
  int reflect_left;                 // output row 0 repeats time 1 and the rest shift by one
};

constexpr int kTileM = 128;
constexpr int kTileK = 32;
constexpr int kReach = 64;
constexpr int kStride = kTileK + 8;
constexpr int kThreads = 128;
constexpr int kStages = 3;

// The block's time rows `kTileN` with the rows its taps reach, and the 8-channel pieces of one
// staged chunk each thread carries.
template <int kTileN>
struct Tile {
  static constexpr int rows = kTileN + kReach;
  static constexpr int pieces = rows * kTileK / 8 / kThreads;
};

// fp16 accumulation: twice the fp32 rate on consumer GPUs, within the reference tolerance.
__device__ __forceinline__ void multiply(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Issues the loads of this thread's share of the input chunk starting at channel `column`,
// rows [first, first + needed), as raw bits (fp16 inputs fill the first half of each pair), so
// they are in flight while the tensor cores work; returns which pieces are real rows (the rest
// are the convolution's zero padding).
template <int kPieces>
__device__ __forceinline__ unsigned load_input(const ConvParams& p, int item, int first, int needed, int column,
                                               uint4 (&raw)[kPieces][2]) {
  const int channel = column + (threadIdx.x % 4) * 8;
  unsigned real = 0;
#pragma unroll
  for (int index = 0; index < kPieces; ++index) {
    const int row = (threadIdx.x + index * kThreads) / 4;
    const int source = first + row;
    if (row >= needed || source < 0 || source >= p.input.rows) continue;
    real |= 1u << index;
    const long long at = offset(p.input, item, source, channel);
    if (p.input_half) {
      raw[index][0] = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(p.input.ptr) + at);
    } else {
      const uint4* values = reinterpret_cast<const uint4*>(reinterpret_cast<const float*>(p.input.ptr) + at);
      raw[index][0] = values[0];
      raw[index][1] = values[1];
    }
  }
  return real;
}

// Maps the loaded pieces by the norm's coefficients and the activation and packs them as fp16.
// A thread's channels are the same 8 for every piece it reads, so their coefficients are read
// once.
template <int kPieces>
__device__ __forceinline__ void transform_input(const ConvParams& p, int item, int column, const uint4 (&raw)[kPieces][2],
                                                unsigned real, uint4 (&packed)[kPieces]) {
  const int channels = p.input.cols;
  const int channel = column + (threadIdx.x % 4) * 8;
  float scale[8];
  float shift[8];
  float alpha[8];
  const float* coefficients = reinterpret_cast<const float*>(p.coefficients) + (long long)item * 2 * channels;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    scale[j] = p.coefficients != 0 ? coefficients[channel + j] : 1.0f;
    shift[j] = p.coefficients != 0 ? coefficients[channels + channel + j] : 0.0f;
    alpha[j] = p.activation.kind == 2 ? reinterpret_cast<const float*>(p.activation.alpha)[channel + j] : 1.0f;
  }
#pragma unroll
  for (int index = 0; index < kPieces; ++index) {
    const bool is_real = real >> index & 1u;
    float values[8];
    if (p.input_half) {
      const __half* halves = reinterpret_cast<const __half*>(&raw[index][0]);
#pragma unroll
      for (int j = 0; j < 8; ++j) values[j] = __half2float(halves[j]);
    } else {
      const float* floats = reinterpret_cast<const float*>(&raw[index][0]);
#pragma unroll
      for (int j = 0; j < 8; ++j) values[j] = floats[j];
    }
    __align__(16) __half result[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float value = scale[j] * values[j] + shift[j];
      if (p.activation.kind == 2) {
        const float wave = __sinf(alpha[j] * value);
        value += wave * wave / alpha[j];
      } else {
        value = activate(p.activation, channel + j, value);
      }
      result[j] = __float2half(is_real ? value : 0.0f);
    }
    packed[index] = *reinterpret_cast<const uint4*>(result);
  }
}

template <int kPieces>
__device__ __forceinline__ void store_input(const uint4 (&packed)[kPieces], __half (*staged)[kStride]) {
#pragma unroll
  for (int index = 0; index < kPieces; ++index) {
    const int piece = threadIdx.x + index * kThreads;
    *reinterpret_cast<uint4*>(&staged[piece / 4][(piece % 4) * 8]) = packed[index];
  }
}

// The weight tap a convolution tap reads: a transposed convolution's phase `phase` at tap `tap`
// is weight tap `phase + phases * (taps - 1 - tap)`, as tap `tap` reads input row
// `position - (taps - 1) + tap`.
template <bool kTransposed>
__device__ __forceinline__ int weight_tap(const ConvParams& p, int phase, int tap) {
  return kTransposed ? phase + p.phases * (p.taps - 1 - tap) : tap;
}

__device__ __forceinline__ void load_weights(const ConvParams& p, int tap, int m0, int column, __half (*staged)[kStride]) {
  const int outputs = p.output.cols;
  const int inputs = p.input.cols;
#pragma unroll
  for (int index = 0; index < kTileM * kTileK / 8 / kThreads; ++index) {
    const int piece = threadIdx.x + index * kThreads;
    const int row = piece / 4;
    const __half* source = reinterpret_cast<const __half*>(p.weight) + ((long long)(tap * outputs + m0 + row) * inputs + column + (piece % 4) * 8);
    copy_async(&staged[row][(piece % 4) * 8], source);
  }
  asm volatile("cp.async.commit_group;\n" ::);
}
