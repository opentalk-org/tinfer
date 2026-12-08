// The recurrent half of a bidirectional LSTM; the input projection is a matrix product before it.
#include "mma.cuh"

// `gates` holds the input projection plus `bias_ih` for both directions, `[B, T, 2 * 4H]`, in
// PyTorch's gate order i, f, g, o; `weight_hh` is exported transposed, `[H, 4H]`. Rows past an
// item's length are zero, as packed sequences leave them.
//
// A step is a small matrix product, gate rows × items over the hidden state, too little work
// for one block to hide its weight reads behind, and its steps are serial. So each direction is
// split over `kSlices` blocks of `kUnits` hidden units: a block's gate rows times every item's
// hidden state (fp16 in shared memory) run on tensor cores, each warp taking two of the
// sixteen 16-wide slices of the hidden dimension with its weight fragments held in registers.
// After each step the blocks exchange the new hidden state through global memory (`exchange`,
// double buffered by step parity) and wait on a per-direction counter. All `2 * kSlices`
// blocks must be resident together, which the launch checks.
struct LstmParams {
  View gates;
  View output;
  unsigned long long weight_hh[2];
  unsigned long long bias_hh[2];
  unsigned long long lengths;
  unsigned long long exchange;  // f32 [2 parities, 2 directions, B, H]
  unsigned long long counters;  // u32 [2 directions], zero at launch
};

constexpr int kHidden = 256;
constexpr int kMaxItems = 16;
constexpr int kThreads = 256;

__device__ __forceinline__ float sigmoid(float value) {
  return 1.0f / (1.0f + __expf(-value));
}

__device__ __forceinline__ int item_length(const LstmParams& p, int item) {
  return p.lengths == 0 ? p.gates.rows : reinterpret_cast<const int*>(p.lengths)[item];
}

// Waits until every one of the `slices` blocks of `direction` has published step `step`.
__device__ __forceinline__ void barrier(const LstmParams& p, int direction, int step, int slices) {
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned* counter = reinterpret_cast<unsigned*>(p.counters) + direction;
    __threadfence();
    atomicAdd(counter, 1u);
    const unsigned target = (unsigned)(step + 1) * slices;
    while (*reinterpret_cast<volatile unsigned*>(counter) < target) {
    }
    __threadfence();
  }
  __syncthreads();
}

// More slices make each block's product smaller, for many items; fewer keep the barrier cheap.
template <int kSlices>
__device__ __forceinline__ void recurrence(const LstmParams& p) {
  constexpr int kUnits = kHidden / kSlices;
  constexpr int kSliceRows = 4 * kUnits;
  constexpr int kRowTiles = kSliceRows / 16;
  constexpr int kWarps = kThreads / 32;
  constexpr int kStepsPerWarp = kHidden / 16 / kWarps;
  constexpr int kPad = kHidden + 8;
  __shared__ __align__(16) __half hidden[kMaxItems][kPad];
  __shared__ float partial[kWarps][kSliceRows][kMaxItems];
  const int slice = blockIdx.x;
  const int direction = blockIdx.y;
  const int items = p.gates.batch;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int group = lane / 4;
  const int pair = (lane % 4) * 2;
  const int gate_stride = 4 * kHidden;
  // Slice row `r` is gate `r / kUnits` of unit `r % kUnits`. A fragments of this warp's slices
  // of the hidden dimension, rows `16 * tile + group (+ 8)`, columns `k + pair (+ 1) (+ 8)`.
  const __half* weight_hh = reinterpret_cast<const __half*>(p.weight_hh[direction]);
  const auto weight_at = [&](int row, int k) {
    return weight_hh[k * gate_stride + (row / kUnits) * kHidden + slice * kUnits + row % kUnits];
  };
  const auto pack = [&](int row, int k) {
    const __half2 pair_value = __halves2half2(weight_at(row, k), weight_at(row, k + 1));
    return *reinterpret_cast<const unsigned*>(&pair_value);
  };
  unsigned weight[kRowTiles][kStepsPerWarp][4];
#pragma unroll
  for (int tile = 0; tile < kRowTiles; ++tile) {
#pragma unroll
    for (int s = 0; s < kStepsPerWarp; ++s) {
      const int k = (warp * kStepsPerWarp + s) * 16 + pair;
      const int row = tile * 16 + group;
      weight[tile][s][0] = pack(row, k);
      weight[tile][s][1] = pack(row + 8, k);
      weight[tile][s][2] = pack(row, k + 8);
      weight[tile][s][3] = pack(row + 8, k + 8);
    }
  }
  for (int index = threadIdx.x; index < kMaxItems * kHidden; index += blockDim.x) hidden[index / kHidden][index % kHidden] = __float2half(0.0f);
  int longest = 0;
  for (int item = 0; item < items; ++item) longest = max(longest, item_length(p, item));
  // Thread `t < items * kUnits` keeps the cell of item `t / kUnits`, unit `t % kUnits`.
  const int own_item = threadIdx.x / kUnits;
  const int own_unit = threadIdx.x % kUnits;
  const int unit = slice * kUnits + own_unit;
  const bool owner = threadIdx.x < items * kUnits;
  const int own_length = owner ? item_length(p, own_item) : 0;
  const float* bias = reinterpret_cast<const float*>(p.bias_hh[direction]);
  float cell = 0.0f;
  float* exchange = reinterpret_cast<float*>(p.exchange);
  // An owner's input gates (projection and both biases) for a step, read a step ahead: they do
  // not depend on the recurrence, so their latency stays off its critical path.
  float inputs[4];
  const auto read_inputs = [&](int step) {
    if (!owner || step >= own_length) return;
    const int time = direction == 0 ? step : own_length - 1 - step;
#pragma unroll
    for (int gate = 0; gate < 4; ++gate) {
      const int column = gate * kHidden + unit;
      inputs[gate] = load_f32(p.gates, own_item, time, direction * gate_stride + column) + bias[column];
    }
  };
  read_inputs(0);
  __syncthreads();
  for (int step = 0; step < longest; ++step) {
    float sums[kRowTiles][2][4];
#pragma unroll
    for (int tile = 0; tile < kRowTiles; ++tile)
#pragma unroll
      for (int n = 0; n < 2; ++n) sums[tile][n][0] = sums[tile][n][1] = sums[tile][n][2] = sums[tile][n][3] = 0.0f;
#pragma unroll
    for (int s = 0; s < kStepsPerWarp; ++s) {
      unsigned states[4];
      load_matrices(states, &hidden[lane % 8 + (lane / 16) * 8][(warp * kStepsPerWarp + s) * 16 + ((lane / 8) % 2) * 8]);
#pragma unroll
      for (int tile = 0; tile < kRowTiles; ++tile) {
        multiply_f32(sums[tile][0], weight[tile][s], states[0], states[1]);
        multiply_f32(sums[tile][1], weight[tile][s], states[2], states[3]);
      }
    }
#pragma unroll
    for (int tile = 0; tile < kRowTiles; ++tile)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) partial[warp][tile * 16 + group + (j / 2) * 8][n * 8 + pair + j % 2] = sums[tile][n][j];
    __syncthreads();
    const int parity = step % 2;
    if (owner && step < own_length) {
      const int time = direction == 0 ? step : own_length - 1 - step;
      float values[4];
#pragma unroll
      for (int gate = 0; gate < 4; ++gate) {
        float value = inputs[gate];
#pragma unroll
        for (int w = 0; w < kWarps; ++w) value += partial[w][gate * kUnits + own_unit][own_item];
        values[gate] = value;
      }
      cell = sigmoid(values[1]) * cell + sigmoid(values[0]) * tanhf(values[2]);
      const float state = sigmoid(values[3]) * tanhf(cell);
      exchange[((parity * 2 + direction) * items + own_item) * kHidden + unit] = state;
      store_f32(p.output, own_item, time, direction * kHidden + unit, state);
    }
    read_inputs(step + 1);
    barrier(p, direction, step, kSlices);
    for (int index = threadIdx.x; index < items * kHidden; index += blockDim.x) {
      hidden[index / kHidden][index % kHidden] = __float2half(__ldcg(&exchange[(parity * 2 + direction) * items * kHidden + index]));
    }
    __syncthreads();
  }
  if (!owner) return;
  for (int time = own_length; time < p.output.rows; ++time) store_f32(p.output, own_item, time, direction * kHidden + unit, 0.0f);
}

extern "C" __global__ void __launch_bounds__(kThreads) lstm_recurrent_32(LstmParams p) { recurrence<32>(p); }

extern "C" __global__ void __launch_bounds__(kThreads) lstm_recurrent_64(LstmParams p) { recurrence<64>(p); }
