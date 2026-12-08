// Token-level layers: embeddings, layer norms, and the row operations around attention.
// `lengths` (int32 per item, or 0 for none) marks each item's real tokens; rows past it are
// padding, written as zeros so later convolutions and reductions see none of it.
#include "common.cuh"

// out[row] = table[token or row] (+ position[row] + offset): word embeddings, ALBERT's summed
// embeddings, or positional rows when `tokens` is 0. One thread per element, halo included.
struct EmbeddingParams {
  unsigned long long tokens;
  unsigned long long table;
  unsigned long long position;
  unsigned long long offset;
  View output;
  int output_half;
  unsigned long long lengths;
};

extern "C" __global__ void embedding(EmbeddingParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  const int padded = p.output.rows + 2 * p.output.halo;
  if (index >= (long long)p.output.batch * padded * p.output.cols) return;
  const int col = index % p.output.cols;
  const int row = (index / p.output.cols) % padded - p.output.halo;
  const int item = index / ((long long)p.output.cols * padded);
  float value = 0.0f;
  if (row >= 0 && row < length_of(p.lengths, item, p.output.rows)) {
    const int entry = p.tokens == 0 ? row : reinterpret_cast<const int*>(p.tokens)[item * p.output.rows + row];
    value = __half2float(reinterpret_cast<const __half*>(p.table)[(long long)entry * p.output.cols + col]);
    if (p.position != 0) value += __half2float(reinterpret_cast<const __half*>(p.position)[row * p.output.cols + col]);
    if (p.offset != 0) value += __half2float(reinterpret_cast<const __half*>(p.offset)[col]);
  }
  store(p.output, p.output_half, item, row, col, value);
}

// Layer norm over each row's columns, then either a learned affine (`gamma`, `beta`) or a style
// affine `(1 + g) x + b` from the item's row `[g | b]` in `style`, then the activation.
// One block per output row, halo rows included.
struct LayerNormParams {
  View input;
  View output;
  int output_half;
  unsigned long long gamma;
  unsigned long long beta;
  unsigned long long style;
  Activation activation;
  float eps;
  unsigned long long lengths;
};

extern "C" __global__ void layer_norm(LayerNormParams p) {
  const int row = (int)blockIdx.x - p.output.halo;
  const int item = blockIdx.y;
  const int cols = p.input.cols;
  if (row < 0 || row >= length_of(p.lengths, item, p.input.rows)) {
    for (int col = threadIdx.x; col < cols; col += blockDim.x) store(p.output, p.output_half, item, row, col, 0.0f);
    return;
  }
  float sum = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) sum += load_f32(p.input, item, row, col);
  const float mean = block_sum(sum) / (float)cols;
  float squares = 0.0f;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    const float centered = load_f32(p.input, item, row, col) - mean;
    squares += centered * centered;
  }
  const float scale = rsqrtf(block_sum(squares) / (float)cols + p.eps);
  const float* style = reinterpret_cast<const float*>(p.style) + (long long)item * 2 * cols;
  for (int col = threadIdx.x; col < cols; col += blockDim.x) {
    float value = (load_f32(p.input, item, row, col) - mean) * scale;
    value = p.style != 0 ? (1.0f + style[col]) * value + style[cols + col]
                         : value * reinterpret_cast<const float*>(p.gamma)[col] + reinterpret_cast<const float*>(p.beta)[col];
    store(p.output, p.output_half, item, row, col, activate(p.activation, col, value));
  }
}

// Mean over each item's real rows: `[B, T, C]` to `[B, 1, C]`. One thread per (item, column).
struct MeanRowsParams {
  View input;
  View output;
  int output_half;
  unsigned long long lengths;
};

extern "C" __global__ void mean_rows(MeanRowsParams p) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= p.input.batch * p.input.cols) return;
  const int col = index % p.input.cols;
  const int item = index / p.input.cols;
  const int length = length_of(p.lengths, item, p.input.rows);
  float sum = 0.0f;
  for (int row = 0; row < length; ++row) sum += load_f32(p.input, item, row, col);
  store(p.output, p.output_half, item, 0, col, sum / (float)length);
}

// x[b, t, column + c] += row[b, 0, c] over each item's real rows.
struct AddRowParams {
  View x;
  View row;
  int column;
  unsigned long long lengths;
};

extern "C" __global__ void add_row(AddRowParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (long long)p.x.batch * p.x.rows * p.row.cols) return;
  const int col = index % p.row.cols;
  const int row = (index / p.row.cols) % p.x.rows;
  const int item = index / ((long long)p.row.cols * p.x.rows);
  if (row >= length_of(p.lengths, item, p.x.rows)) return;
  const float value = load_f32(p.x, item, row, p.column + col) + load_f32(p.row, item, 0, col);
  store_f32(p.x, item, row, p.column + col, value);
}

// The sum of the sigmoids of each row: the duration of a token in frames.
struct SigmoidSumParams {
  View input;
  unsigned long long output;
};

extern "C" __global__ void sigmoid_sum(SigmoidSumParams p) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= p.input.batch * p.input.rows) return;
  const int row = index % p.input.rows;
  const int item = index / p.input.rows;
  float sum = 0.0f;
  for (int col = 0; col < p.input.cols; ++col) sum += 1.0f / (1.0f + expf(-load_f32(p.input, item, row, col)));
  reinterpret_cast<float*>(p.output)[index] = sum;
}
