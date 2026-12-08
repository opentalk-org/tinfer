// Elementwise kernels over fp32 activations; one thread per output element.
#include "common.cuh"

__device__ __forceinline__ bool element(long long index, const View& view, int& item, int& row, int& col) {
  const long long padded = view.rows + 2 * view.halo;
  if (index >= view.batch * padded * view.cols) return false;
  col = index % view.cols;
  const long long position = index / view.cols;
  row = position % padded - view.halo;
  item = position / padded;
  return true;
}

// Activation then conversion, typically to an fp16 matrix-product operand with a zero halo.
struct CastParams {
  View input;
  int input_half;
  View output;
  int output_half;
  Activation activation;
};

extern "C" __global__ void cast(CastParams p) {
  int item, row, col;
  if (!element((long long)blockIdx.x * blockDim.x + threadIdx.x, p.output, item, row, col)) return;
  float value = 0.0f;
  if (row >= 0 && row < p.output.rows) value = activate(p.activation, col, load(p.input, p.input_half, item, row, col));
  store(p.output, p.output_half, item, row, col, value);
}

// `(residual + shortcut) * scale`; a shortcut at half the rate is repeated, as nearest upsampling.
struct ResidualParams {
  View residual;
  View shortcut;
  View output;
  int upsample;
  float scale;
};

extern "C" __global__ void residual(ResidualParams p) {
  int item, row, col;
  if (!element((long long)blockIdx.x * blockDim.x + threadIdx.x, p.output, item, row, col)) return;
  const float shortcut = load_f32(p.shortcut, item, p.upsample ? row / 2 : row, col);
  store_f32(p.output, item, row, col, (load_f32(p.residual, item, row, col) + shortcut) * p.scale);
}

// Copies `input` into the columns of `output` starting at `column`: channel concatenation.
struct CopyColumnsParams {
  View input;
  View output;
  int column;
};

extern "C" __global__ void copy_columns(CopyColumnsParams p) {
  int item, row, col;
  if (!element((long long)blockIdx.x * blockDim.x + threadIdx.x, p.input, item, row, col)) return;
  if (row < 0 || row >= p.input.rows) return;
  store_f32(p.output, item, row, p.column + col, load_f32(p.input, item, row, col));
}

// `a * x + b * y` over equally shaped fp32 tensors; `output` may alias either input.
struct AxpbyParams {
  View x;
  View y;
  View output;
  float a;
  float b;
};

extern "C" __global__ void axpby(AxpbyParams p) {
  int item, row, col;
  if (!element((long long)blockIdx.x * blockDim.x + threadIdx.x, p.output, item, row, col)) return;
  if (row < 0 || row >= p.output.rows) return;
  const float y = p.b == 0.0f ? 0.0f : load_f32(p.y, item, row, col);
  store_f32(p.output, item, row, col, p.a * load_f32(p.x, item, row, col) + p.b * y);
}
