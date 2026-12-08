// Rows of a pool in `gpu/rows.rs`, reached through its page table: a model writes rows by index
// and reads them back by index, without the data crossing the host.
#include "common.cuh"

struct RowTable {
  unsigned long long table;
  unsigned int page_rows;
  unsigned int width;
};

__device__ __forceinline__ float* pool_row(const RowTable& pool, long long row) {
  const unsigned long long* pages = reinterpret_cast<const unsigned long long*>(pool.table);
  return reinterpret_cast<float*>(pages[row / pool.page_rows]) + (row % pool.page_rows) * pool.width;
}

// One block per (row, item): row `row` of item `item`, while below its length, goes to pool row
// `targets[item] + row`, from column `column` on.
struct ScatterRowsParams {
  View source;
  unsigned long long lengths;
  unsigned long long targets;
  RowTable pool;
  int column;
};

extern "C" __global__ void scatter_rows(ScatterRowsParams p) {
  const int row = blockIdx.x;
  const int item = blockIdx.y;
  if (row >= reinterpret_cast<const int*>(p.lengths)[item]) return;
  const float* from = reinterpret_cast<const float*>(p.source.ptr) + offset(p.source, item, row, 0);
  float* to = pool_row(p.pool, reinterpret_cast<const int*>(p.targets)[item] + row) + p.column;
  for (int col = threadIdx.x; col < p.source.cols; col += blockDim.x) to[col] = from[col];
}

// One block per output row: columns `column..column + cols` of pool row `rows[index]`, or zeros
// where the index is negative.
struct GatherRowsParams {
  unsigned long long rows;
  RowTable pool;
  int column;
  int cols;
  unsigned long long output;
};

extern "C" __global__ void gather_rows(GatherRowsParams p) {
  const long long index = blockIdx.x;
  const int row = reinterpret_cast<const int*>(p.rows)[index];
  float* to = reinterpret_cast<float*>(p.output) + index * p.cols;
  if (row < 0) {
    for (int col = threadIdx.x; col < p.cols; col += blockDim.x) to[col] = 0.0f;
    return;
  }
  const float* from = pool_row(p.pool, row) + p.column;
  for (int col = threadIdx.x; col < p.cols; col += blockDim.x) to[col] = from[col];
}
