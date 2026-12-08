// What the codec language model's kernels share: the shape of its heads and the paged pool
// its keys and values live in.
#pragma once

#include "mma.cuh"
#include <cuda_bf16.h>

constexpr int kHeadDim = 128;
constexpr int kQueryHeads = 32;
constexpr int kKeyHeads = 8;
constexpr int kGroup = kQueryHeads / kKeyHeads;
constexpr int kPage = 64;

// Per-row int32 arrays: the table and length of the prefix a row reads, its own table, its
// position in it, and the position its rotary embedding takes.
struct RowIndex {
  unsigned long long prefix_table;
  unsigned long long prefix_length;
  unsigned long long own_table;
  unsigned long long position;
  unsigned long long rotary;
  int rows;
};

// One layer's keys and values, bf16 `[pages, 8, 64, 128]`, and the int32 page tables,
// `table_pages` page numbers a table.
struct Cache {
  unsigned long long keys;
  unsigned long long values;
  unsigned long long tables;
  int table_pages;
};

__device__ __forceinline__ long long page_offset(const Cache& cache, int table, int position, int head) {
  const int page = reinterpret_cast<const int*>(cache.tables)[(long long)table * cache.table_pages + position / kPage];
  return (((long long)page * kKeyHeads + head) * kPage + position % kPage) * kHeadDim;
}
