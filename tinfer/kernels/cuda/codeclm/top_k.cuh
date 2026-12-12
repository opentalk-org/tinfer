// The sampler must draw noise by the original code, even when codes change order.
#pragma once

#include <cub/block/block_radix_sort.cuh>

template <int Threads, int Size, int Items>
__device__ __forceinline__ void rank_codes(const float (&values)[Size], int (&indices)[Items]) {
  using Sort = cub::BlockRadixSort<float, Threads, Items, int>;
  __shared__ typename Sort::TempStorage storage;
  float keys[Items];
  // A stable sort in code order gives the lower code precedence across the cutoff.
  // The two encodings of zero must compare equal, just as in a float comparison.
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    const int i = threadIdx.x * Items + j;
    const float value = i < Size ? values[i] : -INFINITY;
    // A NaN cannot outrank any code. Keep padding after every real code at the bottom.
    keys[j] = isnan(value) ? -INFINITY : value == 0.0f ? 0.0f : value;
    indices[j] = i;
  }
  Sort(storage).SortDescendingBlockedToStriped(keys, indices);
}
