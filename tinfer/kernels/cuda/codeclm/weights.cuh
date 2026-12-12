// The language model and its adapters both multiply signed bytes as exact fp16 values.
#pragma once

#include "mma.cuh"

// A warp with eight output columns needs just two 8x8 fragments.
__device__ __forceinline__ void load_weight_pair(unsigned (&b)[2], const void* shared) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
               : "=r"(b[0]), "=r"(b[1])
               : "r"(shared_address(shared)));
}

__device__ __forceinline__ uint4 expand_weights(unsigned lo, unsigned hi) {
  // Flipping the sign bit adds 128 to a signed byte. A half with high byte 0x64
  // represents 1024 + its low byte, with unit spacing throughout this range.
  // Subtracting both offsets recovers each integer exactly, including -128 and 0.
  const unsigned words[2] = {lo ^ 0x80808080u, hi ^ 0x80808080u};
  const __half2 bias = __float2half2_rn(1152.f);
  __align__(16) __half2 values[4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const unsigned first = __byte_perm(words[i], 0x64646464u, 0x4140);
    const unsigned last = __byte_perm(words[i], 0x64646464u, 0x4342);
    values[2 * i] = __hsub2(*reinterpret_cast<const __half2*>(&first), bias);
    values[2 * i + 1] = __hsub2(*reinterpret_cast<const __half2*>(&last), bias);
  }
  return *reinterpret_cast<const uint4*>(values);
}
