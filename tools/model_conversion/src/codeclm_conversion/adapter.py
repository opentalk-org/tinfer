"""Exports a trained low-rank adapter of the codec language model for the native tinfer runtime.

The adapter is a PyTorch file that maps `"{layer}.{matrix}"` to a pair `(A, B)` for each layer and
each of the matrices `qkv`, `o`, `gu` and `down` as the export stacks them, with `A` `[rank, in]`
and `B` `[out, rank]`, and `"scale"` to the factor of `B @ A` the adapter adds to the matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from codeclm_conversion.export import quantize
from codeclm_conversion.layout import LAYERS

MATRICES = ("qkv", "o", "gu", "down")
RANK_STEP = 16


def adapter_tensors(state: dict) -> dict[str, torch.Tensor]:
    """Every matrix's two factors in the format of the model's own weights: `a` 8-bit
    `[in, rank]` and `b` 8-bit `[rank, out]`, each with one fp32 scale per output. The
    adapter's factor goes into `b`. The rank is padded with zeros to a multiple of 16, which
    the runtime reads its weights in."""
    tensors = {}
    for layer in range(LAYERS):
        for matrix in MATRICES:
            down, up = state[f"{layer}.{matrix}"]
            pad = -down.shape[0] % RANK_STEP
            down, up = torch.nn.functional.pad(down.float(), (0, 0, 0, pad)), torch.nn.functional.pad(up.float(), (0, pad))
            name = f"layers.{layer}.{matrix}"
            tensors[f"{name}.a"], tensors[f"{name}.a.scale"] = quantize(down)
            tensors[f"{name}.b"], tensors[f"{name}.b.scale"] = quantize(up.float() * float(state["scale"]))
    return tensors


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a codec language model adapter for the native tinfer runtime")
    parser.add_argument("adapter", type=Path, help="the trained adapter (.pt)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="the adapter's file, adapter.safetensors in its folder")
    arguments = parser.parse_args()
    tensors = adapter_tensors(torch.load(str(arguments.adapter), map_location="cpu"))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: value.contiguous() for name, value in tensors.items()}, str(arguments.output))


if __name__ == "__main__":
    main()
