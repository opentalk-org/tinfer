"""Optimistic CodeCLM arithmetic and memory limits for one GeForce RTX 5090."""

import json
import struct
import sys
import tomllib
from dataclasses import dataclass
from math import prod
from pathlib import Path

# NVIDIA RTX Blackwell architecture whitepaper, Appendix A, Table 3.
BANDWIDTH = 1_792e9
DENSE_FP16_FP32 = 209.5e12
STRIDES = (8, 5, 4, 2, 3)
HOP = prod(STRIDES)
FIRST_FRAMES = 4
HOLD_FRAMES = 4
KV_PAGE = 64
QUERY_GROUP = 4


@dataclass(frozen=True)
class Tensor:
    shape: list[int]
    data_offsets: list[int]
    dtype: str

    @property
    def size(self) -> int:
        return self.data_offsets[1] - self.data_offsets[0]


def tensors(path: Path) -> dict[str, Tensor]:
    with path.open("rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
    return {name: Tensor(**value) for name, value in header.items() if name != "__metadata__"}


def codec_flops(header: dict[str, Tensor]) -> int:
    """Each transposed tap runs at the input rate and each residual unit at the raised rate."""
    macs = prod(header["codec.conv1.weight"].shape)
    rate = 1
    for index, stride in enumerate(STRIDES):
        prefix = f"codec.block.{index}"
        macs += rate * prod(header[f"{prefix}.conv_t1.weight"].shape)
        rate *= stride
        for unit in range(1, 4):
            for conv in (1, 2):
                tap = header[f"{prefix}.res_unit{unit}.conv{conv}.weight"]
                macs += rate * prod(tap.shape)
    return 2 * (macs + rate * prod(header["codec.conv2.weight"].shape))


def report(model: Path) -> None:
    header = tensors(model / "native/weights.safetensors")
    with (model / "model.toml").open("rb") as file:
        hz = tomllib.load(file)["sample_rate"] / HOP
    matrices = {key: value for key, value in header.items() if key.startswith("layers.") and value.dtype == "I8"}
    layers = len({key.split(".")[1] for key in matrices})
    assert layers and set(matrices) == {f"layers.{i}.{name}" for i in range(layers) for name in ("qkv", "o", "gu", "down")}
    for key, tensor in matrices.items():
        assert tensor.shape == matrices[f"layers.0.{key.split('.')[-1]}"].shape and prod(tensor.shape) == tensor.size
    weights = sum(tensor.size for tensor in matrices.values())
    head = header["audio_head"]
    assert head.dtype == "F32" and head.shape[0] % 1026 == 0
    codebooks = head.shape[0] // 1026
    query_width, hidden = matrices["layers.0.o"].shape
    kv_width = matrices["layers.0.qkv"].shape[1] - query_width
    assert query_width * 2 == QUERY_GROUP * kv_width
    print(f"{layers} layers, {codebooks} codebooks, {hz:g} steps per second of audio")
    for name in ("qkv", "o", "gu", "down"):
        rows, cols = matrices[f"layers.0.{name}"].shape
        print(f"{name:4} {rows:5} by {cols:5}    {rows * cols:10,} bytes per layer")
    print(f"{weights:,} W8 bytes per pass, {2 * weights:,} useful FLOP per row")
    kv_bytes = 2 * layers * kv_width
    print(f"FP32 audio head consumes {head.size:,} bytes and {2 * prod(head.shape):,} FLOP per row")
    print(f"KV cache uses {kv_bytes:,} BF16 bytes per position, {kv_bytes * KV_PAGE:,} per page")
    # Each output and down product writes eight FP32 partials, which normalization reads once.
    print(f"Partial sums move {2 * 2 * layers * 8 * hidden * 4:,} bytes per row through the memory hierarchy")
    read = weights / BANDWIDTH
    compute = 2 * weights / DENSE_FP16_FP32
    print(f"Roofline crossover at {read / compute:.2f} rows")
    print("rows   read_ms   math_ms   ideal_ms   ideal_xRT")
    for rows in (1, 8, 16, 32, 48, 64, 80, 96, 128, 160, 192, 208, 240, 256):
        ideal = max(read, compute * rows)
        print(f"{rows:4} {read * 1000:9.3f} {compute * rows * 1000:9.3f} {ideal * 1000:10.3f} {rows / (hz * ideal):11.1f}")
    # One prompt pass, then the codebook delay and enough settled frames to start playback.
    passes = 1 + codebooks - 1 + FIRST_FRAMES + HOLD_FRAMES
    print(f"One W8 weight read per pass for {passes} passes would take {passes * read * 1000:.2f} ms")
    # decode_pass_timing sets position 100. Attention includes the current key and value.
    prefix, own = 250, 101
    attention = 4 * layers * query_width * (prefix + own)
    codec = codec_flops(header)
    print(f"At {prefix} shared + {own} own positions, attention needs {attention:,} useful FLOP per row")
    print(f"Distinct KV bytes for that batch are {prefix * kv_bytes:,} shared + {own * kv_bytes:,} per row")
    print(f"The waveform decoder needs {codec:,} convolution FLOP per decoded frame before window overlap")
    limit = DENSE_FP16_FP32 / (2 * weights + attention + codec) / hz
    print(f"With one full row and one decoded frame per useful frame, dense arithmetic permits at most {limit:.1f} xRT")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
