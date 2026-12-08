"""Exports a codec language model TTS checkpoint for the native tinfer runtime."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from codeclm_conversion.layout import AUDIO_EMBEDDING, BODY, CODEBOOKS, CODEC, CODEC_PARTS, HEAD_DIM, LAYERS, ROPE_THETA, SAMPLE_RATE, TEXT_EMBEDDING


def quantize(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A matrix `[out, in]` as 8-bit weights `[in, out]` with one fp32 scale per output, whose
    largest magnitude maps to 127. Inputs lead so the product reads its weights in order."""
    weight = weight.float()
    scale = weight.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    return (weight / scale[:, None]).round().clamp(-127, 127).to(torch.int8).T.contiguous(), scale


def layer_tensors(source, index: int) -> dict[str, torch.Tensor]:
    """One layer's matrices as 8-bit weights with their scales, and its norm scales as fp32. The
    query, key and value projections are stacked into one product, and so are the MLP's gate
    and up projections."""
    prefix = f"{BODY}layers.{index}."
    attention = prefix + "self_attn."
    matrix = lambda name: source.get_tensor(name).to(torch.bfloat16)
    scale = lambda name: source.get_tensor(name).float()
    matrices = {
        "qkv": torch.cat([matrix(attention + f"{part}_proj.weight") for part in "qkv"]),
        "o": matrix(attention + "o_proj.weight"),
        "gu": torch.cat([matrix(prefix + "mlp.gate_proj.weight"), matrix(prefix + "mlp.up_proj.weight")]),
        "down": matrix(prefix + "mlp.down_proj.weight"),
    }
    tensors = {
        f"layers.{index}.ln1": scale(prefix + "input_layernorm.weight"),
        f"layers.{index}.ln2": scale(prefix + "post_attention_layernorm.weight"),
        f"layers.{index}.qn": scale(attention + "q_norm.weight"),
        f"layers.{index}.kn": scale(attention + "k_norm.weight"),
    }
    for name, value in matrices.items():
        tensors[f"layers.{index}.{name}"], tensors[f"layers.{index}.{name}.scale"] = quantize(value)
    return tensors


def code_table(codec: dict[str, torch.Tensor]) -> torch.Tensor:
    """What each code of each codebook adds to the decoder's input: its codebook vector through
    the quantizer's output projection and the decoder's input projection, `[8 * 1024, 256]`.
    The input projection's bias is added once, with the first codebook."""
    project, bias = codec["fc2.weight"].float(), codec["fc2.bias"].float()
    tables = []
    for index in range(CODEBOOKS):
        quantizer = f"quantizer.quantizers.{index}."
        vectors = torch.nn.functional.linear(
            codec[quantizer + "codebook.embed"].float(),
            codec[quantizer + "project_out.weight"].float(),
            codec[quantizer + "project_out.bias"].float(),
        )
        tables.append(vectors @ project.T + (bias if index == 0 else 0.0))
    return torch.cat(tables)


def decoder_tensors(codec: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The acoustic decoder in the runtime's layout: a convolution's weight per tap,
    `[K, Cout, Cin]` fp16, for a transposed one too (`[Cin, Cout, K]` in PyTorch); biases and
    Snake alphas flat fp32."""
    tensors = {}
    for name, value in codec.items():
        if not name.startswith("acoustic_decoder."):
            continue
        key = "codec." + name.removeprefix("acoustic_decoder.")
        transposed = ".conv_t" in name
        if name.endswith(".weight"):
            tensors[key] = value.float().permute(2, 1, 0).half() if transposed else value.float().permute(2, 0, 1).half()
        else:
            tensors[key] = value.float().flatten()
    return {key: value.contiguous() for key, value in tensors.items()}


def export_weights(checkpoint: Path, path: Path) -> None:
    tensors = {}
    with safe_open(str(checkpoint / "model.safetensors"), framework="pt") as source:
        tensors["text_embedding"] = source.get_tensor(TEXT_EMBEDDING).to(torch.bfloat16)
        audio = source.get_tensor(AUDIO_EMBEDDING)
        tensors["audio_embedding"] = audio.to(torch.bfloat16)
        # The embedding is also the output head, whose logits need fp32: they reach far past
        # where bf16 still tells neighbours apart.
        tensors["audio_head"] = audio.to(torch.bfloat16).float()
        tensors["norm"] = source.get_tensor(BODY + "norm.weight").float()
        for index in range(LAYERS):
            tensors.update(layer_tensors(source, index))
        codec = {name.removeprefix(CODEC): source.get_tensor(name) for name in source.keys() if name.removeprefix(CODEC).startswith(CODEC_PARTS) and name.startswith(CODEC)}
    tensors["rotary_frequencies"] = 1.0 / ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM)
    tensors["codec.codes"] = code_table(codec)
    tensors.update(decoder_tensors(codec))
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: value.contiguous() for name, value in tensors.items()}, str(path))


HEAD_NAMES = {"na": "audio_norm", "nk": "key_norm", "q.0": "query.0", "q.2": "query.2", "k": "key"}


def export_alignment_head(checkpoint: Path, path: Path) -> None:
    """The pointer head that times words, trained on the hidden states after the middle layer:
    two layer norms, a two-layer query projection and a key projection, all fp32 for the host."""
    state = torch.load(str(checkpoint), map_location="cpu")
    tensors = {f"{HEAD_NAMES[name.rsplit('.', 1)[0]]}.{name.rsplit('.', 1)[1]}": value.float().contiguous() for name, value in state.items()}
    save_file(tensors, str(path))


def write_manifest(output: Path, default_language: str, languages: list[str]) -> None:
    listed = ", ".join(f'"{language}"' for language in languages)
    manifest = f'architecture_id = "codeclm-v1"\nsample_rate = {SAMPLE_RATE}\ndefault_language = "{default_language}"\nsupported_languages = [{listed}]\n'
    (output / "model.toml").write_text(manifest, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export codec language model weights for the native tinfer runtime")
    parser.add_argument("checkpoint", type=Path, help="the checkpoint directory (model.safetensors, tokenizer.json)")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--supported-languages", nargs="+", required=True)
    parser.add_argument("--default-language", required=True)
    parser.add_argument("--alignment-head", type=Path, help="a trained word pointer head (.pt); without it the model reports no timings")
    arguments = parser.parse_args()
    (arguments.output / "voices").mkdir(parents=True, exist_ok=True)
    write_manifest(arguments.output, arguments.default_language, arguments.supported_languages)
    shutil.copyfile(arguments.checkpoint / "tokenizer.json", arguments.output / "tokenizer.json")
    export_weights(arguments.checkpoint, arguments.output / "native" / "weights.safetensors")
    if arguments.alignment_head:
        export_alignment_head(arguments.alignment_head, arguments.output / "native" / "alignment.safetensors")


if __name__ == "__main__":
    main()
