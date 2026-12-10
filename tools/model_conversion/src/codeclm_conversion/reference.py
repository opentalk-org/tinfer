"""Reference values for the native codeclm runtime's tests: one prompt run through the checkpoint
in plain fp32 PyTorch, with the values the runtime must reproduce.

The dump holds the prompt (a voice's prefix tokens and codes, a request's tokens), the rows a
greedy decode samples from it, each row's logits, hidden states along the way, and a stretch of
codes with the audio the codec decodes them to."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

from codeclm_conversion.layout import (AUDIO_EMBEDDING, BEGIN_CODE, BODY, CODEBOOK_SIZE, CODEBOOKS, CODEC, CODEC_PARTS, END_CODE, HEAD_DIM, HEADS,
                                     KV_HEADS, LAYERS, NORM_EPSILON, ROPE_THETA, TEXT_EMBEDDING)

DEVICE = "cuda"
STRIDES = (8, 5, 4, 2, 3)
# The layer whose output the alignment head reads.
MIDDLE = 18


def rms(value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + NORM_EPSILON) * scale


def rotate(value: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE over the last dimension of `[S, heads, 128]`."""
    frequencies = 1.0 / ROPE_THETA ** (torch.arange(0, HEAD_DIM, 2, device=DEVICE).float() / HEAD_DIM)
    angles = positions.float()[:, None] * frequencies[None]
    cos, sin = angles.cos()[:, None], angles.sin()[:, None]
    first, second = value[..., : HEAD_DIM // 2], value[..., HEAD_DIM // 2 :]
    return torch.cat([first * cos - second * sin, first * sin + second * cos], -1)


class Body:
    def __init__(self, source) -> None:
        get = lambda name: source.get_tensor(name).to(DEVICE).float()
        self.text = source.get_tensor(TEXT_EMBEDDING)
        self.audio = get(AUDIO_EMBEDDING)
        self.norm = get(BODY + "norm.weight")
        self.layers = []
        for index in range(LAYERS):
            prefix = f"{BODY}layers.{index}."
            attention = prefix + "self_attn."
            names = dict(ln1=prefix + "input_layernorm.weight", ln2=prefix + "post_attention_layernorm.weight", q=attention + "q_proj.weight",
                         k=attention + "k_proj.weight", v=attention + "v_proj.weight", o=attention + "o_proj.weight", qn=attention + "q_norm.weight",
                         kn=attention + "k_norm.weight", gate=prefix + "mlp.gate_proj.weight", up=prefix + "mlp.up_proj.weight", down=prefix + "mlp.down_proj.weight")
            self.layers.append({key: get(name) for key, name in names.items()})

    def adapt(self, state: dict) -> None:
        """Adds a low-rank adapter, as `tinfer-codeclm-adapter` takes it, to the matrices: its
        `qkv` and `gu` are those of the export, the layer's projections stacked."""
        for index, layer in enumerate(self.layers):
            added = {}
            for matrix in ("qkv", "o", "gu", "down"):
                down, up = state[f"{index}.{matrix}"]
                added[matrix] = (up.to(DEVICE).float() @ down.to(DEVICE).float()) * float(state["scale"])
            parts = dict(zip("qkv", added["qkv"].split([layer["q"].shape[0], layer["k"].shape[0], layer["v"].shape[0]])))
            parts.update(o=added["o"], down=added["down"], **dict(zip(("gate", "up"), added["gu"].chunk(2))))
            for name, part in parts.items():
                layer[name] = layer[name] + part

    def embed_text(self, tokens: list[int]) -> torch.Tensor:
        return self.text[torch.tensor(tokens)].to(DEVICE).float()

    def embed_codes(self, rows: torch.Tensor) -> torch.Tensor:
        offsets = torch.arange(CODEBOOKS, device=DEVICE) * CODEBOOK_SIZE
        return self.audio[rows.to(DEVICE) + offsets].sum(-2)

    def forward(self, hidden: torch.Tensor) -> dict[int, torch.Tensor]:
        """A causal pass over `[S, 2560]`; the hidden states after each layer of interest."""
        positions = torch.arange(hidden.shape[0], device=DEVICE)
        kept = {}
        for index, layer in enumerate(self.layers):
            normed = rms(hidden, layer["ln1"])
            query = rotate(rms((normed @ layer["q"].T).unflatten(-1, (HEADS, HEAD_DIM)), layer["qn"]), positions)
            key = rotate(rms((normed @ layer["k"].T).unflatten(-1, (KV_HEADS, HEAD_DIM)), layer["kn"]), positions)
            value = (normed @ layer["v"].T).unflatten(-1, (KV_HEADS, HEAD_DIM))
            attended = F.scaled_dot_product_attention(query.transpose(0, 1)[None], key.transpose(0, 1)[None], value.transpose(0, 1)[None],
                                                      is_causal=True, enable_gqa=True)[0].transpose(0, 1)
            hidden = hidden + attended.flatten(-2) @ layer["o"].T
            normed = rms(hidden, layer["ln2"])
            hidden = hidden + (F.silu(normed @ layer["gate"].T) * (normed @ layer["up"].T)) @ layer["down"].T
            if index + 1 in (1, MIDDLE, LAYERS):
                kept[index + 1] = hidden
        return kept

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return (rms(hidden, self.norm) @ self.audio.T).unflatten(-1, (CODEBOOKS, CODEBOOK_SIZE))


def greedy_rows(body: Body, prompt: torch.Tensor, steps: int) -> dict[str, torch.Tensor]:
    """Decodes greedily under the delay pattern: codebook `c` starts `c` rows late and holds the
    begin code until then. Returns the rows, each row's logits, and the hidden states that made it."""
    rows, logits, middle, last = [], [], [], []
    sequence = prompt
    for step in range(steps):
        kept = body.forward(sequence)
        scores = body.logits(kept[LAYERS][-1])
        row = scores.argmax(-1)
        row[step + 1 :] = BEGIN_CODE
        rows.append(row)
        logits.append(scores)
        middle.append(kept[MIDDLE][-1])
        last.append(kept[LAYERS][-1])
        if step >= CODEBOOKS and int(row[0]) == END_CODE:
            break
        sequence = torch.cat([sequence, body.embed_codes(row[None])])
    first_layer = body.forward(sequence[: prompt.shape[0]])[1]
    return dict(rows=torch.stack(rows), logits=torch.stack(logits), middle=torch.stack(middle), last=torch.stack(last), first_layer=first_layer)


def decode_audio(codec: dict[str, torch.Tensor], codes: torch.Tensor) -> torch.Tensor:
    """`[T, 8]` codes in 0..1023 to `[T * 960]` samples, as one window with zero padding."""
    weight = lambda name: codec[name].to(DEVICE).float()
    snake = lambda value, name: value + torch.sin(weight(name) * value) ** 2 / (weight(name) + 1e-9)
    conv = lambda value, name, dilation=1: F.conv1d(value, weight(name + ".weight"), weight(name + ".bias"), dilation=dilation,
                                                    padding=(codec[name + ".weight"].shape[-1] - 1) * dilation // 2)
    latent = 0
    for index in range(CODEBOOKS):
        quantizer = f"quantizer.quantizers.{index}."
        latent = latent + F.linear(weight(quantizer + "codebook.embed")[codes[:, index].to(DEVICE)], weight(quantizer + "project_out.weight"),
                                   weight(quantizer + "project_out.bias"))
    value = conv(F.linear(latent, weight("fc2.weight"), weight("fc2.bias")).T[None], "acoustic_decoder.conv1")
    for block, stride in enumerate(STRIDES):
        prefix = f"acoustic_decoder.block.{block}."
        frames = value.shape[-1]
        value = snake(value, prefix + "snake1.alpha")
        value = F.conv_transpose1d(value, weight(prefix + "conv_t1.weight"), weight(prefix + "conv_t1.bias"), stride=stride, padding=stride // 2)
        value = value[..., : frames * stride]
        for unit, dilation in ((1, 1), (2, 3), (3, 9)):
            name = prefix + f"res_unit{unit}"
            branch = conv(snake(value, name + ".snake1.alpha"), name + ".conv1", dilation)
            value = value + conv(snake(branch, name + ".snake2.alpha"), name + ".conv2")
    return conv(snake(value, "acoustic_decoder.snake1.alpha"), "acoustic_decoder.conv2")[0, 0]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Dump reference values for the native codeclm runtime's tests")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--voice-codes", type=Path, required=True, help="the voice's delayed codes, [T, 8] (.npy)")
    parser.add_argument("--voice-text", required=True, help="what the voice's reference audio says")
    parser.add_argument("--text", required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--adapter", type=Path, help="a trained adapter (.pt) the reference runs with")
    parser.add_argument("-o", "--output", type=Path, required=True)
    arguments = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(arguments.checkpoint / "tokenizer.json"))
    token, encode = tokenizer.token_to_id, lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    prefix = [token("<|tts|>"), token("<|ref_text|>"), *encode(arguments.voice_text), token("<|ref_audio|>")]
    request = [token("<|text|>"), *encode(arguments.text), token("<|audio|>")]
    voice = torch.from_numpy(np.load(arguments.voice_codes).astype(np.int64))
    with safe_open(str(arguments.checkpoint / "model.safetensors"), framework="pt") as source:
        body = Body(source)
        if arguments.adapter:
            body.adapt(torch.load(str(arguments.adapter), map_location="cpu"))
        codec = {name.removeprefix(CODEC): source.get_tensor(name) for name in source.keys() if name.startswith(CODEC) and name.removeprefix(CODEC).startswith(CODEC_PARTS)}
    prompt = torch.cat([body.embed_text(prefix), body.embed_codes(voice), body.embed_text(request)])
    dump = greedy_rows(body, prompt, arguments.steps)
    frames = voice.shape[0] - CODEBOOKS + 1
    raw = torch.stack([voice[codebook : codebook + frames, codebook] for codebook in range(CODEBOOKS)], 1).clamp(0, 1023)[:48]
    dump.update(prefix_tokens=torch.tensor(prefix), voice_codes=voice, request_tokens=torch.tensor(request))
    dump["codec.codes"] = raw
    dump["codec.audio"] = decode_audio(codec, raw)
    save_file({name: value.cpu().contiguous() for name, value in dump.items()}, str(arguments.output))
    print(json.dumps({name: list(value.shape) for name, value in dump.items()}))


if __name__ == "__main__":
    main()
