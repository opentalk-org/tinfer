"""The codec's encode path: a recording to its codes. The runtime only decodes, so this runs
where a voice is made, from the checkpoint's own encoder weights."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import torchaudio
from transformers import HubertConfig, HubertModel

from codeclm_conversion.layout import CODEBOOKS, SAMPLE_RATE

SEMANTIC_RATE = 16_000
# The semantic model frames 50 times a second and the codec 25.
SEMANTIC_STEP = 2
SEMANTIC_PADDING = 160
FRAME = 960
DILATIONS = (1, 3, 9)


def conv(codec: dict[str, torch.Tensor], value: torch.Tensor, name: str, stride: int = 1, padding: int = 0, dilation: int = 1) -> torch.Tensor:
    return F.conv1d(value, codec[name + ".weight"], codec.get(name + ".bias"), stride=stride, padding=padding, dilation=dilation)


def snake(codec: dict[str, torch.Tensor], value: torch.Tensor, name: str) -> torch.Tensor:
    alpha = codec[name + ".alpha"]
    return value + torch.sin(alpha * value) ** 2 / (alpha + 1e-9)


def acoustic(codec: dict[str, torch.Tensor], audio: torch.Tensor) -> torch.Tensor:
    """`[1, 1, samples]` to `[1, 256, frames]`."""
    value = conv(codec, audio, "acoustic_encoder.conv1", padding=3)
    blocks = len({name.split(".")[2] for name in codec if name.startswith("acoustic_encoder.block.")})
    for block in range(blocks):
        prefix = f"acoustic_encoder.block.{block}."
        for unit, dilation in enumerate(DILATIONS, start=1):
            name = prefix + f"res_unit{unit}"
            branch = conv(codec, snake(codec, value, name + ".snake1"), name + ".conv1", padding=3 * dilation, dilation=dilation)
            value = value + conv(codec, snake(codec, branch, name + ".snake2"), name + ".conv2")
        stride = codec[prefix + "conv1.weight"].shape[-1] // 2
        value = conv(codec, snake(codec, value, prefix + "snake1"), prefix + "conv1", stride=stride, padding=math.ceil(stride / 2))
    return conv(codec, snake(codec, value, "acoustic_encoder.snake1"), "acoustic_encoder.conv2", padding=1)


def semantic(codec: dict[str, torch.Tensor], audio: torch.Tensor) -> torch.Tensor:
    """`[1, 1, samples]` to `[1, 768, frames]`: the mean of the semantic model's layers,
    passed through the codec's own semantic encoder."""
    # In eval mode the model masks nothing, whatever its masking settings.
    model = HubertModel(HubertConfig()).eval()
    prefix = "semantic_model."
    model.load_state_dict({name.removeprefix(prefix): value for name, value in codec.items() if name.startswith(prefix)})
    samples = torchaudio.functional.resample(audio[:, 0], SAMPLE_RATE, SEMANTIC_RATE)
    layers = model(F.pad(samples, (SEMANTIC_PADDING, SEMANTIC_PADDING)), output_hidden_states=True).hidden_states
    value = torch.stack(layers, dim=1).mean(dim=1)[:, ::SEMANTIC_STEP].transpose(1, 2)
    value = conv(codec, value, "encoder_semantic.conv", padding=1)
    blocks = len({name.split(".")[2] for name in codec if name.startswith("encoder_semantic.conv_blocks.")})
    for block in range(blocks):
        prefix = f"encoder_semantic.conv_blocks.{block}."
        for unit in range(2):
            name = prefix + f"res_units.{unit}"
            value = value + conv(codec, F.elu(conv(codec, F.elu(value), name + ".conv1", padding=1)), name + ".conv2")
        value = conv(codec, value, prefix + "conv", padding=1)
    return value


def quantize(codec: dict[str, torch.Tensor], latent: torch.Tensor) -> torch.Tensor:
    """`[frames, 1024]` to `[frames, 8]`: each codebook codes what the ones before it left."""
    codes = []
    for index in range(CODEBOOKS):
        prefix = f"quantizer.quantizers.{index}."
        table = codec[prefix + "codebook.embed"]
        projected = F.linear(latent, codec[prefix + "project_in.weight"], codec[prefix + "project_in.bias"])
        chosen = torch.cdist(projected, table).argmin(dim=-1)
        latent = latent - F.linear(table[chosen], codec[prefix + "project_out.weight"], codec[prefix + "project_out.bias"])
        codes.append(chosen)
    return torch.stack(codes, dim=1)


@torch.no_grad()
def encode(codec: dict[str, torch.Tensor], samples: torch.Tensor) -> torch.Tensor:
    """Mono samples at the model rate to `[frames, 8]` codes in 0..1023."""
    audio = samples[None, None]
    meaning = semantic(codec, audio)
    sound = acoustic(codec, audio)
    # The two paths round a recording's length differently; half a frame of padding evens them.
    if sound.shape[-1] != meaning.shape[-1]:
        sound = acoustic(codec, F.pad(audio, (FRAME // 2, FRAME // 2)))
    latent = torch.cat([sound, meaning], dim=1)[0].T
    return quantize(codec, F.linear(latent, codec["fc.weight"], codec["fc.bias"]))
