"""Reference activations for the native runtime's tests: graphs A and BC in fp32 PyTorch, on
realistic inputs, with the intermediate values each native layer must reproduce."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import save_file

from styletts2_conversion.convert_voices import mono_waveform
from styletts2_conversion.model_graphs import EngineA, EngineBC, core_samples
from styletts2_conversion.modules import istftnet
from styletts2_conversion.modules.decoder import DecoderBackbone
from styletts2_conversion.native_export import load_model
from styletts2_conversion.voice.encoder import StyleTTS2VoiceEncoder

WINDOW_PRE = 32
WINDOW_FRAMES = 176
WINDOW_CORE = 128
SAMPLES_PER_FRAME = 600
SIGMAS = [3.0, 1.0, 0.1, 0.01, 0.0001, 0.0001]


def hash32(value: np.ndarray) -> np.ndarray:
    value = value ^ (value >> np.uint32(16))
    value = value * np.uint32(0x7FEB352D)
    value = value ^ (value >> np.uint32(15))
    value = value * np.uint32(0x846CA68B)
    return value ^ (value >> np.uint32(16))


def source_noise(seed: int, sample: int) -> np.ndarray:
    """The seeded Gaussian noise of one window, as the runtime generates it per (sample, harmonic)."""
    base = (seed + sample * 9) % (1 << 64)
    offsets = np.arange(WINDOW_FRAMES * SAMPLES_PER_FRAME * 9, dtype=np.uint64)
    seeds = ((np.uint64(base) + offsets) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    with np.errstate(over="ignore"):
        first = (hash32(seeds) & np.uint32(0xFFFFFF)).astype(np.float32) / np.float32(16777216.0) + np.float32(1e-7)
        second_seed = seeds * np.uint32(2654435761) + np.uint32(1)
        second = (hash32(second_seed) & np.uint32(0xFFFFFF)).astype(np.float32) / np.float32(16777216.0)
    noise = np.sqrt(-2.0 * np.log(first)) * np.cos(2.0 * np.pi * second)
    return noise.astype(np.float32).reshape(WINDOW_FRAMES * SAMPLES_PER_FRAME, 9)


def durations(raw: torch.Tensor, length: int) -> np.ndarray:
    return np.maximum(1, np.rint(raw[:length].cpu().numpy())).astype(np.int64)


def placement(cursor: int, total: int) -> tuple[int, tuple[int, int]]:
    """The window rendering frames from `cursor` of a `total`-frame unit: its first frame, and its
    core's start in it and frame count. It stays within the unit wherever the unit fills it."""
    start = min(max(cursor - WINDOW_PRE, 0), max(total - WINDOW_FRAMES, 0))
    return start, (cursor - start, min(WINDOW_CORE, total - cursor))


def window(encoded: torch.Tensor, text: torch.Tensor, frames: np.ndarray, start: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Expands token features to the frames [start, start + 176); past the unit's end the last token's."""
    token_of_frame = np.repeat(np.arange(len(frames)), frames)
    tokens = torch.from_numpy(token_of_frame[np.minimum(np.arange(start, start + WINDOW_FRAMES), len(token_of_frame) - 1)])
    return encoded[tokens.to(encoded.device)].T, text[:, tokens.to(text.device)]


def run_bc(engine: EngineBC, inputs: dict[str, torch.Tensor], core: tuple[int, int], prefix: str, out: dict[str, torch.Tensor]) -> torch.Tensor:
    f0, noise = engine._prosody(inputs["en"], inputs["s"])
    harmonic, next_phase = engine._harmonic(f0, inputs["phase"], inputs["source_noise"], core)
    generator = engine.decoder.generator
    value, _ = DecoderBackbone.forward(engine.decoder, inputs["asr"], f0, noise, inputs["ref"])
    out.update({f"{prefix}.f0": f0, f"{prefix}.n": noise, f"{prefix}.harmonic": harmonic, f"{prefix}.backbone": value})
    for index in range(generator.num_upsamples):
        value = torch.nn.functional.leaky_relu(value, istftnet.LRELU_SLOPE)
        source = generator.noise_res[index](generator.noise_convs[index](harmonic), inputs["ref"])
        value = generator.ups[index](value)
        if index == generator.num_upsamples - 1:
            value = generator.reflection_pad(value)
        value = generator._process_resblocks(value + source, inputs["ref"], index)
        out[f"{prefix}.stage{index}"] = value
    audio = core_samples(generator._generate_output(value), core[0])
    out.update({f"{prefix}.audio": audio, f"{prefix}.next_phase": next_phase})
    return next_phase


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Dump StyleTTS2 reference activations for native tests")
    parser.add_argument("checkpoint", type=Path, help="training checkpoint (.pth)")
    parser.add_argument("config", type=Path, help="the checkpoint's training config (.yml)")
    parser.add_argument("--plbert-config", type=Path, required=True, help="PLBERT config.yml (tools/model_conversion/plbert/config.yml)")
    parser.add_argument("voice_wav", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    arguments = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, model_config = load_model(arguments.checkpoint, arguments.config, arguments.plbert_config)
    for component in model.values():
        component.cuda().eval()
    waveform, rate = sf.read(arguments.voice_wav, dtype="float32")
    ref_s = StyleTTS2VoiceEncoder(model, "cuda", model_config.preprocess.sr).compute_style_from_waveform(
        mono_waveform(waveform), rate
    ).reshape(1, 256).float().cuda()
    a = EngineA(model, len(SIGMAS) - 1).eval()
    bc = EngineBC(model.predictor, model.decoder).eval()

    generator = torch.Generator().manual_seed(7)
    batch, tokens = 2, 48
    a_inputs = {
        "tokens": torch.randint(1, model_config.n_token, (batch, tokens), generator=generator).cuda(),
        "mask": torch.zeros(batch, tokens, dtype=torch.bool).cuda(),
        "ref_s": ref_s.repeat(batch, 1),
        "noise": torch.randn(batch, 1, 256, generator=generator).cuda(),
        "step_noise": torch.randn(batch, len(SIGMAS) - 2, 1, 256, generator=generator).cuda(),
        "alpha": torch.full((batch, 1), 0.3).cuda(),
        "beta": torch.full((batch, 1), 0.7).cuda(),
        "scale": torch.ones(batch).cuda(),
        "sigmas": torch.tensor(SIGMAS).cuda(),
        "use_diffusion": torch.ones(batch, dtype=torch.bool).cuda(),
        "previous_s": torch.zeros(batch, 256).cuda(),
        "has_previous": torch.zeros(batch, dtype=torch.bool).cuda(),
        "style_interpolation": torch.full((batch,), 0.7).cuda(),
    }
    names = ["duration", "encoded", "text", "style", "ref", "bert", "duration_encoding"]
    a_outputs = a(*a_inputs.values())
    out = {f"a.in.{name}": value for name, value in a_inputs.items()}
    out.update({f"a.out.{name}": value for name, value in zip(names, a_outputs)})
    out.update({f"a.out.step{index}": value for index, value in enumerate(a_outputs[len(names):])})

    duration, encoded, text, style, ref = a_outputs[:5]
    for item in range(batch):
        frames = durations(duration[item], tokens)
        seed = 1000 + item
        phase = torch.zeros(1, 9).cuda()
        for index, cursor in enumerate((0, WINDOW_CORE)):
            start, core = placement(cursor, int(frames.sum()))
            en, asr = window(encoded[item], text[item], frames, start)
            inputs = {
                "en": en[None], "asr": asr[None], "s": style[item : item + 1], "ref": ref[item : item + 1],
                "phase": phase, "source_noise": torch.from_numpy(source_noise(seed, start * SAMPLES_PER_FRAME)).cuda()[None],
            }
            prefix = f"bc{item}.w{index}"
            out.update({f"{prefix}.in.{name}": value for name, value in inputs.items() if name != "source_noise"})
            out[f"{prefix}.in.seed"] = torch.tensor([seed + start * SAMPLES_PER_FRAME * 9], dtype=torch.int64)
            out[f"{prefix}.in.frames"] = torch.from_numpy(frames)
            out[f"{prefix}.in.core"] = torch.tensor(core, dtype=torch.int64)
            phase = run_bc(bc, inputs, core, prefix, out)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: value.detach().cpu().clone().contiguous() for name, value in out.items()}, str(arguments.output))


if __name__ == "__main__":
    main()
