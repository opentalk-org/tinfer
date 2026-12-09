"""Makes one StyleTTS2 voice from a recording: the server's `voice_tool` for a StyleTTS2 model.

The server runs it for each uploaded voice with `--audio FILE --output FILE`; the checkpoint
arguments are fixed in the model's configuration. The encoder lives only as long as the run."""

from __future__ import annotations

import argparse
from pathlib import Path

import soundfile as sf
import torch

from styletts2_conversion.artifacts import write_tinf
from styletts2_conversion.convert_voices import mono_waveform, validate_voice_vector
from styletts2_conversion.modules.load_utils import load_original_styletts2_model
from styletts2_conversion.voice.encoder import StyleTTS2VoiceEncoder


def make_voice(checkpoint: Path, config: Path, plbert_config: Path, audio: Path, output: Path) -> None:
    model, model_config = load_original_styletts2_model(str(checkpoint), str(config), str(plbert_config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for component in model.values():
        component.to(device).eval()
    encoder = StyleTTS2VoiceEncoder(model, device, model_config.preprocess.sr)
    waveform, sample_rate = sf.read(audio, dtype="float32")
    vector = validate_voice_vector(encoder.compute_style_from_waveform(mono_waveform(waveform), sample_rate))
    write_tinf(output, {"ref_s": vector})


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a StyleTTS2 voice from a recording")
    parser.add_argument("checkpoint", type=Path, help="training checkpoint (.pth)")
    parser.add_argument("config", type=Path, help="the checkpoint's training config (.yml)")
    parser.add_argument("--plbert-config", type=Path, required=True, help="PLBERT config.yml (tools/model_conversion/plbert/config.yml)")
    parser.add_argument("--audio", type=Path, required=True, help="the recording, any format libsndfile reads")
    parser.add_argument("--text", help="what the recording says; a StyleTTS2 voice does not use it")
    parser.add_argument("--output", type=Path, required=True, help="the .tinf to write")
    arguments = parser.parse_args()
    make_voice(arguments.checkpoint, arguments.config, arguments.plbert_config, arguments.audio, arguments.output)


if __name__ == "__main__":
    main()
