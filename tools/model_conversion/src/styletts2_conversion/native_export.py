from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from styletts2_conversion.artifacts import architecture_id, write_manifest
from styletts2_conversion.source import load_symbols
from styletts2_conversion.model_graphs import strip_weight_norm
from styletts2_conversion.modules.load_utils import load_original_styletts2_model

# Only these components run at inference; the style encoders exist for voice conversion.
INFERENCE_COMPONENTS = ("bert", "bert_encoder", "predictor", "decoder", "text_encoder", "diffusion")


def load_model(checkpoint: Path, config: Path, plbert_config: Path) -> tuple[dict[str, torch.nn.Module], object]:
    model, model_config = load_original_styletts2_model(str(checkpoint), str(config), str(plbert_config))
    for component in INFERENCE_COMPONENTS:
        strip_weight_norm(model[component])
    return model, model_config


def native_layout(module: torch.nn.Module, name: str, value: torch.Tensor) -> torch.Tensor:
    """Matrices become fp16 GEMM operands and per-channel vectors stay fp32. A convolution's
    weight is stored per tap, [K, Cout, Cin], so each tap is one matrix product, and so is a
    dense transposed convolution's ([Cin, Cout, K] in PyTorch); a depthwise one keeps its
    [C, 1, K]. An LSTM's recurrent weight is stored transposed, [H, 4H], for coalesced reads in
    its recurrence."""
    if isinstance(module, torch.nn.Conv1d) and name == "weight":
        return value.permute(2, 0, 1).half()
    if isinstance(module, torch.nn.ConvTranspose1d) and name == "weight" and module.groups == 1:
        return value.permute(2, 1, 0).half()
    if isinstance(module, (torch.nn.ConvTranspose1d, torch.nn.Linear, torch.nn.Embedding)) and name == "weight":
        return value.half()
    if isinstance(module, torch.nn.LSTM) and name.startswith("weight_hh"):
        return value.t().half()
    if isinstance(module, torch.nn.LSTM) and name.startswith("weight_ih"):
        return value.half()
    return value.float()


def export_weights(model: dict[str, torch.nn.Module], path: Path) -> None:
    tensors = {}
    for component in INFERENCE_COMPONENTS:
        for module_name, module in model[component].named_modules():
            for name, value in [*module.named_parameters(recurse=False), *module.named_buffers(recurse=False)]:
                if name == "position_ids":
                    continue
                key = ".".join(part for part in (component, module_name, name) if part)
                tensors[key] = native_layout(module, name, value.detach()).contiguous()
    # The sampler's data scale is a plain attribute, not a parameter, so the runtime gets it here.
    tensors["diffusion.sigma_data"] = torch.tensor([float(model["diffusion"].diffusion.sigma_data)])
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export StyleTTS2 weights for the native tinfer runtime")
    parser.add_argument("checkpoint", type=Path, help="training checkpoint (.pth)")
    parser.add_argument("config", type=Path, help="the checkpoint's training config (.yml)")
    parser.add_argument("--plbert-config", type=Path, required=True, help="PLBERT config.yml (tools/model_conversion/plbert/config.yml)")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--symbols-file", type=Path, required=True)
    parser.add_argument("--supported-languages", nargs="+", required=True)
    parser.add_argument("--default-language", required=True)
    arguments = parser.parse_args()
    model, model_config = load_model(arguments.checkpoint, arguments.config, arguments.plbert_config)
    symbols = load_symbols(arguments.symbols_file, model_config.n_token)
    parameters = [
        (f"{component}.{name}", tuple(value.shape))
        for component in INFERENCE_COMPONENTS
        for name, value in model[component].named_parameters()
    ]
    architecture = architecture_id(model_config, parameters, 1, 512, 5)
    write_manifest(arguments.output, architecture, arguments.default_language, arguments.supported_languages, symbols)
    export_weights(model, arguments.output / "native" / "weights.safetensors")


if __name__ == "__main__":
    main()
