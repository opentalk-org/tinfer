import torch

from codeclm_conversion.adapter import MATRICES, adapter_tensors
from codeclm_conversion.layout import LAYERS

RANK, INPUTS, OUTPUTS = 5, 12, 7


def test_an_adapter_keeps_its_product_in_eight_bits() -> None:
    torch.manual_seed(0)
    state: dict = {f"{layer}.{matrix}": (torch.randn(RANK, INPUTS), torch.randn(OUTPUTS, RANK)) for layer in range(LAYERS) for matrix in MATRICES}
    state["scale"] = 0.5
    tensors = adapter_tensors(state)
    assert len(tensors) == LAYERS * len(MATRICES) * 4
    down, up = state["3.gu"]
    a, b = tensors["layers.3.gu.a"], tensors["layers.3.gu.b"]
    # A rank of 5 is padded to 16.
    assert (a.dtype, tuple(a.shape), b.dtype, tuple(b.shape)) == (torch.int8, (INPUTS, 16), torch.int8, (16, OUTPUTS))
    assert not a[:, RANK:].any() and not b[RANK:].any()
    row = torch.randn(INPUTS)
    low = (row @ a.float()) * tensors["layers.3.gu.a.scale"]
    added = (low @ b.float()) * tensors["layers.3.gu.b.scale"]
    wanted = 0.5 * (up @ (down @ row))
    assert torch.linalg.norm(added - wanted) < 0.02 * torch.linalg.norm(wanted)
