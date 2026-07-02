import torch

from feedforward import FeedForward


def test_output_shape_matches_input():
    ff = FeedForward(n_embd=16)
    x = torch.randn(4, 32, 16)
    out = ff(x)
    assert out.shape == x.shape
