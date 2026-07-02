import torch

from multihead import MultiHeadAttention


def test_output_shape_matches_input():
    mha = MultiHeadAttention(n_embd=16, n_head=4, block_size=32)
    x = torch.randn(4, 32, 16)
    out = mha(x)
    assert out.shape == x.shape
