import torch

from block import Block


def test_output_shape_matches_input():
    block = Block(n_embd=16, n_head=4, block_size=32)
    x = torch.randn(4, 32, 16)
    out = block(x)
    assert out.shape == x.shape


def test_residual_path_preserves_input_when_sublayers_are_zero():
    block = Block(n_embd=16, n_head=4, block_size=32)
    block.attn.forward = lambda x: torch.zeros_like(x)
    block.ffwd.forward = lambda x: torch.zeros_like(x)

    x = torch.randn(4, 32, 16)
    out = block(x)
    assert torch.allclose(out, x)
