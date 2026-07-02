import torch

from attention import Head


def test_output_shape():
    head = Head(n_embd=16, head_size=8, block_size=32)
    x = torch.randn(4, 32, 16)
    out = head(x)
    assert out.shape == (4, 32, 8)


def test_causal_mask_blocks_future_positions():
    torch.manual_seed(0)
    head = Head(n_embd=16, head_size=8, block_size=32)
    x = torch.randn(1, 32, 16)

    out_full = head(x)

    x_changed = x.clone()
    x_changed[0, -1, :] = torch.randn(16)
    out_changed = head(x_changed)

    # Changing the last token must not affect earlier positions' outputs.
    assert torch.allclose(out_full[0, :-1], out_changed[0, :-1], atol=1e-6)
