import torch

from gpt import GPT


def test_forward_shape_without_targets():
    model = GPT(vocab_size=65, n_embd=16, n_head=4, n_layer=2, block_size=32)
    idx = torch.randint(0, 65, (4, 32))
    logits, loss = model(idx)
    assert logits.shape == (4, 32, 65)
    assert loss is None


def test_forward_with_targets_computes_loss():
    model = GPT(vocab_size=65, n_embd=16, n_head=4, n_layer=2, block_size=32)
    idx = torch.randint(0, 65, (4, 32))
    targets = torch.randint(0, 65, (4, 32))
    logits, loss = model(idx, targets)
    assert logits.shape == (4, 32, 65)
    assert loss is not None
    assert loss.ndim == 0
