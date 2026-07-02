import torch

from batching import get_batch


def test_batch_shapes():
    data = torch.arange(100)
    x, y = get_batch(data, block_size=8, batch_size=4)
    assert x.shape == (4, 8)
    assert y.shape == (4, 8)


def test_target_is_shifted_by_one():
    data = torch.arange(100)
    x, y = get_batch(data, block_size=8, batch_size=4)
    assert torch.equal(y[:, :-1], x[:, 1:])
