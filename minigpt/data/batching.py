import torch


def get_batch(data: torch.Tensor, block_size: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    start_idx = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in start_idx])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in start_idx])
    return x, y
