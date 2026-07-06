import torch
import torch.nn as nn

from attention import Head


class MultiHeadAttention(nn.Module):
    """
    Runs multiple attention heads in parallel and combines their outputs.
    Each head can learn to look for different relationships in the sequence.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        head_size = n_embd // n_head  # split embedding equally across heads
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(head_size * n_head, n_embd)  # combine all heads back into one vector

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)  # run all heads, concatenate
        return self.proj(out)  # project back to n_embd
