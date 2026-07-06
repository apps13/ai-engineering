import torch
import torch.nn as nn

from feedforward import FeedForward
from multihead import MultiHeadAttention


class Block(nn.Module):
    """
    One transformer block: attention + feedforward, each with LayerNorm and a residual.
    Attention lets tokens look at each other. Feedforward lets each token think individually.
    The residual (x = x + sublayer(x)) adds the input back after each step so gradients
    can flow cleanly through many stacked layers without vanishing.
    """

    def __init__(self, n_embd: int, n_head: int, block_size: int):
        super().__init__()
        self.attn = MultiHeadAttention(n_embd, n_head, block_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)  # normalize before attention
        self.ln2 = nn.LayerNorm(n_embd)  # normalize before feedforward

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm + residual: each sub-layer's output is added back to its
        # own input, so the block can learn to do nothing (identity) if needed.
        x = x + self.attn(self.ln1(x))  # tokens gather context from each other
        x = x + self.ffwd(self.ln2(x))  # each token processes what it gathered
        return x
