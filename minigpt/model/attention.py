import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """
    One attention head: the core attention mechanism.
    Each token looks at all previous tokens, scores how relevant they are,
    and blends their values accordingly. Wrapped by MultiHeadAttention in multihead.py,
    which runs N of these in parallel. Slotted into a full transformer step in block.py.
    """

    def __init__(self, n_embd: int, head_size: int, block_size: int):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)    # what each token advertises
        self.query = nn.Linear(n_embd, head_size, bias=False)  # what each token is looking for
        self.value = nn.Linear(n_embd, head_size, bias=False)  # what each token contributes if attended to
        # Causal mask: position i can only attend to positions <= i.
        self.register_buffer("causal_mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, T, _ = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        head_size = k.shape[-1]
        weights = q @ k.transpose(-2, -1) * head_size**-0.5  # attention scores, scaled to prevent softmax saturation
        weights = weights.masked_fill(self.causal_mask[:T, :T] == 0, float("-inf"))  # block future positions
        weights = F.softmax(weights, dim=-1)  # convert scores to probabilities that sum to 1
        return weights @ v  # blend values weighted by attention scores
