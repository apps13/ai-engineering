import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Simple two-layer MLP applied to each token independently.
    Runs after attention — attention lets tokens talk to each other,
    feedforward lets each token think individually about what it gathered.
    Expands to 4x the embedding size in the middle for more computation room,
    then compresses back down.
    """

    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),  # expand: 64 → 256
            nn.ReLU(),                        # activation: negative values → 0
            nn.Linear(4 * n_embd, n_embd),   # compress: 256 → 64
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
