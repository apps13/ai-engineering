import torch
import torch.nn as nn
import torch.nn.functional as F

from block import Block


class GPT(nn.Module):
    """
    The full GPT model — assembles all the pieces into one end-to-end network.
    Converts token IDs to embeddings, adds position information, passes through
    N stacked transformer blocks, then projects to vocab-size logits (one score
    per possible next character). If targets are provided, also computes the loss.
    """

    def __init__(self, vocab_size: int, n_embd: int, n_head: int, n_layer: int, block_size: int):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)    # what character is this?
        self.position_embedding = nn.Embedding(block_size, n_embd) # where in the sequence is it?
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size) for _ in range(n_layer)])  # N stacked transformer blocks
        self.ln_f = nn.LayerNorm(n_embd)          # final layernorm before output
        self.head = nn.Linear(n_embd, vocab_size)  # project to vocab size → one score per character

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Forward pass through the full model.

        Args:
            idx: token ID tensor of shape (batch, block_size)
            targets: optional target tensor of shape (batch, block_size) for computing loss
        Returns:
            logits: shape (batch, block_size, vocab_size) — score for each possible next token
            loss: cross-entropy loss if targets provided, else None
        """
        _, T = idx.shape
        tok_emb = self.token_embedding(idx)                                 # (batch, T, n_embd)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))  # (T, n_embd)
        x = tok_emb + pos_emb                                               # combine character + position meaning
        x = self.blocks(x)                                                  # pass through N transformer blocks
        x = self.ln_f(x)                                                    # final layernorm
        logits = self.head(x)                                               # (batch, T, vocab_size)

        if targets is None:
            return logits, None

        B, T, C = logits.shape
        loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))  # compare predictions to targets
        return logits, loss
