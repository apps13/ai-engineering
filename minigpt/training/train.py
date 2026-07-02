import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "data"))
sys.path.append(str(Path(__file__).parent.parent / "model"))

import torch

from batching import get_batch
from corpus import load_dataset
from gpt import GPT

BLOCK_SIZE = 32
N_EMBD = 64
N_HEAD = 4
N_LAYER = 2
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
MAX_ITERS = 3000
EVAL_INTERVAL = 300
CHECKPOINT_PATH = Path(__file__).parent / "checkpoint.pt"


@torch.no_grad()
def estimate_val_loss(model: GPT, val_data: torch.Tensor, eval_iters: int = 50) -> float:
    model.eval()
    losses = torch.zeros(eval_iters)
    for i in range(eval_iters):
        x, y = get_batch(val_data, BLOCK_SIZE, BATCH_SIZE)
        _, loss = model(x, y)
        losses[i] = loss.item()
    model.train()
    return losses.mean().item()


def train() -> None:
    train_data, val_data, stoi, itos = load_dataset()
    model = GPT(vocab_size=len(stoi), n_embd=N_EMBD, n_head=N_HEAD, n_layer=N_LAYER, block_size=BLOCK_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for step in range(MAX_ITERS):
        x, y = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE)
        _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % EVAL_INTERVAL == 0 or step == MAX_ITERS - 1:
            val_loss = estimate_val_loss(model, val_data)
            print(f"step {step}: train loss {loss.item():.4f}, val loss {val_loss:.4f}")

    torch.save(
        {
            "model_state": model.state_dict(),
            "stoi": stoi,
            "itos": itos,
            "config": {
                "n_embd": N_EMBD,
                "n_head": N_HEAD,
                "n_layer": N_LAYER,
                "block_size": BLOCK_SIZE,
            },
        },
        CHECKPOINT_PATH,
    )
    print(f"saved checkpoint to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train()
