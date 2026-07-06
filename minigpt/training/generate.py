import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent / "data"))
sys.path.append(str(Path(__file__).parent.parent / "model"))

import torch
import torch.nn.functional as F

from corpus import decode
from gpt import GPT

CHECKPOINT_PATH = Path(__file__).parent / "checkpoint.pt"


def load_model() -> tuple[GPT, dict]:
    """Loads the trained model and vocab from the checkpoint saved by train.py."""
    checkpoint = torch.load(CHECKPOINT_PATH, weights_only=False)
    config = checkpoint["config"]
    model = GPT(vocab_size=len(checkpoint["stoi"]), **config)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def generate(model: GPT, idx: torch.Tensor, max_new_tokens: int, block_size: int) -> torch.Tensor:
    """
    Generates new tokens autoregressively — one character at a time.
    Each step: run forward pass → get probabilities → sample next character → append → repeat.
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]          # trim to block_size (model can't see further back)
        logits, _ = model(idx_cond)               # forward pass → logits for every position
        last_logits = logits[:, -1, :]            # only care about the last position's prediction
        probs = F.softmax(last_logits, dim=-1)    # convert logits to probabilities
        next_idx = torch.multinomial(probs, num_samples=1)  # sample next character
        idx = torch.cat([idx, next_idx], dim=1)  # append to sequence and feed back in
    return idx


if __name__ == "__main__":
    model, checkpoint = load_model()
    itos = checkpoint["itos"]
    block_size = checkpoint["config"]["block_size"]

    seed = torch.zeros((1, 1), dtype=torch.long)  # start from a blank seed token
    out = generate(model, seed, max_new_tokens=300, block_size=block_size)
    print(decode(out[0].tolist(), itos))
