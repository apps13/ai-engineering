from pathlib import Path

import torch

CORPUS_PATH = Path(__file__).parent / "input.txt"


def load_text() -> str:
    """Reads the raw corpus from disk as a single string."""
    return CORPUS_PATH.read_text(encoding="utf-8")


def build_vocab(text: str) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """
    Finds every unique character in the text and assigns each an integer ID.

    Args:
        text: the raw corpus string
    Returns:
        chars: sorted list of unique characters
        stoi: "string to int" mapping (char -> id)
        itos: "int to string" mapping (id -> char)
    """
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    """Converts a string into a list of integer token IDs using the vocab."""
    return [stoi[ch] for ch in text]


def decode(ids: list[int], itos: dict[int, str]) -> str:
    """Converts a list of integer token IDs back into a string."""
    return "".join(itos[i] for i in ids)


def load_dataset(val_fraction: float = 0.1) -> tuple[torch.Tensor, torch.Tensor, dict[str, int], dict[int, str]]:
    """
    Loads and encodes the full corpus, then splits into train and val tensors.

    Args:
        val_fraction: fraction of data reserved for validation (default 10%)
    Returns:
        train_data: tensor of token IDs for training
        val_data: tensor of token IDs for validation
        stoi: char -> int mapping
        itos: int -> char mapping
    """
    text = load_text()
    _, stoi, itos = build_vocab(text)
    # converts the list of integer token IDs into a PyTorch tensor so the model can do math on it
    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    split = int(len(data) * (1 - val_fraction))
    return data[:split], data[split:], stoi, itos
