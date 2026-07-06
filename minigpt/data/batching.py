import torch

def get_batch(data: torch.Tensor, block_size: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Samples a random batch of input/target pairs from the data tensor.

    For each sequence in the batch:
      - x is a chunk of block_size tokens (the input)
      - y is the same chunk shifted one position to the right (the target)

    The x/y shift is the core training signal: at every position in x,
    the model must predict the next token, which is the character sitting
    one step ahead in y. For example:
      x = [18, 47, 56, 57]   ->  "Firs"
      y = [47, 56, 57, 58]   ->  "irst"
    So at position 0, input is 'F' (18) and the correct next token is 'i' (47).
    At position 1, input is 'i' (47) and the correct next token is 'r' (56). And so on.
    One batch of block_size tokens gives the model block_size training examples.

    Args:
        data: full encoded corpus as a 1D tensor of token IDs
        block_size: number of tokens in each input sequence
        batch_size: number of sequences to process in parallel
    Returns:
        x: input tensor of shape (batch_size, block_size)
        y: target tensor of shape (batch_size, block_size), x shifted right by 1
    """
    start_idx = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in start_idx])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in start_idx])
    return x, y
