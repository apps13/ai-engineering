# MiniGPT

A GPT-style transformer built from scratch in PyTorch — no framework shortcuts (no `nn.Transformer`, no Hugging Face model classes). The point is to implement attention, layer norm, and backprop by hand.

Learning notes live in the root [`NOTES.md`](../NOTES.md).

## Conventions

- Layering: `data/` (corpus loading, tokenization, batching) → `model/` (transformer components) → `training/` (training loop, optimizer, checkpointing). `model/` must not depend on `training/`; `data/` exposes batches, not raw files.
- One class/function, one job (single responsibility) — e.g. attention, layer norm, and the training loop stay in separate units, not one big script.
- Don't build for hypothetical future needs: no config system, no multi-model abstraction, no GPU/distributed code until there's an actual second case requiring it.
- Tests live next to the module they test; at minimum, cover tensor shapes through each component.
