# MiniGPT

A GPT-style transformer built from scratch in PyTorch — no framework shortcuts (no `nn.Transformer`, no Hugging Face model classes). The point is to implement attention, layer norm, and backprop by hand.

## Conventions

- Layering: `data/` (corpus loading, tokenization, batching) → `model/` (transformer components) → `training/` (training loop, optimizer, checkpointing). `model/` must not depend on `training/`; `data/` exposes batches, not raw files.
- One class/function, one job (single responsibility) — e.g. attention, layer norm, and the training loop stay in separate units, not one big script.
- Don't build for hypothetical future needs: no config system, no multi-model abstraction, no GPU/distributed code until there's an actual second case requiring it.
- Tests live next to the module they test; at minimum, cover tensor shapes through each component.

## Principles Log

Definitions learned week by week, kept for reference — the "Conventions" section above is what's actually enforced.

### Week 1 Personal Notes

**Architecture**
- Layered Architecture: presentation / business logic / data access split into distinct layers.
- Monolith vs Microservices: monolith keeps all features in one deployable codebase (usual starting point); microservices split each feature into its own deployable service (usually later, only if needed).

**Design**
- SOLID:
  - **S**ingle Responsibility — one class, one job.
  - **O**pen/Closed — extend behavior, don't modify existing code.
  - **L**iskov Substitution — subclasses must honor parent contracts.
  - **I**nterface Segregation — keep interfaces small and focused.
  - **D**ependency Inversion — depend on abstractions, not implementations.
- DRY / KISS / YAGNI:
  - **DRY** — don't repeat yourself.
  - **KISS** — keep it simple, stupid.
  - **YAGNI** — you aren't going to need it.
- Separation of Concerns — each module/class/function owns one job, keeping things independently testable.

**Resources**
- [Anthropic — Prompt Engineering Tutorial](https://docs.anthropic.com/en/docs/build-with-claude/prompt-engineering/overview)
- [Karpathy — Intro to LLMs](https://www.youtube.com/watch?v=zjkBMFhNj_g)
- [3Blue1Brown — Attention, Visually](https://www.youtube.com/watch?v=eMlx5fFNoYc)
- [Anthropic — Building with Claude](https://docs.anthropic.com/en/docs/welcome)
