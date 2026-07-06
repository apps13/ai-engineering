# MiniGPT — Learning Notes

Weekly concept notes, principle definitions, and resource summaries. See `CLAUDE.md` for the enforced conventions.

---

## Week 1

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

---

## Week 2

**How to run**
- Train once: `cd training && python train.py` — runs 3000 iterations, saves `checkpoint.pt`
- Generate many times: `python generate.py` — reads the checkpoint, produces different output each run due to random sampling
- Only retrain if you change hyperparameters, iterations, or the corpus — each run starts from scratch and overwrites the checkpoint

**Top to Bottom Flow — File by File**

Layer 1 — Data
- `corpus.py` — loads Shakespeare text from `input.txt`, builds a vocab of 65 unique chars, provides encode/decode to convert between text and integers, splits data into train and validation sets
- `batching.py` — takes encoded data and samples random chunks for training. Returns x (input) and y (target = x shifted one position right)

Layer 2 — Model
- `attention.py` — core mechanism, one attention head. Each token computes Q, K, V scores every other token via Q·K, applies the causal mask to block future positions, softmaxes into weights, and blends the values
- `multihead.py` — wraps attention.py, runs N heads in parallel each learning different relationships. Concatenates outputs and projects back to original embedding size
- `feedforward.py` — simple two-layer MLP (multi-layer perceptron). Runs independently on each token after attention has mixed context across the sequence. Attention = tokens talk to each other, feedforward = tokens think individually
- `block.py` — wraps multihead.py + feedforward.py into one transformer block. Adds LayerNorm and residual connections (`x = x + sublayer(x)`) so gradients flow cleanly through stacked layers. LayerNorm normalizes going into attention + feedforward so they stay in a stable range
- `gpt.py` — the full model. Converts token IDs to embeddings, adds positional embeddings, passed through N stacked blocks, applies a final LayerNorm, then projects to vocab size logits — one score per possible next char. Just orchestrates everything.

Layer 3 — Training
- `train.py` — the learning loop. Repeatedly sample a batch → forward pass through GPT → compute cross-entropy loss → backprop → AdamW updates every weight → repeat 3000 times → save checkpoint at end. Runs with x and y.
- `generate.py` — loads the checkpoint, starts from a seed token, runs a forward pass, samples the next character from the output probabilities, appends it, feeds the new sequence back in. Repeats until 300 chars of generated text. Runs with x only.

**Resources**
- [Karpathy — Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
