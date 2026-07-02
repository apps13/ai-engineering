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

**Resources**
- [Karpathy — Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
