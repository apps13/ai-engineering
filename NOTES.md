# AI Engineering — Learning Notes

Weekly concept notes, principle definitions, and resource summaries across all 12 weeks. See `CLAUDE.md` for the enforced conventions.

---

## Week 1

**Architecture**
- Layered Architecture: presentation / business logic / data access split into distinct layers. Usually the baseline model for structuring any AI service.
  - Pros: simplest/easiest to start, low operational overhead, transactional consistency (one DB, one server)
  - Cons: organized by tech not business domain/feature, layers are often leaky, can get messy and hard to follow eventually
- Monolith vs Microservices:
  - Monolith — one deployable unit, all features (auth, payments, users, notifications) live in a single codebase
  - Microservice — each feature is its own independently deployable service, connected via network/API
  - Modular Monolith — a monolith with strict internal module boundaries; can be split later
  - Early stage / small team → monolith. Clear domain boundaries, one part needs scale → microservices.
  - Don't start with microservices, earn them.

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

**How to run (MiniGPT)**
- Train once: `cd minigpt/training && python train.py` — runs 3000 iterations, saves `checkpoint.pt`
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

**Concepts**

- Tokenization — converts text to integers the model can do math on. Character-level (65 tokens) vs production BPE (50k+ tokens, e.g. tiktoken). Same pipeline, different granularity.
- Embeddings — each token ID maps to a learned vector. More dimensions = more capacity to encode meaning. Our model: 64 dims. Production models: 768–12,288+.
- Positional embeddings — attention has no built-in sense of order. Position embeddings are added to token embeddings so the model knows where each token sits in the sequence.
- Attention score — Q·K dot product measuring how relevant one token is to another. Scaled by √head_size to prevent softmax saturation.
- Q, K, V — Query (what this token is looking for), Key (what each token advertises), Value (what each token contributes if attended to).
- Causal mask — lower-triangular mask that blocks future positions. Token at position 3 cannot look at positions 4, 5, 6... Makes this a language model (left to right only).
- Softmax — converts raw attention scores into weights that sum to 1. Used twice: inside attention (blend values) and in generation (sample next token).
- Residual connections — `x = x + sublayer(x)`. Adds the original input back after each sub-layer so gradients flow cleanly through many stacked layers without vanishing.
- LayerNorm — normalizes each token's vector before attention and feedforward. Keeps numbers in a stable range so training doesn't blow up.
- Cross-entropy loss — measures how wrong the prediction was for the next token. Lower = model is more confident and correct.
- Gradient — not a yes/no. A magnitude and direction for every weight telling it how much to adjust and which way. Output of backpropagation.
- Backpropagation — traces the loss backwards through every operation in the model, computing gradients for every weight automatically (PyTorch handles this via `.backward()`).
- AdamW — the optimizer. Smarter than plain gradient descent: uses momentum (builds speed on consistent slopes), adaptive learning rates (per weight), and weight decay (prevents any weight growing too large).
- PyTorch — deep learning framework providing tensor math and automatic differentiation (autograd). `.backward()` computes all gradients; `optimizer.step()` applies them.

**Resources**
- [Karpathy — Let's Build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- [nanoGPT](https://github.com/karpathy/nanoGPT)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)

---

## Week 3

**Architecture**
- RAG Architecture Patterns — core architecture for the single most common AI engineer interview topic.
  - Chunking strategy — how do you split the input? (too broad = noisy bullet, too narrow = loses context)
  - Indexing — how embeddings get stored and searched. Each chunk → vector.
  - Vector index — where embeddings are stored (in-memory or vector DB)
  - Retrieval — dense (semantic similarity) vs sparse (BM25/keyword) vs hybrid (both via RRF). For jobsearch-ai: in-memory is enough, embed each resume bullet once at upload time. At generation, embed the job description and search for bullets close to it.
  - Reranking — refine results after retrieval (optional). After top 10 bullets, reranker scores them more carefully and reorders.
  - Context assembly — how retrieved chunks get passed to the LLM. Instead of sending the full resume PDF, send only the relevant bullets that are similar to the job description.
  - What changes in jobsearch-ai: `generator.py` swaps resume text for relevant bullets; before calling `CoverLetterService.generate()`, run the retrieval pipeline to get relevant bullets first. New files: `chunker.py` (chunking strategy), `embedder.py` (indexing), `retriever.py` (retrieval), `indexer.py` (vector index).
- Vector Database Architecture — stores embeddings (float arrays) and lets you search by similarity.
  - HNSW (Hierarchical Navigable Small World) — think of it like a city: highway layer, street layer, neighborhood layer. Start at highway → jump to whichever city is closest to target → drop to streets, navigate precisely → drop to neighborhoods, find closest match. Zoom in layer by layer instead of checking everything.
  - Metadata filtering — don't just search by vector similarity, also filter by structured fields (e.g. return chunks where `source=resume` AND `section=experience`)
  - In-memory: embeddings in RAM, reloaded on startup. Sufficient for small corpora.
  - External vector DB: persistent, scales to millions of vectors. Needed at scale.

**Design**
- Composition over Inheritance — rather than subclassing, combine small focused pieces. Ask: "Am I extending a class, or am I combining small focused pieces?" If the latter, composition is the right call.
- Dependency Injection — pass dependencies in instead of hardcoding them. Ex: a retriever shouldn't hardcode which embedding model it uses — accept it as a parameter so you can swap dense search for BM25 without touching core logic.
- Law of Demeter — only talk to your immediate collaborators. Don't pass through a chain of objects to get what you need.
- Immutability & Pure Functions — functions shouldn't have side effects, and data shouldn't change after creation. Given the same input, always return the same output. Pure where possible, stateful when necessary — keep them separate. In RAG, pure retrieval/generation functions should be separate from indexing and persistence functions.

**How it works (jobsearch-ai RAG upgrade)**
- `chunker.py` — splits resume text into individual bullets
- `embedder.py` — converts bullets to vectors using OpenAI `text-embedding-3-small`
- `retriever.py` — hybrid pipeline: dense (cosine similarity) + BM25 (keyword match), merged via Reciprocal Rank Fusion (RRF). Returns top_k most relevant bullets for a given job description.
- `generator.py` — updated to receive relevant bullets instead of the full resume text
- `.claude/commands/reindex.md` — custom slash command to re-run the embedding/reindex job on demand

**Resources**
- [Anthropic — Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval)
- [Pinecone — Learn RAG Series](https://www.pinecone.io/learn/series/rag/)
- [BM25 Explained](https://docs.vespa.ai/en/reference/bm25.html)
- [Cohere — Reranker Docs](https://docs.cohere.com/docs/reranking)
