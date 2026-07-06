# ai-engineering

Portfolio repo for learning and demonstrating AI engineering concepts. Each app lives in its own top-level folder and has its own `CLAUDE.md` for domain-specific conventions — this file only covers rules that apply across all of them.

## Repo structure

- One folder per app (e.g. `minigpt/`), each independently runnable/installable.
- No shared library code between apps unless a real duplication problem shows up — don't pre-build a shared `common/` package.

## Code style

- No comments unless the WHY is non-obvious (hidden constraint, workaround, subtle invariant). Don't restate what the code already says.
- Prefer simple, direct code over abstractions built for hypothetical future needs (YAGNI). Don't add config systems, plugin layers, or generalized interfaces until there's a second real use case.
- Type hints on function signatures where practical.

## Comments

- Keep comments simple, to the point, and easy to understand when referenced later.
- Use docstrings (`"""..."""`) inside classes and functions — single line for simple ones, multi-line with Args/Returns for complex ones.
- Use inline `#` comments on lines where the purpose isn't immediately obvious.
- Use block `#` comments above a group of related lines to explain what that section does.
- Never restate what the code already says — explain the why or the what-it-is, not the how.

## Testing

- Tests live next to the module they test, not in a separate mirrored tree.
- Favor small, fast unit tests over end-to-end tests during early development of an app.

## Commits

- Commit messages explain *why*, not what (the diff already shows what).

## Per-app conventions

See `<app>/CLAUDE.md` for conventions specific to that app's domain (e.g. layering rules, ML-specific constraints, agent-design rules).
