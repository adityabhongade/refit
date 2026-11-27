# Refit

Refit is an agentic codebase modernizer and optimizer. It indexes repositories into syntax-aware symbol graphs, retrieves versioned migration guidance via hybrid RAG, applies deterministic codemods or LLM patches on isolated git branches, and keeps only changes that pass sandboxed verification and benchmarks.

## What It Does

- **Multi-stack static analysis & indexing:** Supports **Python**, **JavaScript / TypeScript / React / MERN**, and **Rust** via `tree-sitter` ASTs and modular language adapters (`LanguageAdapter`).
- **Hybrid RAG with citations:** Combines Okapi BM25 and ChromaDB vector search with Reciprocal Rank Fusion (RRF), version pre-filtering, optional cross-encoder reranking, and strict citation checks.
- **Deterministic-first transformations:** Runs `LibCST` and AST codemods before invoking an LLM, with bounded retries, response caching, and secret scanning.
- **Sandboxed verification & benchmarking:** Executes tests, linters, and repeated `cProfile`/timing benchmarks inside network-disabled, read-only, non-root Docker containers, accepting optimizations only when outputs match and median speedup exceeds 10% above measurement noise.
- **Isolated git workflow & review UI:** Commits accepted patches onto a `refit/<run-id>` worktree branch without modifying `main`, generates Markdown/JSON reports, and provides a FastAPI review dashboard.

## Architecture

```text
repo ──> Indexer ──> Analyzer ──> Planner ──> [human approval]
            │                                       │
      code + docs index <── Retriever <──── Transformer <──┐
                                                    │      │ retry (max 3)
                                                 Verifier ─┘
                                                    │
                                          Reviewer ──> branch + report
```

| Component | Responsibility |
|---|---|
| `indexing/` | `tree-sitter` syntax chunking, static import/call dependency graph, incremental `content_hash` store |
| `rag/` | Separate code and docs collections, version-filtered BM25 + vector RRF, citation validation |
| `analysis/` | Static AST/Ruff checks (Python, JS/TS/React, Rust) and sandboxed `cProfile` hotspot detection |
| `transforms/` | `LibCST`/AST codemods, LLM patch fallback, and path-scope/protected-file guard |
| `sandbox/` | Hardened Docker runner (`--network none`, `--read-only`, `--cap-drop ALL`, non-root, resource/time limits) |
| `verification/` | Baseline vs. candidate test/flakiness checks, repeated benchmarks, `git worktree` commits |
| `agents/` | LangGraph `StateGraph` with checkpoint/resume, `interrupt` approval gate, and token/cost/attempt budgets |
| `ui/` & `report/` | FastAPI dashboard (diff/citation inspector, per-task approvals, inline SVG charts) and run reports |

## Quickstart

```bash
uv sync
cp .env.example .env              # set REFIT_LLM_API_KEY or OPENAI_API_KEY

# Run against a local repository
uv run refit index     ./target-repo
uv run refit analyze   ./target-repo
uv run refit plan      ./target-repo --python 3.13
uv run refit apply     ./target-repo --plan .refit/plan.json
uv run refit report    ./target-repo
uv run refit dashboard ./target-repo

# Clone, analyze, optimize (deterministic codemods), verify, and report on a GitHub repo
uv run refit optimize  https://github.com/<owner>/<repo>
```

Supports any OpenAI-compatible API (`OPENAI_API_KEY`, NVIDIA NIM, OpenRouter, Groq, or local `/v1` servers such as Ollama).

## Benchmarks & Results

Evaluated across offline unit/eval suites (`Recall@5 = 1.00` on 32 labeled migration queries) and real public repositories:

| Repository | Stack | Files | Findings | Deterministic Fixes Committed |
|---|---|---|---|---|
| `MERN-Stack-Ecommerce-App` | JS / Express / MongoDB | 96 | 154 | 29 (CJS → ESM) |
| `lexilux` | Python (LLM client) | 109 | 208 | 1 (1 protected path rejected) |
| `hyperfine` | Rust | 53 | 99 | 0 (requires LLM pass) |
| `Next-js-Boilerplate` | TypeScript / Next.js | 62 | 9 | 0 (requires LLM pass) |
| `adityabhongade.github.io` | HTML / JS | 1 | 1 | 1 UI/a11y/perf pass (`478.5ms → 388.7ms` Chrome load) |

![Combined Benchmark Report](docs/benchmarks/combined_refit_report.png)

### Latency & Real-Repo Plots

![Before vs After Latency](docs/benchmarks/mpl_latency_before_after.png)

![Real Repositories Findings vs Committed Patches](docs/benchmarks/mpl_real_repos.png)

![adityabhongade.github.io Headless Chrome Latency](docs/benchmarks/adityabhongade_latency.svg)

Full plot index: [docs/benchmarks/README.md](docs/benchmarks/README.md).

## Tech Stack

- **Core:** Python 3.12+, `uv`, Pydantic v2, Typer, FastAPI
- **Orchestration & Parsing:** LangGraph, `tree-sitter` (Python, JS/TS/TSX, Rust), LibCST, Ruff
- **Retrieval:** ChromaDB, Okapi BM25, NVIDIA NIM Embed/Rerank Models
- **Isolation & Quality:** Docker, `mypy --strict`, `ruff`, `pytest` (unit, Docker integration, live LLM markers)

## Skills Employed

Generative AI, Agents, RAG (Embedding and Retrieval)

## Models Used

| Role | Default Model | Interface / Notes |
|---|---|---|
| Planning, Patching & Review | `nvidia/nemotron-3.5-bolt-e4b` | `OpenAICompatibleProvider` (works with any OpenAI-style `/v1/chat/completions` endpoint) |
| Embeddings | `nvidia/nemotron-3.5-embed-8b` | `NvidiaNimEmbedder` (`passage`/`query`), `OpenAICompatibleEmbedder`, or offline `HashingEmbedder` |
| Reranking | `nvidia/nemotron-3.5-rerank-8b` | `NvidiaNimReranker` (cross-encoder logit reranking) |

All model names are configurable via `.env` (`REFIT_LLM_MODEL`, `REFIT_EMBEDDING_MODEL`, `REFIT_RERANK_MODEL`) or `OPENAI_MODEL`.

## Running Tests

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest                     # offline unit tests
uv run pytest -m integration      # Docker sandbox tests (py312, node22, rust1)
```

## License

[MIT](LICENSE)
