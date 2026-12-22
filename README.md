# mini-python-generator

An educational, character-level GPT Python code generator built from scratch in PyTorch, closely following Andrej Karpathy's [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY) (`ng-video-lecture/gpt.py`).

Instead of Tiny Shakespeare (`input.txt`), this project trains on clean, AST-verified source files from Python's own Standard Library (`data/code.txt`) so you can watch a minimal decoder-only Transformer progress from character gibberish to indented Python functions.

## Tech Stack

- **Python 3.12** (pinned via `.python-version`)
- **[`uv`](https://docs.astral.sh/uv/)** for environment and dependency management (`pyproject.toml` + `uv.lock`)
- **PyTorch 2.x** (`torch`) for the Transformer implementation
- **[`ruff`](https://docs.astral.sh/ruff/)** for linting and formatting
- **[`pytest`](https://docs.pytest.org/)** for unit tests

## Quickstart

### 1. Install `uv` (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Sync the Python environment

```bash
uv sync
```

### 3. Step 1 — Prepare the Python dataset (`data/code.txt`)

```bash
uv run python prepare.py
```

This scans your local Python standard library, filters out tests, GUI demos, and giant lookup tables, verifies every module with `ast.parse()`, and writes a deterministically shuffled pure-ASCII corpus to `data/code.txt` (~7 MB, 96 unique ASCII characters).

You can also cap the corpus size for quicker laptop experiments:

```bash
uv run python prepare.py --max-mb 2.0
```

## Development Checks

```bash
# Lint & format check
uv run ruff check .
uv run ruff format --check .

# Run unit tests
uv run pytest
```

## Learning Roadmap (Mapped to Karpathy's Video)

- [x] **Step 1 (`prepare.py`)**: Build & inspect `data/code.txt`, character tokenizer (`stoi`/`itos`), and 90/10 train/val stats
- [ ] **Step 2 (`bigram.py`)**: Simplest bigram baseline (`00:22:11`–`00:38:00`)
- [ ] **Step 3 (`gpt.py`)**: Self-attention `Head`, `MultiHeadAttention`, `FeedFoward`, `Block`, `LayerNorm`, residuals, dropout, and checkpoint saving (`00:42:13`–`01:37:49`)
- [ ] **Step 4 (`generate.py`)**: Interactive prompted Python generation with temperature, top-k sampling, and `ast.parse()` syntax-validity evaluation