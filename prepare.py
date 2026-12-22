"""Step 1: Prepare a clean Python Standard Library corpus (`data/code.txt`).

Closely mirrors the data exploration & character-tokenizer setup from
Andrej Karpathy's "Let's build GPT: from scratch, in code, spelled out"
(00:07:52 - 00:14:27), replacing Tiny Shakespeare (`input.txt`) with
clean, AST-verified Python standard library source files.

Usage:
    uv run python prepare.py
    uv run python prepare.py --max-mb 3.0   # optional size cap
"""

import argparse
import ast
import math
import os
import random
from pathlib import Path

# Directories in Python's stdlib that contain tests, giant encoding lookup
# tables, GUI demos, or third-party packages rather than clean core Python.
SKIP_DIRS = {
    "test",
    "tests",
    "encodings",
    "pydoc_data",
    "idlelib",
    "tkinter",
    "turtledemo",
    "site-packages",
    "dist-packages",
    "ensurepip",
    "venv",
    "lib2to3",
    "__pycache__",
}

# Individual files that are mostly massive lookup tables or novelty Easter eggs.
SKIP_FILES = {
    "turtle.py",
    "locale.py",
    "entities.py",
    "stringprep.py",
    "antigravity.py",
    "this.py",
}

ALLOWED_CHARS = set("\n" + "".join(chr(c) for c in range(32, 127)))


def should_skip(rel_path: Path) -> bool:
    """Return True if a stdlib relative path should be excluded from the corpus."""
    for part in rel_path.parts:
        if (
            part in SKIP_DIRS
            or part.startswith("test")
            or part.startswith("_test")
            or part.startswith("config-")
            or part.startswith("_sysconfigdata")
        ):
            return True
    return rel_path.name in SKIP_FILES


def normalize_source(raw: str) -> str:
    """Normalize line endings, expand tabs to 4 spaces, and strip trailing spaces."""
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\t", "    ").replace("\x0c", "")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip() + "\n"


def is_clean_python(text: str) -> bool:
    """Keep only pure-ASCII, syntactically valid Python with real defs/classes."""
    if not text or not set(text).issubset(ALLOWED_CHARS):
        return False
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for node in tree.body
    )


def collect_stdlib_files(stdlib_dir: Path) -> list[tuple[str, str]]:
    """Scan Python's stdlib and return clean (relative_path, source_code) pairs."""
    collected: list[tuple[str, str]] = []
    for path in sorted(stdlib_dir.rglob("*.py")):
        rel = path.relative_to(stdlib_dir)
        if should_skip(rel):
            continue
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        cleaned = normalize_source(raw)
        if is_clean_python(cleaned):
            collected.append((rel.as_posix(), cleaned))
    return collected


def build_corpus(
    files: list[tuple[str, str]],
    seed: int = 1337,
    max_mb: float | None = None,
) -> tuple[str, int]:
    """Shuffle files deterministically and join them with clear file headers."""
    rng = random.Random(seed)
    shuffled = list(files)
    rng.shuffle(shuffled)

    max_bytes = int(max_mb * 1_000_000) if max_mb is not None else None
    chunks: list[str] = []
    total_len = 0

    for rel_path, source in shuffled:
        block = f"# === FILE: {rel_path} ===\n{source}\n"
        if max_bytes is not None and total_len + len(block) > max_bytes and chunks:
            break
        chunks.append(block)
        total_len += len(block)

    return "".join(chunks), len(chunks)


def build_char_vocab(text: str) -> tuple[dict[str, int], dict[int, str]]:
    """Create character-level string-to-int (stoi) and int-to-string (itos) maps."""
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return stoi, itos


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build data/code.txt from Python's local standard library."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/code.txt"),
        help="Output path for the combined training text file (default: data/code.txt)",
    )
    parser.add_argument(
        "--max-mb",
        type=float,
        default=None,
        help="Optional cap on output file size in MB (default: keep all clean stdlib files)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="Random seed for shuffling files before concatenation (default: 1337)",
    )
    args = parser.parse_args()

    stdlib_dir = Path(os.path.dirname(os.__file__))
    print(f"Scanning Python stdlib at: {stdlib_dir}")

    files = collect_stdlib_files(stdlib_dir)
    corpus, num_files = build_corpus(files, seed=args.seed, max_mb=args.max_mb)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(corpus, encoding="utf-8")

    # --- Character-level tokenizer inspection (matches Karpathy 00:09:28) ---
    stoi, itos = build_char_vocab(corpus)
    vocab_size = len(stoi)

    def encode(s: str) -> list[int]:
        return [stoi[c] for c in s]

    def decode(ids: list[int]) -> str:
        return "".join(itos[i] for i in ids)

    sample = "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
    assert decode(encode(sample)) == sample, "Tokenizer round-trip failed!"

    n_train = int(0.9 * len(corpus))
    n_val = len(corpus) - n_train

    print("\n--- Dataset Summary ---")
    print(f"Output file     : {args.out}")
    print(f"Files included  : {num_files} / {len(files)} clean stdlib modules")
    print(f"Total characters: {len(corpus):,} ({len(corpus) / 1e6:.2f} MB)")
    print(f"Train / Val (90/10): {n_train:,} / {n_val:,} chars")
    print(f"Vocab size      : {vocab_size} unique characters")
    print(f"Expected step-0 loss (-ln(1/V)): {math.log(vocab_size):.4f}")
    print(f"Round-trip check: PASSED ({len(sample)} chars -> {len(encode(sample))} tokens)")

    print("\n--- First 400 characters of data/code.txt ---")
    print(corpus[:400])


if __name__ == "__main__":
    main()
