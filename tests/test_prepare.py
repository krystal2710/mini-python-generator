"""Unit tests for Step 1 dataset preparation (`prepare.py`)."""

from pathlib import Path

from prepare import (
    build_char_vocab,
    build_corpus,
    is_clean_python,
    normalize_source,
    should_skip,
)


def test_should_skip_excludes_tests_tables_and_gui() -> None:
    assert should_skip(Path("encodings/utf_8.py"))
    assert should_skip(Path("test/test_json.py"))
    assert should_skip(Path("tkinter/__init__.py"))
    assert should_skip(Path("html/entities.py"))
    assert should_skip(Path("locale.py"))
    assert not should_skip(Path("json/decoder.py"))
    assert not should_skip(Path("pathlib.py"))


def test_normalize_source_expands_tabs_and_strips_trailing_whitespace() -> None:
    raw = "def add(a, b):   \r\n\treturn a + b  \r\n\x0c"
    assert normalize_source(raw) == "def add(a, b):\n    return a + b\n"


def test_is_clean_python_filters_invalid_and_non_code_files() -> None:
    assert is_clean_python("def greet(name):\n    return f'hi {name}'\n")
    assert is_clean_python("class Box:\n    pass\n")
    assert not is_clean_python("X = 1\nY = 2\n")  # constants only, no def/class
    assert not is_clean_python("def broken(:\n    pass\n")  # syntax error
    assert not is_clean_python("def hi():\n    return 'café'\n")  # non-ASCII


def test_build_corpus_is_deterministic_and_respects_max_mb() -> None:
    files = [
        ("a.py", "def a():\n    return 1\n" * 50),
        ("b.py", "def b():\n    return 2\n" * 50),
        ("c.py", "def c():\n    return 3\n" * 50),
    ]
    corpus1, count1 = build_corpus(files, seed=1337)
    corpus2, count2 = build_corpus(files, seed=1337)
    assert corpus1 == corpus2
    assert count1 == count2 == 3
    assert "# === FILE: a.py ===" in corpus1

    capped_corpus, capped_count = build_corpus(files, seed=1337, max_mb=0.0015)
    assert capped_count == 1
    assert len(capped_corpus) > 0


def test_char_vocab_round_trip() -> None:
    sample = "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"
    stoi, itos = build_char_vocab(sample)
    encoded = [stoi[ch] for ch in sample]
    decoded = "".join(itos[i] for i in encoded)
    assert decoded == sample
