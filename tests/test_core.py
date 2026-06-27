"""Offline tests for chunklib — deterministic, stdlib only, no network."""

import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunklib import (  # noqa: E402
    Chunk,
    chunk_code,
    chunk_markdown,
    chunk_text,
    estimate_tokens,
)


def test_text_packs_then_splits():
    paras = ["para one here", "para two here", "para three here"]
    text = "\n\n".join(paras)

    # Generous budget: all three paragraphs pack into a single chunk.
    big = chunk_text(text, max_tokens=100)
    assert len(big) == 1
    for p in paras:
        assert p in big[0].text
    assert big[0].start == 0
    assert big[0].end == len(text)

    # Tight budget: each paragraph splits into its own chunk.
    small = chunk_text(text, max_tokens=3)
    assert len(small) == 3
    assert small[0].text == "para one here"
    assert [c.index for c in small] == [0, 1, 2]


def test_long_paragraph_is_hard_split_by_words():
    text = " ".join(["word"] * 50)  # one over-long paragraph
    chunks = chunk_text(text, max_tokens=5)
    assert len(chunks) > 1
    for c in chunks:
        assert c.tokens <= 5
    # No words lost or reordered.
    assert " ".join(c.text for c in chunks).split() == ["word"] * 50


def test_overlap_shares_text_between_chunks():
    paras = ["aaaa bbbb cccc", "dddd eeee ffff", "gggg hhhh iiii"]
    text = "\n\n".join(paras)
    chunks = chunk_text(text, max_tokens=3, overlap=2)
    assert len(chunks) == 3
    tail = "bbbb cccc"
    assert chunks[0].text.endswith(tail)
    assert chunks[1].text.startswith(tail)
    assert tail in chunks[1].text


def test_sentence_mode_splits_on_boundaries():
    text = "First sentence. Second sentence! Third sentence?"
    chunks = chunk_text(text, by="sentence", max_tokens=4)
    assert len(chunks) == 3
    assert chunks[0].text == "First sentence."
    assert chunks[1].text == "Second sentence!"
    assert chunks[2].text == "Third sentence?"


def test_code_keeps_function_and_class_bodies_whole():
    src = (
        "import os\n"
        "\n"
        "\n"
        "def alpha(x):\n"
        "    y = x + 1\n"
        "    return y * 2\n"
        "\n"
        "\n"
        "def beta(n):\n"
        "    total = 0\n"
        "    for i in range(n):\n"
        "        total += i\n"
        "    return total\n"
        "\n"
        "\n"
        "class Gamma:\n"
        "    def __init__(self, v):\n"
        "        self.v = v\n"
        "\n"
        "    def doubled(self):\n"
        "        return self.v * 2\n"
    )
    chunks = chunk_code(src, max_tokens=30)
    assert len(chunks) >= 2

    # Chunks tile the original source exactly, with no overlap or loss.
    assert "".join(c.text for c in chunks) == src

    # A known function body lives fully inside one chunk, never split.
    beta = (
        "def beta(n):\n"
        "    total = 0\n"
        "    for i in range(n):\n"
        "        total += i\n"
        "    return total"
    )
    assert any(beta in c.text for c in chunks)

    # The class (with both methods) is kept whole in a single chunk.
    assert any(
        "class Gamma:" in c.text and "def doubled(self):" in c.text for c in chunks
    )

    # Every chunk is valid, contiguous, parseable source on its own.
    for c in chunks:
        ast.parse(c.text)


def test_unparseable_code_falls_back_to_line_windows():
    src = "def broken(:\n    pass\nx = 1\n"  # not valid Python
    chunks = chunk_code(src, max_tokens=2)
    assert len(chunks) >= 1
    assert "".join(c.text for c in chunks) == src


def test_tiny_input_yields_one_chunk():
    chunks = chunk_text("hello world")
    assert len(chunks) == 1
    assert chunks[0].index == 0
    assert chunks[0].text == "hello world"
    assert chunks[0].start == 0
    assert chunks[0].end == len("hello world")

    code = chunk_code("x = 1\n")
    assert len(code) == 1
    assert code[0].text == "x = 1\n"


def test_markdown_starts_chunks_at_headings():
    md = "# Title\n\nIntro paragraph here.\n\n## Section\n\nBody of section here.\n"
    chunks = chunk_markdown(md, max_tokens=8)
    assert len(chunks) == 2
    assert chunks[0].text.startswith("# Title")
    assert "Intro paragraph here." in chunks[0].text
    assert chunks[1].text.startswith("## Section")
    assert "Body of section here." in chunks[1].text


def test_token_counts_populated_and_custom_counter_honored():
    # Default counter populates Chunk.tokens.
    chunks = chunk_text("hello world")
    assert isinstance(chunks[0], Chunk)
    assert chunks[0].tokens == estimate_tokens("hello world")

    # A custom counter (words, not chars) changes how packing happens.
    def words(s):
        return max(1, len(s.split()))

    out = chunk_text("one two three four five six", by="line", max_tokens=3, count=words)
    assert len(out) == 2
    assert out[0].text == "one two three"
    assert out[0].tokens == 3
    assert all(c.tokens <= 3 for c in out)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
