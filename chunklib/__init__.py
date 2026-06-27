"""chunklib — a general, token-aware chunker for arbitrary text and code.

Stdlib only. Splits on natural boundaries (paragraphs/sentences/lines for prose,
top-level defs/classes for Python, headings for Markdown), greedily packs to a
token budget, and supports overlap. Token counting is a pluggable callable
(``count=...``) that defaults to a len//4 estimate — pass a real tokenizer to
match your model exactly.

    from chunklib import chunk_text, chunk_code, chunk_markdown
"""

from __future__ import annotations

from .core import Chunk, estimate_tokens
from .text import chunk_text
from .code import chunk_code
from .markdown import chunk_markdown

__all__ = [
    "Chunk",
    "estimate_tokens",
    "chunk_text",
    "chunk_code",
    "chunk_markdown",
]
__version__ = "0.1.0"
