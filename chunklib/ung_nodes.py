"""UNG node adapters for chunklib — pure, JSON-in/JSON-out wrappers.

Each function wraps a documented chunklib API with JSON-serializable inputs
and outputs only (dict/list/str/int/float/bool/None); Chunk dataclasses
become dicts. The pluggable ``count`` callable is not exposed (callables are
not JSON): every node uses the library's default ``estimate_tokens`` counter.
Single-output nodes return the output value directly. No I/O, no network,
no filesystem access.
"""

from __future__ import annotations

from dataclasses import asdict

from .code import chunk_code as _chunk_code
from .core import estimate_tokens as _estimate_tokens
from .markdown import chunk_markdown as _chunk_markdown
from .text import chunk_text as _chunk_text


def chunk_text(text: str, max_tokens: int = 512, overlap: int = 0,
               by: str = "paragraph") -> list:
    """Chunk prose on natural boundaries to a token budget, with overlap."""
    return [asdict(c) for c in
            _chunk_text(text, max_tokens=max_tokens, overlap=overlap, by=by)]


def chunk_code(src: str, lang: str = "python", max_tokens: int = 512) -> list:
    """Chunk source code at structural boundaries (AST-aware for Python)."""
    return [asdict(c) for c in _chunk_code(src, lang=lang, max_tokens=max_tokens)]


def chunk_markdown(md: str, max_tokens: int = 512) -> list:
    """Chunk Markdown into heading-anchored sections packed to a budget."""
    return [asdict(c) for c in _chunk_markdown(md, max_tokens=max_tokens)]


def estimate_tokens(text: str) -> int:
    """Estimate the token count of a text (~4 characters per token)."""
    return _estimate_tokens(text)


_TAGS = ["license.mit", "runtime.python", "dependency-free"]

_CHUNKS_OUT = [{"name": "chunks", "type_id": "amarel.types.chunks",
                "description": "Each chunk as {text, index, tokens, start, end}; "
                               "start/end are char offsets into the input."}]


def _node(fn, action, summary, inputs, outputs, parameters):
    return {
        "fn": fn,
        "id": "amarel.chunklib." + action,
        "capabilities": ["text.chunk"] if outputs is _CHUNKS_OUT else ["text.count-tokens"],
        "summary": summary,
        "inputs": inputs,
        "outputs": outputs,
        "parameters": parameters,
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": _TAGS,
    }


NODES = [
    _node(chunk_text, "chunk-text",
          "Chunk prose to a token budget on paragraph, sentence, or line "
          "boundaries, optionally repeating trailing overlap context.",
          [{"name": "text", "type_id": "amarel.types.text",
            "description": "The prose to chunk."}],
          _CHUNKS_OUT,
          [{"name": "max_tokens", "value_type": "integer", "default": 512,
            "required": False},
           {"name": "overlap", "value_type": "integer", "default": 0,
            "required": False},
           {"name": "by", "value_type": "string", "default": "paragraph",
            "required": False, "choices": ["paragraph", "sentence", "line"]}]),
    _node(chunk_code, "chunk-code",
          "Chunk source code to a token budget; Python splits only at "
          "top-level def/class boundaries so bodies stay whole.",
          [{"name": "src", "type_id": "amarel.types.text",
            "description": "The source code to chunk."}],
          _CHUNKS_OUT,
          [{"name": "lang", "value_type": "string", "default": "python",
            "required": False},
           {"name": "max_tokens", "value_type": "integer", "default": 512,
            "required": False}]),
    _node(chunk_markdown, "chunk-markdown",
          "Chunk Markdown into heading-anchored sections packed to a token "
          "budget, keeping each heading with its body.",
          [{"name": "md", "type_id": "amarel.types.text",
            "description": "The Markdown to chunk."}],
          _CHUNKS_OUT,
          [{"name": "max_tokens", "value_type": "integer", "default": 512,
            "required": False}]),
    _node(estimate_tokens, "estimate-tokens",
          "Estimate a text's token count with the cheap ~4-chars-per-token "
          "approximation used for budgeting.",
          [{"name": "text", "type_id": "amarel.types.text",
            "description": "The text to measure."}],
          [{"name": "tokens", "type_id": "amarel.types.number",
            "description": "The estimated token count (>= 1 for non-empty)."}],
          []),
]
