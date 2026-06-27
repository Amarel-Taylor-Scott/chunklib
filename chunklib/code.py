"""Token-aware chunker for source code.

For Python it parses with :mod:`ast` and splits only at top-level boundaries:
each top-level ``def``/``class`` is kept whole, small consecutive statements
are grouped up to the budget, and a body bigger than the budget is emitted as
its own oversized — but still valid and contiguous — chunk. For any other
language (or unparseable Python) it falls back to a line-window packer.
"""

from __future__ import annotations

import ast
from typing import List

from .core import Chunk, Counter, Span, estimate_tokens, _pack, _to_chunks


def _line_offsets(src: str):
    """Return (lines, offsets) where offsets[i] is the char start of line i
    (0-based) and offsets[len(lines)] == len(src)."""
    lines = src.splitlines(keepends=True)
    off = [0]
    for ln in lines:
        off.append(off[-1] + len(ln))
    return lines, off


def _chunk_lines(src: str, *, max_tokens: int, count: Counter) -> List[Chunk]:
    """Fallback: pack whole lines up to the budget, preserving offsets."""
    lines, off = _line_offsets(src)
    if not src:
        return []
    units: List[Span] = [
        (src[off[i] : off[i + 1]], off[i], off[i + 1]) for i in range(len(lines))
    ]
    groups = _pack(units, max_tokens, count, joiner="")
    return _to_chunks(groups, count)


def chunk_code(
    src: str,
    *,
    lang: str = "python",
    max_tokens: int = 512,
    count: Counter = estimate_tokens,
) -> List[Chunk]:
    """Chunk source code at structural boundaries.

    Args:
        src: the source text.
        lang: ``"python"`` enables AST-aware splitting; anything else falls
            back to a line-window packer.
        max_tokens: target maximum tokens per chunk.
        count: a ``str -> int`` token counter.

    Returns:
        A list of :class:`Chunk`. Each ``text`` is a contiguous span of source;
        for Python, function/class bodies are never split mid-body.
    """
    if not src:
        return []

    if lang != "python":
        return _chunk_lines(src, max_tokens=max_tokens, count=count)

    try:
        tree = ast.parse(src)
    except SyntaxError:
        return _chunk_lines(src, max_tokens=max_tokens, count=count)

    nodes = list(tree.body)
    if not nodes:
        # Only comments / blank lines — keep them via the line packer.
        return _chunk_lines(src, max_tokens=max_tokens, count=count)

    lines, off = _line_offsets(src)

    # Build one contiguous unit per top-level node. Each unit starts right
    # after the previous node ends (so leading comments/decorators/blank lines
    # ride along with the node they precede); the last unit runs to EOF.
    units: List[Span] = []
    prev_end = 0  # 1-based line number of the last consumed line
    for i, node in enumerate(nodes):
        seg_start = prev_end + 1 if prev_end else 1
        seg_end = len(lines) if i == len(nodes) - 1 else node.end_lineno
        cs, ce = off[seg_start - 1], off[seg_end]
        units.append((src[cs:ce], cs, ce))
        prev_end = node.end_lineno

    groups = _pack(units, max_tokens, count, joiner="")
    return _to_chunks(groups, count)
