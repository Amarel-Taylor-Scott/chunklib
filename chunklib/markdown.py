"""Heading-aware chunker for Markdown.

Sections start at ATX headings (``#`` .. ``######``); the heading line stays
attached to its body. Small consecutive sections pack together up to the
budget; a section bigger than the budget is split by paragraph. Deliberately
lighter than a full document pipeline.
"""

from __future__ import annotations

import re
from typing import List

from .core import (
    Chunk,
    Counter,
    Span,
    estimate_tokens,
    _pack,
    _split_units,
    _split_words,
    _to_chunks,
)

# ATX heading: up to 3 leading spaces, 1-6 '#', then whitespace or end of line.
_HEADING = re.compile(r" {0,3}#{1,6}(?:\s|$)")


def chunk_markdown(
    md: str,
    *,
    max_tokens: int = 512,
    count: Counter = estimate_tokens,
) -> List[Chunk]:
    """Chunk Markdown into heading-anchored sections packed to a token budget.

    Args:
        md: the Markdown source.
        max_tokens: target maximum tokens per chunk.
        count: a ``str -> int`` token counter.

    Returns:
        A list of :class:`Chunk` with char offsets into the original text.
    """
    if not md or not md.strip():
        return []

    lines = md.splitlines(keepends=True)
    off = [0]
    for ln in lines:
        off.append(off[-1] + len(ln))

    # Section boundaries: every heading line, plus 0 if there's a preamble.
    starts = [i for i, ln in enumerate(lines) if _HEADING.match(ln)]
    bounds = sorted(set(([0] if (not starts or starts[0] != 0) else []) + starts))

    sections: List[Span] = []
    for j, s in enumerate(bounds):
        e = bounds[j + 1] if j + 1 < len(bounds) else len(lines)
        cs, ce = off[s], off[e]
        if md[cs:ce].strip():
            sections.append((md[cs:ce], cs, ce))

    groups: List[Span] = []
    pending: List[Span] = []

    def flush_pending() -> None:
        if pending:
            groups.extend(_pack(pending, max_tokens, count, joiner=""))
            pending.clear()

    for text, cs, ce in sections:
        if count(text) <= max_tokens:
            pending.append((text, cs, ce))
            continue
        # Oversized section: emit accumulated small sections first, then split
        # this one by paragraph (offsets relative to the section's start).
        flush_pending()
        punits: List[Span] = []
        for ptext, ps, pe in _split_units(text, "paragraph"):
            if count(ptext) > max_tokens:
                punits.extend(_split_words(ptext, cs + ps, max_tokens, count))
            else:
                punits.append((ptext, cs + ps, cs + pe))
        groups.extend(_pack(punits, max_tokens, count, joiner="\n\n"))

    flush_pending()
    return _to_chunks(groups, count)
