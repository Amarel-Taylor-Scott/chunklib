"""Token-aware chunker for arbitrary prose.

Splits text into natural units (paragraphs, sentences, or lines), greedily
packs consecutive units up to a token budget, hard-splits any single unit that
busts the budget, and optionally re-includes trailing context as overlap.
"""

from __future__ import annotations

from typing import List

from .core import (
    Chunk,
    Counter,
    estimate_tokens,
    _pack,
    _split_units,
    _split_words,
    _tail_by_tokens,
)

_JOINERS = {"paragraph": "\n\n", "sentence": " ", "line": "\n"}


def chunk_text(
    text: str,
    *,
    max_tokens: int = 512,
    overlap: int = 0,
    by: str = "paragraph",
    count: Counter = estimate_tokens,
) -> List[Chunk]:
    """Chunk prose to a token budget on natural boundaries.

    Args:
        text: the input string.
        max_tokens: target maximum tokens per chunk.
        overlap: approximate number of tokens of trailing context from the
            previous chunk to repeat at the start of the next.
        by: unit to split on — ``"paragraph"`` (blank-line separated),
            ``"sentence"`` (``. ! ?`` boundaries), or ``"line"``.
        count: a ``str -> int`` token counter (defaults to a len//4 estimate).

    Returns:
        A list of :class:`Chunk`. ``start``/``end`` are char offsets into the
        original text bracketing each chunk's primary units.
    """
    if by not in _JOINERS:
        raise ValueError("by must be 'paragraph', 'sentence', or 'line'")
    if not text or not text.strip():
        return []

    joiner = _JOINERS[by]
    units = _split_units(text, by)

    # Hard-split any unit that, on its own, exceeds the budget.
    expanded = []
    for utext, s, e in units:
        if count(utext) > max_tokens:
            expanded.extend(_split_words(utext, s, max_tokens, count))
        else:
            expanded.append((utext, s, e))

    groups = _pack(expanded, max_tokens, count, joiner)

    chunks: List[Chunk] = []
    for i, (body, start, end) in enumerate(groups):
        if overlap > 0 and i > 0:
            tail = _tail_by_tokens(groups[i - 1][0], overlap, count)
            ctext = tail + joiner + body if tail else body
        else:
            ctext = body
        chunks.append(Chunk(text=ctext, index=i, tokens=count(ctext), start=start, end=end))
    return chunks
