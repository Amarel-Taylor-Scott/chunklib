"""chunklib core — the Chunk record, the default token counter, and the small
splitting/packing primitives shared by the text, code, and markdown chunkers.

Stdlib only. Token counting is a pluggable callable: every chunker takes
``count=estimate_tokens`` so you can swap in a real tokenizer
(e.g. ``tiktoken``) without changing anything else.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, List, Tuple

# A token counter: text -> number of tokens.
Counter = Callable[[str], int]

# (text, start_offset, end_offset) — a slice of the original string.
Span = Tuple[str, int, int]


@dataclass(frozen=True)
class Chunk:
    """One packed chunk of text.

    ``start``/``end`` are character offsets into the *original* input that
    bracket the chunk's primary content; ``text`` is the packed text that was
    emitted (which, with overlap, may carry extra leading context).
    """

    text: str
    index: int
    tokens: int
    start: int
    end: int


def estimate_tokens(s: str) -> int:
    """Cheap, dependency-free token estimate: ~4 characters per token.

    Always at least 1 for non-empty input so a unit never counts as free.
    """
    return max(1, len(s) // 4)


def _to_chunks(spans: List[Span], count: Counter) -> List[Chunk]:
    """Turn (text, start, end) triples into indexed, token-counted Chunks."""
    return [
        Chunk(text=t, index=i, tokens=count(t), start=s, end=e)
        for i, (t, s, e) in enumerate(spans)
    ]


def _gap_spans(text: str, sep: str) -> List[Tuple[int, int]]:
    """Char (start, end) ranges between matches of the separator regex."""
    spans: List[Tuple[int, int]] = []
    pos = 0
    for m in re.finditer(sep, text):
        if m.start() > pos:
            spans.append((pos, m.start()))
        pos = m.end()
    if pos < len(text):
        spans.append((pos, len(text)))
    return spans


def _trim_spans(spans: List[Tuple[int, int]], text: str) -> List[Span]:
    """Trim edge whitespace off each span, drop empties, keep true offsets."""
    out: List[Span] = []
    for s, e in spans:
        seg = text[s:e]
        lead = len(seg) - len(seg.lstrip())
        trail = len(seg) - len(seg.rstrip())
        ns, ne = s + lead, e - trail
        if ne > ns:
            out.append((text[ns:ne], ns, ne))
    return out


_SEPARATORS = {
    "paragraph": r"\n\s*\n",            # blank-line separated
    "line": r"\n",                      # one unit per line
    "sentence": r"(?<=[.!?])\s+",       # break after . ! ? + whitespace
}


def _split_units(text: str, by: str) -> List[Span]:
    """Split text into natural units (paragraph / sentence / line) with offsets."""
    if by not in _SEPARATORS:
        raise ValueError("by must be 'paragraph', 'sentence', or 'line'")
    return _trim_spans(_gap_spans(text, _SEPARATORS[by]), text)


def _split_words(text: str, base: int, max_tokens: int, count: Counter) -> List[Span]:
    """Hard-split an over-long unit into word groups that each fit the budget.

    Offsets are absolute (``base`` is the unit's start in the original string).
    A single word longer than the budget is emitted alone rather than dropped.
    """
    out: List[Span] = []
    words: List[str] = []
    start: int = -1
    end: int = -1
    for m in re.finditer(r"\S+", text):
        w = m.group()
        if words and count(" ".join(words + [w])) > max_tokens:
            out.append((" ".join(words), base + start, base + end))
            words, start = [], -1
        if start < 0:
            start = m.start()
        words.append(w)
        end = m.end()
    if words:
        out.append((" ".join(words), base + start, base + end))
    return out


def _join(group: List[Span], joiner: str) -> Span:
    """Collapse a packed group of units into one (text, start, end)."""
    return joiner.join(u[0] for u in group), group[0][1], group[-1][2]


def _pack(units: List[Span], max_tokens: int, count: Counter, joiner: str = "") -> List[Span]:
    """Greedily pack consecutive units until adding the next would exceed budget.

    A unit that alone exceeds the budget becomes its own (oversized) group; it
    is never split here — callers pre-split where splitting is allowed.
    """
    groups: List[Span] = []
    cur: List[Span] = []
    for u in units:
        if not cur:
            cur = [u]
            continue
        cand = joiner.join(x[0] for x in cur) + joiner + u[0]
        if count(cand) > max_tokens:
            groups.append(_join(cur, joiner))
            cur = [u]
        else:
            cur.append(u)
    if cur:
        groups.append(_join(cur, joiner))
    return groups


def _tail_by_tokens(text: str, overlap: int, count: Counter) -> str:
    """Trailing slice of ``text`` worth roughly ``overlap`` tokens (word-snapped)."""
    if overlap <= 0 or not text:
        return ""
    words = text.split()
    tail: List[str] = []
    for w in reversed(words):
        tail.insert(0, w)
        if count(" ".join(tail)) >= overlap:
            break
    return " ".join(tail)
