"""The ``chunklib`` command — chunk a file to JSONL.

    chunklib FILE [--mode text|code|markdown] [--max-tokens N] [--overlap N]
                  [--by paragraph|sentence|line] [--lang python] [-o out.jsonl]

Writes one JSON object per chunk (text, index, tokens, start, end) to ``-o`` or
stdout, and a one-line summary (chunk count, average tokens) to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from .code import chunk_code
from .markdown import chunk_markdown
from .text import chunk_text


def _infer_mode(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".py":
        return "code"
    if ext in (".md", ".markdown"):
        return "markdown"
    return "text"


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="chunklib",
        description="Token-aware chunker for text and code; emits JSONL chunks.",
    )
    p.add_argument("file", help="input file to chunk")
    p.add_argument(
        "--mode",
        choices=["text", "code", "markdown"],
        default=None,
        help="chunker to use (default: inferred from file extension)",
    )
    p.add_argument("--max-tokens", type=int, default=512, help="max tokens per chunk")
    p.add_argument("--overlap", type=int, default=0, help="overlap tokens (text mode)")
    p.add_argument(
        "--by",
        choices=["paragraph", "sentence", "line"],
        default="paragraph",
        help="split unit for text mode",
    )
    p.add_argument("--lang", default="python", help="source language for code mode")
    p.add_argument("-o", "--out", default=None, help="output file (default: stdout)")
    args = p.parse_args(argv)

    try:
        with open(args.file, encoding="utf-8") as f:
            src = f.read()
    except OSError as exc:
        sys.stderr.write("chunklib: %s\n" % exc)
        return 2

    mode = args.mode or _infer_mode(args.file)
    if mode == "code":
        chunks = chunk_code(src, lang=args.lang, max_tokens=args.max_tokens)
    elif mode == "markdown":
        chunks = chunk_markdown(src, max_tokens=args.max_tokens)
    else:
        chunks = chunk_text(
            src, max_tokens=args.max_tokens, overlap=args.overlap, by=args.by
        )

    records = [
        json.dumps(
            {
                "text": c.text,
                "index": c.index,
                "tokens": c.tokens,
                "start": c.start,
                "end": c.end,
            },
            ensure_ascii=False,
        )
        for c in chunks
    ]
    out_text = "".join(line + "\n" for line in records)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(out_text)
    else:
        sys.stdout.write(out_text)

    n = len(chunks)
    avg = (sum(c.tokens for c in chunks) / n) if n else 0.0
    sys.stderr.write("%d chunks, avg %.1f tokens\n" % (n, avg))
    return 0
