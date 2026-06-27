# chunklib

> The chunker your RAG pipeline actually needs — **token-aware, stdlib only.**
> Splits text and code on **natural boundaries** (paragraphs, sentences,
> top-level `def`/`class`, Markdown headings), greedily **packs to a token
> budget**, supports **overlap**, and never splits a function body in half.

```python
from chunklib import chunk_text, chunk_code

for c in chunk_text(long_doc, max_tokens=256, overlap=32):
    print(c.index, c.tokens, repr(c.text[:40]))

for c in chunk_code(open("module.py").read(), max_tokens=400):
    embed(c.text)          # each chunk is whole, valid, contiguous source
```

No dependencies. No model call. Just the reusable splitting primitive — distinct
from a doc-website pipeline (it doesn't crawl) and from a chunk *ranker* (it
doesn't score). It cuts the text; you embed it.

## Why

`text.split()` and naive fixed-window slicing wreck retrieval: they cut
sentences in half, blow past your embedding model's context window, and split a
Python function across two chunks so neither one means anything. `chunklib`:

- splits on **natural units** first, then packs whole units up to your budget;
- measures the budget in **tokens**, via a counter you can swap for the real one;
- keeps **code structure intact** — top-level defs/classes stay whole;
- adds **overlap** so retrieval doesn't miss context that straddles a boundary.

## API

```python
from chunklib import chunk_text, chunk_code, chunk_markdown, Chunk, estimate_tokens

chunk_text(text, *, max_tokens=512, overlap=0, by="paragraph", count=estimate_tokens)
chunk_code(src,  *, lang="python", max_tokens=512, count=estimate_tokens)
chunk_markdown(md, *, max_tokens=512, count=estimate_tokens)
```

Every chunker returns a list of `Chunk(text, index, tokens, start, end)`, where
`start`/`end` are character offsets into the original input.

- **`chunk_text`** — `by` is `"paragraph"` (blank-line separated), `"sentence"`
  (`. ! ?` boundaries), or `"line"`. Units pack greedily; a single unit over the
  budget is hard-split by words; `overlap` repeats ~N trailing tokens at the
  start of the next chunk.
- **`chunk_code`** — for `lang="python"`, splits only at top-level boundaries:
  each `def`/`class` is kept whole, small statements are grouped up to the
  budget, and an oversized body becomes its own (still valid) chunk. Other
  languages fall back to a line-window packer.
- **`chunk_markdown`** — starts a new section at each ATX heading, keeps the
  heading with its body, packs sections to the budget, and splits oversized
  sections by paragraph.

### Bring your own tokenizer

`count` is any `str -> int` callable. The default `estimate_tokens` is a cheap
`len // 4` approximation; for exact budgets, pass your model's tokenizer:

```python
import tiktoken
enc = tiktoken.encoding_for_model("gpt-4o")
chunks = chunk_text(doc, max_tokens=512, count=lambda s: len(enc.encode(s)))
```

## CLI

```bash
chunklib notes.txt --max-tokens 256 --overlap 32        # text -> JSONL on stdout
chunklib module.py -o chunks.jsonl                      # mode inferred from .py
chunklib README.md --mode markdown --max-tokens 400
```

Mode defaults from the extension (`.py` → code, `.md` → markdown, else text).
Each chunk is written as one JSON object per line (`text, index, tokens, start,
end`); a one-line summary (chunk count, average tokens) goes to stderr.

## Layout

```
chunklib/
  core.py       Chunk, estimate_tokens, the split/pack primitives
  text.py       chunk_text   — paragraph / sentence / line, with overlap
  code.py       chunk_code   — AST top-level boundaries (+ line fallback)
  markdown.py   chunk_markdown — heading-anchored sections
  cli.py        the `chunklib` command (JSONL out)
```

MIT. Stdlib only — no dependencies, no network, no API keys.
