"""Structure-aware chunker over canonical markdown (M0).

Contract that the whole eval depends on:
- every chunk records exact character offsets (char_start, char_end) into its
  source markdown file such that md[char_start:char_end] == chunk["text"].
  Gold answers are char-offset spans in the same markdown, so gold->chunk
  mapping (>= 60% span coverage) stays valid under ANY future chunker change.
- tables are atomic: one markdown pipe-table == one chunk, never split.
- prose is packed to ~450 tokens with a ~60-token overlap tail that starts on
  a sentence boundary; sections (heading scopes) are never crossed.

Token counts use the committed bge-small-en-v1.5 tokenizer (the embedder that
lands in M2 has a 512-token window; 450-token chunks embed without truncation).
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MD_DIR = ROOT / "data" / "corpus_md"
CHUNKS_PATH = ROOT / "data" / "chunks.jsonl"
TOKENIZER_PATH = ROOT / "assets" / "tokenizer" / "tokenizer.json"

TARGET_TOKENS = 450
OVERLAP_TOKENS = 60
MIN_CHUNK_TOKENS = 50
CAPTION_MAX_TOKENS = 40

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'\d$])")
_NOISE_RE = re.compile(r"^<!--\s*image\s*-->$")


@dataclass
class Block:
    kind: str  # "heading" | "para" | "table" | "noise"
    level: int  # heading level, 0 otherwise
    start: int  # char offset in md
    end: int
    text: str


_tokenizer = None


def n_tokens(text: str) -> int:
    global _tokenizer
    if _tokenizer is None:
        from tokenizers import Tokenizer

        _tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    return len(_tokenizer.encode(text, add_special_tokens=False).ids)


def parse_blocks(md: str) -> list[Block]:
    """Split markdown into heading / table / paragraph blocks with offsets."""
    blocks: list[Block] = []
    pos = 0
    lines = md.split("\n")
    # offsets: line i starts at cumulative position
    cur: list[tuple[int, str]] = []  # (start_offset, line) buffer for para/table
    cur_kind: str | None = None

    def flush() -> None:
        nonlocal cur, cur_kind
        if not cur:
            return
        start = cur[0][0]
        text = "\n".join(line for _, line in cur)
        end = start + len(text)
        kind = cur_kind or "para"
        if all(_NOISE_RE.match(line) for _, line in cur):
            kind = "noise"
        blocks.append(Block(kind, 0, start, end, text))
        cur, cur_kind = [], None

    for line in lines:
        line_start = pos
        pos += len(line) + 1  # +1 for the split "\n"
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        m = _HEADING_RE.match(line)
        if m:
            flush()
            blocks.append(Block("heading", len(m.group(1)), line_start, line_start + len(line), line))
            continue
        is_table_line = stripped.startswith("|")
        if cur and ((cur_kind == "table") != is_table_line):
            flush()
        if not cur:
            cur_kind = "table" if is_table_line else "para"
        cur.append((line_start, line))
    flush()
    return blocks


def _sentence_starts(text: str, base: int) -> list[int]:
    """Char offsets (absolute) of sentence starts inside a paragraph block."""
    starts = [base]
    for m in _SENT_SPLIT_RE.finditer(text):
        starts.append(base + m.end())
    return starts


@dataclass
class _Piece:
    """A packable unit: a whole para block or a sentence run inside one."""
    start: int
    end: int
    tokens: int
    sent_starts: list[int]


def _pieces_from_para(b: Block) -> _Piece:
    return _Piece(b.start, b.end, n_tokens(b.text), _sentence_starts(b.text, b.start))


class Chunker:
    def __init__(self, md: str, doc: str):
        self.md = md
        self.doc = doc
        self.chunks: list[dict] = []
        self.section: list[str] = []
        self.seq = 0

    def _emit(self, start: int, end: int, kind: str, caption: str | None = None) -> None:
        text = self.md[start:end]
        toks = n_tokens(text)
        rec = {
            "chunk_id": f"{self.doc}-{self.seq:04d}",
            "doc": self.doc,
            "seq": self.seq,
            "kind": kind,
            "section_path": [s for s in self.section if s],
            "char_start": start,
            "char_end": end,
            "n_tokens": toks,
            "text": text,
        }
        if caption:
            rec["caption"] = caption
        assert self.md[start:end] == text
        self.chunks.append(rec)
        self.seq += 1

    def _flush_prose(self, pieces: list[_Piece]) -> None:
        """Pack a section's paragraph pieces into ~TARGET_TOKENS chunks."""
        if not pieces:
            return
        # split oversize paragraphs into sentence windows first
        units: list[_Piece] = []
        for p in pieces:
            if p.tokens <= TARGET_TOKENS or len(p.sent_starts) == 1:
                units.append(p)
                continue
            bounds = p.sent_starts + [p.end]
            i = 0
            while i < len(bounds) - 1:
                j, tok = i, 0
                while j < len(bounds) - 1:
                    seg = self.md[bounds[i]:bounds[j + 1]]
                    tok = n_tokens(seg)
                    if tok > TARGET_TOKENS and j > i:
                        break
                    j += 1
                units.append(
                    _Piece(bounds[i], bounds[min(j, len(bounds) - 1)],
                           n_tokens(self.md[bounds[i]:bounds[min(j, len(bounds) - 1)]]),
                           [s for s in p.sent_starts if bounds[i] <= s < bounds[min(j, len(bounds) - 1)]])
                )
                if j >= len(bounds) - 1:
                    break
                # step back for overlap: restart at last sentence start(s) worth ~OVERLAP
                back, tok_back = j, 0
                while back > i and tok_back < OVERLAP_TOKENS:
                    back -= 1
                    tok_back = n_tokens(self.md[bounds[back]:bounds[j]])
                i = max(back, i + 1)
        # greedy packing of units
        buf: list[_Piece] = []
        buf_tok = 0
        for u in units:
            if buf and buf_tok + u.tokens > TARGET_TOKENS:
                self._emit(buf[0].start, buf[-1].end, "text")
                tail = self._overlap_tail(buf)
                buf = ([tail] if tail else []) + [u]
                buf_tok = sum(x.tokens for x in buf)
            else:
                buf.append(u)
                buf_tok += u.tokens
        if buf:
            only_tail = len(buf) == 1 and buf[0].tokens < MIN_CHUNK_TOKENS and self.chunks
            prev = self.chunks[-1] if self.chunks else None
            if (only_tail and prev and prev["kind"] == "text"
                    and prev["char_end"] >= buf[0].start - 2
                    and prev["section_path"] == self.section):
                # merge a tiny trailing remnant into the previous chunk
                start = prev["char_start"]
                self.chunks.pop()
                self.seq -= 1
                self._emit(start, buf[-1].end, "text")
            else:
                self._emit(buf[0].start, buf[-1].end, "text")

    def _overlap_tail(self, buf: list[_Piece]) -> _Piece | None:
        """Trailing sentences of the emitted chunk totalling >= OVERLAP_TOKENS."""
        sent_bounds: list[int] = []
        for p in buf:
            sent_bounds.extend(p.sent_starts)
        end = buf[-1].end
        chosen = None
        for s in reversed(sent_bounds):
            seg = self.md[s:end]
            tok = n_tokens(seg)
            if tok >= OVERLAP_TOKENS or s == sent_bounds[0]:
                chosen = _Piece(s, end, tok, [x for x in sent_bounds if x >= s])
                break
            chosen = _Piece(s, end, tok, [x for x in sent_bounds if x >= s])
        if chosen and chosen.tokens > 2 * OVERLAP_TOKENS:
            return None  # single huge sentence — skip overlap rather than duplicate a chunk
        return chosen

    def run(self, blocks: list[Block]) -> list[dict]:
        pending: list[_Piece] = []
        last_para: Block | None = None
        for b in blocks:
            if b.kind == "noise":
                continue
            if b.kind == "heading":
                self._flush_prose(pending)
                pending = []
                last_para = None
                title = _HEADING_RE.match(b.text).group(2).strip()
                depth = b.level
                self.section = self.section[: depth - 1]
                while len(self.section) < depth - 1:
                    self.section.append("")
                self.section.append(title)
                continue
            if b.kind == "table":
                self._flush_prose(pending)
                pending = []
                caption = None
                if (last_para is not None
                        and n_tokens(last_para.text) <= CAPTION_MAX_TOKENS):
                    caption = last_para.text.strip()
                self._emit(b.start, b.end, "table", caption=caption)
                last_para = None
                continue
            pending.append(_pieces_from_para(b))
            last_para = b
        self._flush_prose(pending)
        return self.chunks


def chunk_doc(md_path: Path) -> list[dict]:
    md = md_path.read_text()
    return Chunker(md, md_path.stem).run(parse_blocks(md))


def main() -> None:
    all_chunks: list[dict] = []
    for md_path in sorted(MD_DIR.glob("*.md")):
        chunks = chunk_doc(md_path)
        print(f"[{md_path.stem}] chunks={len(chunks)}")
        all_chunks.extend(chunks)
    CHUNKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_PATH.open("w") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(CHUNKS_PATH.read_bytes()).hexdigest()
    toks = [c["n_tokens"] for c in all_chunks]
    tables = sum(1 for c in all_chunks if c["kind"] == "table")
    print(f"TOTAL chunks={len(all_chunks)} (tables={tables}) "
          f"tokens min/median/max={min(toks)}/{sorted(toks)[len(toks)//2]}/{max(toks)}")
    print(f"chunks_sha256={sha}")
    # record chunk totals in corpus.yaml (stable fields only)
    import yaml

    corpus_yaml = ROOT / "configs" / "corpus.yaml"
    if corpus_yaml.exists():
        header = "".join(
            line for line in corpus_yaml.read_text().splitlines(keepends=True)
            if line.startswith("#")
        )
        spec = yaml.safe_load(corpus_yaml.read_text())
        spec["totals"]["chunks"] = len(all_chunks)
        spec["totals"]["table_chunks"] = tables
        spec["totals"]["chunks_sha256"] = sha
        corpus_yaml.write_text(header + yaml.dump(spec, sort_keys=False, allow_unicode=True))


if __name__ == "__main__":
    main()
