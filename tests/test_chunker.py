"""Structural invariants of the chunker that the span-gold eval depends on."""

from pathlib import Path

from finrag.chunk import Chunker, parse_blocks

FIXTURE = Path(__file__).parent / "fixtures" / "tiny.md"


def _chunks():
    md = FIXTURE.read_text()
    return md, Chunker(md, "TINY").run(parse_blocks(md))


def test_offsets_reproduce_text_exactly():
    md, chunks = _chunks()
    assert chunks, "fixture produced no chunks"
    for c in chunks:
        assert md[c["char_start"]:c["char_end"]] == c["text"]


def test_tables_are_atomic():
    md, chunks = _chunks()
    tables = [c for c in chunks if c["kind"] == "table"]
    assert len(tables) == 1
    t = tables[0]
    # every pipe line of the fixture's table lives in this one chunk
    table_lines = [l for l in md.splitlines() if l.strip().startswith("|")]
    for line in table_lines:
        assert line in t["text"]
    # and in no prose chunk
    for c in chunks:
        if c["kind"] == "text":
            assert "|----" not in c["text"]


def test_table_caption_captured():
    _, chunks = _chunks()
    t = next(c for c in chunks if c["kind"] == "table")
    assert "following table" in t.get("caption", "").lower()


def test_section_paths_follow_headings():
    _, chunks = _chunks()
    t = next(c for c in chunks if c["kind"] == "table")
    assert t["section_path"] == ["Financial Results"]
    first_prose = next(c for c in chunks if c["kind"] == "text")
    assert first_prose["section_path"] == ["Business Overview"]


def test_long_sections_split_with_overlap():
    md, chunks = _chunks()
    prose = [c for c in chunks if c["kind"] == "text"
             and c["section_path"] == ["Risk Factors"]]
    assert len(prose) >= 2, "long section should split into multiple chunks"
    for a, b in zip(prose, prose[1:]):
        assert b["char_start"] < a["char_end"], "consecutive chunks must overlap"
        assert b["char_start"] > a["char_start"]
    for c in prose:
        assert c["n_tokens"] <= 450 + 60  # target + slack for atomic sentences


def test_chunker_is_deterministic():
    md = FIXTURE.read_text()
    a = Chunker(md, "TINY").run(parse_blocks(md))
    b = Chunker(md, "TINY").run(parse_blocks(md))
    assert a == b


def test_headings_and_image_placeholders_not_in_chunks():
    _, chunks = _chunks()
    for c in chunks:
        assert not c["text"].startswith("## ")
        assert "<!-- image -->" not in c["text"]
