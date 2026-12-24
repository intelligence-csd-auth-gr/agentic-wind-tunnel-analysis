"""Tests for the corpus cleaner."""

import json
from pathlib import Path

import pytest

from finetuning.pretraining import clean_corpus, harvest_ntrs
from finetuning.pretraining.clean_corpus import Quality

PROSE = (
    "The boundary layer on the upper surface of the wing separates near the "
    "trailing edge as the angle of attack increases beyond the stall angle."
)
GOOD = Quality(chars=5000, word_share=0.7, single_letter_share=0.01)


def test_strip_markup_keeps_paragraphs() -> None:
    """Tags and the head are removed, entities decoded, paragraphs kept."""
    raw = "<html><head><meta x='1'/></head><body><p>Lift &amp; drag</p><p>Two</p>"

    assert clean_corpus.strip_markup(raw).split() == ["Lift", "&", "drag", "Two"]
    assert "\n" in clean_corpus.strip_markup(raw)


def test_clean_text_removes_tables_headers_and_short_lines() -> None:
    """Numeric rows, running headers and figure labels are dropped."""
    header = "NACA RM E57J22 page header line"
    rows = [header, PROSE, "0.35 -0.642 -0.606", "Fig. 3", header, PROSE]
    raw = "\n".join([*rows, header, PROSE, header, PROSE])

    cleaned = clean_corpus.clean_text(raw)

    assert header not in cleaned
    assert "0.642" not in cleaned
    assert "Fig. 3" not in cleaned
    assert cleaned.count(PROSE) == 4


def test_clean_text_joins_hyphenated_words_and_shredded_lines() -> None:
    """Words broken across lines are rejoined."""
    shredded = "\n".join(
        "the flow over the wind-tunnel model separ-\nated early".split()
    )

    assert clean_corpus.clean_text("separ-\nated flow over the wing") == (
        "separated flow over the wing"
    )
    assert clean_corpus.clean_text(shredded).startswith("the flow over the")


def test_measure_quality_detects_letter_spaced_ocr() -> None:
    """Letter-spaced OCR scores many single letters; prose scores words."""
    spaced = clean_corpus.measure_quality("t h e i n l e t total pressure")
    prose = clean_corpus.measure_quality(PROSE)

    assert spaced.single_letter_share > clean_corpus.MAX_SINGLE_LETTER_SHARE
    assert prose.word_share > clean_corpus.MIN_WORD_SHARE
    assert prose.single_letter_share == 0


@pytest.mark.parametrize(
    ("raw", "quality", "expected"),
    [
        (PROSE, GOOD, None),
        ("Tests at Ohio State University", GOOD, "held_out"),
        ("Tests in the OSU wind tunnel", GOOD, "held_out"),
        ("Pressure measured by osu sensors", GOOD, None),
        (PROSE, Quality(100, 0.7, 0.01), "too_short"),
        (PROSE, Quality(5000, 0.3, 0.01), "unreadable"),
        (PROSE, Quality(5000, 0.7, 0.4), "letter_spaced"),
    ],
)
def test_rejection_reason(raw: str, quality: Quality, expected: str | None) -> None:
    """Reports are rejected for the first failing check."""
    assert clean_corpus.rejection_reason(raw, quality) == expected


def test_clean_corpus_drops_duplicates_and_writes_report(tmp_path: Path) -> None:
    """Duplicates differing only in spacing are rejected and every report is accounted for."""
    text_dir = tmp_path / harvest_ntrs.TEXT_DIR
    text_dir.mkdir()
    long_prose = "\n".join([PROSE] * 30)
    texts = {"1": long_prose, "2": long_prose.replace(" ", "  "), "3": "too short"}
    for report_id, text in texts.items():
        (text_dir / f"{report_id}.txt").write_text(text)
    manifest = "".join(json.dumps({"id": i, "title": "T"}) + "\n" for i in texts)
    (tmp_path / harvest_ntrs.MANIFEST_FILE).write_text(manifest)

    clean_corpus.clean_corpus(tmp_path)

    out = tmp_path / clean_corpus.CLEAN_DIR
    corpus = harvest_ntrs.load_jsonl(out / clean_corpus.CORPUS_FILE)
    rejected = harvest_ntrs.load_jsonl(out / clean_corpus.REJECTED_FILE)
    report = json.loads((out / clean_corpus.REPORT_FILE).read_text())
    assert [row["id"] for row in corpus] == ["1"]
    assert {row["id"]: row["reason"] for row in rejected} == {
        "2": "duplicate_of_1",
        "3": "too_short",
    }
    assert report["rejected"] == {"duplicate": 1, "too_short": 1}
