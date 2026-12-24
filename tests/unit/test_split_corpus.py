"""Tests for the held-out split."""

import json
from pathlib import Path

import pytest

from finetuning.pretraining import clean_corpus, harvest_ntrs, split_corpus


def reports(titles: list[str]) -> list[dict[str, str]]:
    """Build corpus rows with the given titles and IDs 0, 1, 2..."""
    return [
        {"id": str(i), "title": title, "text": "t"} for i, title in enumerate(titles)
    ]


def test_title_group_joins_volumes_of_one_study() -> None:
    """Volumes, parts and punctuation do not separate a study."""
    group = split_corpus.title_group

    assert group("QCSEE Engine Test, Volume 1") == group("QCSEE engine test vol. 2")
    assert group("Wing tests. Part I") == group("Wing tests, part II: data")
    assert group("Wing tests") != group("Tail tests")


def test_choose_held_out_keeps_groups_together() -> None:
    """A held-out study takes all its volumes with it."""
    rows = reports(["A study, volume 1", "A study, volume 2", "B", "C", "D"])

    held_out = split_corpus.choose_held_out(rows, target=2, seed=0)

    assert len(held_out) >= 2
    assert {"0", "1"} <= held_out or not {"0", "1"} & held_out


def test_choose_held_out_is_deterministic() -> None:
    """The same seed always holds out the same reports."""
    rows = reports([f"Study {i}" for i in range(50)])

    first = split_corpus.choose_held_out(rows, target=10, seed=7)

    assert first == split_corpus.choose_held_out(rows, target=10, seed=7)
    assert first != split_corpus.choose_held_out(rows, target=10, seed=8)


def test_choose_held_out_rejects_too_large_target() -> None:
    """Holding out more reports than exist is an error."""
    with pytest.raises(ValueError, match="3 of 2"):
        split_corpus.choose_held_out(reports(["A", "B"]), target=3, seed=0)


def test_split_corpus_writes_held_out_reports_and_ids(tmp_path: Path) -> None:
    """The held-out file and the ID list describe the same reports."""
    clean_dir = tmp_path / clean_corpus.CLEAN_DIR
    clean_dir.mkdir()
    rows = reports([f"Study {i}" for i in range(20)])
    clean_corpus.write_jsonl(clean_dir / clean_corpus.CORPUS_FILE, rows)

    split_corpus.split_corpus(tmp_path, target=5, seed=0)

    held_out = harvest_ntrs.load_jsonl(clean_dir / split_corpus.HELD_OUT_FILE)
    record = json.loads((clean_dir / split_corpus.HELD_OUT_IDS_FILE).read_text())
    assert len(held_out) == record["held_out"] == 5
    assert sorted(row["id"] for row in held_out) == record["ids"]
