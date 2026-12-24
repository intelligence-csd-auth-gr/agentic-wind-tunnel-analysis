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

    split_corpus.split_corpus(tmp_path, target=5, seed=0, min_overlap_share=0.05)

    held_out = harvest_ntrs.load_jsonl(clean_dir / split_corpus.HELD_OUT_FILE)
    record = json.loads((clean_dir / split_corpus.HELD_OUT_IDS_FILE).read_text())
    assert len(held_out) == record["held_out"] == 5
    assert sorted(row["id"] for row in held_out) == record["ids"]
    assert record["overlap"]["excluded_ids"] == []


def text(seed: int, words: int = 400) -> str:
    """Build a text of distinct pseudo-random words, different for each seed."""
    return " ".join(f"w{seed}x{i * 7919 % 100_003}" for i in range(words))


def test_shingle_hashes_are_stable_and_sampled() -> None:
    """The same text always gives the same sample of its shingles."""
    sample = text(1)

    hashes = split_corpus.shingle_hashes(sample)

    assert hashes == split_corpus.shingle_hashes(sample.upper())
    assert 0 < len(hashes) < 400 - split_corpus.SHINGLE_WORDS + 1
    assert split_corpus.shingle_hashes("too short") == set()


def test_find_overlaps_flags_training_report_that_copies_held_out_text() -> None:
    """A training report holding half a held-out report is flagged."""
    held = text(1)
    copy = " ".join(held.split()[:200]) + " " + text(2, words=200)

    overlaps = split_corpus.find_overlaps(
        {"h": held}, [("copy", copy), ("other", text(3))], min_share=0.05
    )

    assert [(o.held_out_id, o.train_id) for o in overlaps] == [("h", "copy")]
    assert 0.3 < overlaps[0].share < 0.7


def test_find_overlaps_ignores_boilerplate_shared_by_many_reports() -> None:
    """Text that many training reports share is not treated as a copy."""
    boilerplate = text(9, words=100)
    held = boilerplate + " " + text(1)
    training = [(str(i), boilerplate + " " + text(10 + i)) for i in range(5)]

    assert split_corpus.find_overlaps({"h": held}, training, min_share=0.05) == []


def test_exclude_overlaps_repeats_after_exclusions() -> None:
    """Text shared by three copies is boilerplate until one copy is excluded."""
    shared = text(9, words=100)
    held = shared + " " + text(1)
    training = {
        "copy": shared + " " + " ".join(text(1).split()[:300]),
        "a": shared + " " + text(2),
        "b": shared + " " + text(3),
        "unrelated": text(4),
    }

    first = split_corpus.find_overlaps({"h": held}, training.items(), min_share=0.05)
    overlaps = split_corpus.exclude_overlaps({"h": held}, training, min_share=0.05)

    assert [o.train_id for o in first] == ["copy"]
    assert {o.train_id for o in overlaps} == {"copy", "a", "b"}
