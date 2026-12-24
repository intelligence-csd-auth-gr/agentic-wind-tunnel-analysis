"""Tests for tokenizing and packing the corpus."""

import json
from array import array
from pathlib import Path

import pytest

from finetuning.pretraining import clean_corpus, prepare_data, split_corpus

EOS_ID = 0


def fake_tokenizer() -> prepare_data.Tokenizer:
    """Build a tokenizer that turns every character into its code point."""
    return prepare_data.Tokenizer(
        name="fake",
        revision="0",
        vocab_size=0x110000,
        eos_id=EOS_ID,
        encode_batch=lambda texts: [[ord(char) for char in text] for text in texts],
    )


def read_tokens(path: Path) -> list[int]:
    """Read a packed split back as a flat list of token IDs."""
    tokens = array(prepare_data.TOKEN_TYPECODE)
    tokens.frombytes(path.read_bytes())
    return tokens.tolist()


def write_corpus(
    data_dir: Path,
    rows: list[dict[str, str]],
    held_out: list[str],
    overlapping: tuple[str, ...] = (),
) -> None:
    """Write a cleaned corpus and its split under ``data_dir``."""
    clean_dir = data_dir / clean_corpus.CLEAN_DIR
    clean_dir.mkdir()
    clean_corpus.write_jsonl(clean_dir / clean_corpus.CORPUS_FILE, rows)
    record = {"ids": held_out, "overlap": {"excluded_ids": list(overlapping)}}
    (clean_dir / split_corpus.HELD_OUT_IDS_FILE).write_text(json.dumps(record))


def test_block_writer_writes_only_full_blocks(tmp_path: Path) -> None:
    """Tokens that do not fill a block are counted but not written."""
    path = tmp_path / "split.bin"

    with prepare_data.BlockWriter(path, block_size=4) as writer:
        writer.add([1, 2, 3])
        writer.add([4, 5, 6, 7, 8, 9, 10])

    assert read_tokens(path) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert (writer.tokens, writer.blocks, writer.dropped_tokens) == (10, 2, 2)


def test_block_writer_rejects_empty_blocks(tmp_path: Path) -> None:
    """A block must hold at least one token."""
    with pytest.raises(ValueError, match="positive"):
        prepare_data.BlockWriter(tmp_path / "split.bin", block_size=0)


def test_iter_batches_keeps_order_and_last_partial_batch() -> None:
    """Rows come out in order, with a shorter last batch."""
    rows = [{"id": str(i)} for i in range(5)]

    batches = list(prepare_data.iter_batches(iter(rows), size=2))

    assert [len(batch) for batch in batches] == [2, 2, 1]
    assert [row for batch in batches for row in batch] == rows


def test_assign_splits_keeps_volumes_of_a_study_together() -> None:
    """Both volumes of a study land in the same split."""
    titles = ["A study, volume 1", "A study, volume 2"] + [f"S{i}" for i in range(98)]
    rows = [{"id": str(i), "title": title} for i, title in enumerate(titles)]

    for seed in range(20):
        splits = prepare_data.assign_splits(rows, val_fraction=0.05, seed=seed)
        assert splits["0"] == splits["1"]
        assert sum(split == "val" for split in splits.values()) >= 5


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1])
def test_assign_splits_rejects_fraction_outside_zero_one(fraction: float) -> None:
    """The validation share must leave both splits non-empty."""
    with pytest.raises(ValueError, match="between 0 and 1"):
        prepare_data.assign_splits([{"id": "0", "title": "A"}], fraction, seed=0)


def test_prepare_data_leaves_out_held_out_reports(tmp_path: Path) -> None:
    """Held-out text never reaches a split, and each report ends with EOS."""
    rows = [{"id": str(i), "title": f"Study {i}", "text": "ab"} for i in range(30)]
    rows.append({"id": "h", "title": "Held out", "text": "ZZZ"})
    write_corpus(tmp_path, rows, held_out=["h"])

    prepare_data.prepare_data(
        tmp_path, fake_tokenizer(), block_size=3, val_fraction=0.1, seed=0
    )

    out_dir = tmp_path / prepare_data.TOKENS_DIR
    params = json.loads((out_dir / prepare_data.PARAMS_FILE).read_text())
    train = read_tokens(out_dir / "train.bin")
    val = read_tokens(out_dir / "val.bin")
    counts = params["splits"]
    report_tokens = [ord("a"), ord("b"), EOS_ID]
    assert ord("Z") not in train + val
    assert train == report_tokens * counts["train"]["reports"]
    assert val == report_tokens * counts["val"]["reports"]
    assert counts["train"]["reports"] + counts["val"]["reports"] == 30
    assert counts["val"]["reports"] == len(params["val_ids"]) >= 3
    assert counts["train"]["blocks"] * 3 == counts["train"]["tokens"] == len(train)
    assert params["held_out_reports"] == 1


def test_prepare_data_rejects_split_of_another_corpus(tmp_path: Path) -> None:
    """Held-out IDs missing from the corpus mean the files do not match."""
    write_corpus(tmp_path, [{"id": "1", "title": "A", "text": "ab"}], held_out=["x"])

    with pytest.raises(ValueError, match="not in the corpus"):
        prepare_data.prepare_data(
            tmp_path, fake_tokenizer(), block_size=3, val_fraction=0.5, seed=0
        )


def test_prepare_data_needs_the_split(tmp_path: Path) -> None:
    """Packing before the held-out split exists is an error."""
    clean_dir = tmp_path / clean_corpus.CLEAN_DIR
    clean_dir.mkdir()
    clean_corpus.write_jsonl(clean_dir / clean_corpus.CORPUS_FILE, [])

    with pytest.raises(FileNotFoundError, match="split_corpus"):
        prepare_data.prepare_data(
            tmp_path, fake_tokenizer(), block_size=3, val_fraction=0.5, seed=0
        )


def test_prepare_data_leaves_out_reports_that_repeat_held_out_text(
    tmp_path: Path,
) -> None:
    """Training reports listed as overlapping are skipped like held-out ones."""
    rows = [{"id": str(i), "title": f"Study {i}", "text": "ab"} for i in range(10)]
    rows.append({"id": "h", "title": "Held out", "text": "ZZZ"})
    rows.append({"id": "copy", "title": "Journal version", "text": "ZZY"})
    write_corpus(tmp_path, rows, held_out=["h"], overlapping=("copy",))

    prepare_data.prepare_data(
        tmp_path, fake_tokenizer(), block_size=3, val_fraction=0.1, seed=0
    )

    out_dir = tmp_path / prepare_data.TOKENS_DIR
    params = json.loads((out_dir / prepare_data.PARAMS_FILE).read_text())
    tokens = read_tokens(out_dir / "train.bin") + read_tokens(out_dir / "val.bin")
    assert ord("Z") not in tokens
    assert params["overlapping_reports"] == 1
    assert "copy" not in params["val_ids"]


def test_prepare_data_rejects_split_without_overlap_check(tmp_path: Path) -> None:
    """A split written before the overlap check existed must be redone."""
    clean_dir = tmp_path / clean_corpus.CLEAN_DIR
    clean_dir.mkdir()
    clean_corpus.write_jsonl(clean_dir / clean_corpus.CORPUS_FILE, [])
    (clean_dir / split_corpus.HELD_OUT_IDS_FILE).write_text(json.dumps({"ids": []}))

    with pytest.raises(ValueError, match="rerun split_corpus"):
        prepare_data.prepare_data(
            tmp_path, fake_tokenizer(), block_size=3, val_fraction=0.5, seed=0
        )
