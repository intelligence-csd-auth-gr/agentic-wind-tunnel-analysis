"""Tokenize the cleaned corpus and pack it into fixed-length training blocks.

Held-out evaluation reports are left out, and so are the training reports
that repeat their text, as listed by ``split_corpus``. About 1% of the
remaining reports, chosen in whole title groups, become a validation split for
tracking the loss during training. Each report ends with the end-of-text token, and the token
stream of each split is cut into blocks of ``block_size`` tokens; the last
partial block is dropped.

Each split is written as raw unsigned 32-bit integers, one block after the
other, in the byte order recorded in the parameters file (little-endian on
x86 and Apple silicon), so it can be read with, for example,
``numpy.memmap(path, dtype="<u4").reshape(-1, block_size)``.

Example:
    uv run --group finetuning python -m finetuning.pretraining.prepare_data
"""

import argparse
import json
import math
import sys
from array import array
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from finetuning.pretraining.clean_corpus import CLEAN_DIR, CORPUS_FILE
from finetuning.pretraining.harvest_ntrs import DEFAULT_DATA_DIR
from finetuning.pretraining.split_corpus import HELD_OUT_IDS_FILE, choose_held_out

TOKENS_DIR = "tokens"
PARAMS_FILE = "prepare_params.json"
SPLITS = ("train", "val")
SPLIT_SUFFIX = ".bin"
DEFAULT_MODEL = "Qwen/Qwen3.5-4B-Base"
DEFAULT_BLOCK_SIZE = 2048
DEFAULT_VAL_FRACTION = 0.01
DEFAULT_SEED = 42
# Reports tokenized per call; the tokenizer spreads each batch over all cores.
ENCODE_BATCH_REPORTS = 64
TOKEN_TYPECODE = "I"  # unsigned int: Qwen's vocabulary does not fit in 16 bits
TOKEN_BYTES = 4
TOKEN_DTYPE = "uint32"

EncodeBatch = Callable[[list[str]], list[list[int]]]


@dataclass(frozen=True)
class Tokenizer:
    """The parts of a tokenizer that packing needs.

    Attributes:
        name: Hugging Face model the tokenizer belongs to.
        revision: Commit of the model repository the files came from.
        vocab_size: Number of token IDs, special tokens included.
        eos_id: ID of the end-of-text token placed after each report.
        encode_batch: Turns texts into token IDs, without special tokens.
    """

    name: str
    revision: str
    vocab_size: int
    eos_id: int
    encode_batch: EncodeBatch


def load_tokenizer(name: str) -> Tokenizer:
    """Download, or read from the cache, the tokenizer of a Hugging Face model.

    The repository commit is resolved first, so the run records exactly which
    tokenizer files it used.

    Args:
        name: Hugging Face model ID.

    Returns:
        The tokenizer.

    Raises:
        ValueError: If the tokenizer has no end-of-text token.
    """
    # Imported here so the rest of the module, and its tests, need no download.
    from huggingface_hub import model_info
    from transformers import AutoTokenizer

    revision = model_info(name).sha
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    if tokenizer.eos_token_id is None:
        raise ValueError(f"tokenizer of {name} has no end-of-text token")
    backend = tokenizer.backend_tokenizer

    def encode_batch(texts: list[str]) -> list[list[int]]:
        encodings = backend.encode_batch(texts, add_special_tokens=False)
        return [encoding.ids for encoding in encodings]

    return Tokenizer(
        name=name,
        revision=revision,
        vocab_size=backend.get_vocab_size(),
        eos_id=tokenizer.eos_token_id,
        encode_batch=encode_batch,
    )


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Read a JSON Lines file one row at a time.

    Args:
        path: File to read.

    Yields:
        The parsed lines.
    """
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def load_excluded_ids(clean_dir: Path) -> tuple[set[str], set[str]]:
    """Read the IDs of the reports that training must not see.

    Args:
        clean_dir: Directory holding the cleaned corpus and the split.

    Returns:
        The held-out report IDs, and the IDs of training reports that repeat
        held-out text.

    Raises:
        FileNotFoundError: If the corpus has not been split yet.
        ValueError: If the split predates the overlap check.
    """
    path = clean_dir / HELD_OUT_IDS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run split_corpus first")
    record = json.loads(path.read_text())
    if "overlap" not in record:
        raise ValueError(f"{path} has no overlap check; rerun split_corpus")
    return set(record["ids"]), set(record["overlap"]["excluded_ids"])


def assign_splits(
    reports: list[dict[str, str]], val_fraction: float, seed: int
) -> dict[str, str]:
    """Assign each training report to the train or validation split.

    Validation reports are chosen in whole title groups, so that no study has
    volumes on both sides.

    Args:
        reports: Rows with ``id`` and ``title``, held-out reports excluded.
        val_fraction: Share of the reports to put in the validation split.
        seed: Seed of the random choice.

    Returns:
        The split name of each report ID.

    Raises:
        ValueError: If ``val_fraction`` is not between 0 and 1.
    """
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must be between 0 and 1, not {val_fraction}")
    target = max(1, math.ceil(len(reports) * val_fraction))
    val_ids = choose_held_out(reports, target, seed)
    return {row["id"]: "val" if row["id"] in val_ids else "train" for row in reports}


class BlockWriter:
    """Write a token stream to a file as consecutive blocks of equal length.

    Use it as a context manager; tokens left over when it closes, too few to
    fill a block, are not written.

    Args:
        path: File to write.
        block_size: Tokens per block.

    Attributes:
        tokens: Tokens received so far.
        blocks: Blocks written so far.
    """

    def __init__(self, path: Path, block_size: int) -> None:
        if block_size < 1:
            raise ValueError(f"block_size must be positive, not {block_size}")
        if array(TOKEN_TYPECODE).itemsize != TOKEN_BYTES:
            raise RuntimeError(f"array type {TOKEN_TYPECODE!r} is not 32-bit here")
        self._file = path.open("wb")
        self._block_size = block_size
        self._buffer = array(TOKEN_TYPECODE)
        self.tokens = 0
        self.blocks = 0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._file.close()

    @property
    def dropped_tokens(self) -> int:
        """Tokens waiting for a full block, which are lost if nothing follows."""
        return len(self._buffer)

    def add(self, ids: list[int]) -> None:
        """Append tokens and write every block that is now full.

        Args:
            ids: Token IDs to append.
        """
        self._buffer.extend(ids)
        self.tokens += len(ids)
        full = len(self._buffer) // self._block_size * self._block_size
        if full:
            self._buffer[:full].tofile(self._file)
            del self._buffer[:full]
            self.blocks += full // self._block_size


def iter_batches(
    rows: Iterator[dict[str, Any]], size: int
) -> Iterator[list[dict[str, Any]]]:
    """Group rows into lists of at most ``size`` rows.

    Args:
        rows: Rows to group.
        size: Rows per group.

    Yields:
        Consecutive groups of rows.
    """
    batch: list[dict[str, Any]] = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def pack_corpus(
    corpus_path: Path,
    splits: dict[str, str],
    tokenizer: Tokenizer,
    out_dir: Path,
    block_size: int,
) -> dict[str, dict[str, int]]:
    """Tokenize the reports of each split and write them as packed blocks.

    Args:
        corpus_path: Cleaned corpus with ``id`` and ``text``.
        splits: Split name of each report to include; others are skipped.
        tokenizer: Tokenizer to use.
        out_dir: Directory for the ``<split>.bin`` files.
        block_size: Tokens per block.

    Returns:
        Report, token, block and dropped-token counts of each split.
    """
    reports = dict.fromkeys(SPLITS, 0)
    with ExitStack() as stack:
        writers = {
            name: stack.enter_context(
                BlockWriter(out_dir / f"{name}{SPLIT_SUFFIX}", block_size)
            )
            for name in SPLITS
        }
        included = (row for row in iter_jsonl(corpus_path) if row["id"] in splits)
        for batch in iter_batches(included, ENCODE_BATCH_REPORTS):
            encoded = tokenizer.encode_batch([row["text"] for row in batch])
            for row, ids in zip(batch, encoded, strict=True):
                split = splits[row["id"]]
                writers[split].add([*ids, tokenizer.eos_id])
                reports[split] += 1
    return {
        name: {
            "reports": reports[name],
            "tokens": writer.tokens,
            "blocks": writer.blocks,
            "dropped_tokens": writer.dropped_tokens,
        }
        for name, writer in writers.items()
    }


def prepare_data(
    data_dir: Path,
    tokenizer: Tokenizer,
    block_size: int,
    val_fraction: float,
    seed: int,
) -> None:
    """Write the packed train and validation splits and their parameters.

    Args:
        data_dir: Directory holding the cleaned and split corpus.
        tokenizer: Tokenizer to use.
        block_size: Tokens per block.
        val_fraction: Share of the training reports to use for validation.
        seed: Seed of the validation choice.

    Raises:
        FileNotFoundError: If the corpus has not been cleaned or split yet.
        ValueError: If an excluded ID is not in the corpus, which means the
            split does not belong to this corpus.
    """
    clean_dir = data_dir / CLEAN_DIR
    corpus_path = clean_dir / CORPUS_FILE
    if not corpus_path.exists():
        raise FileNotFoundError(f"{corpus_path} is missing; run clean_corpus first")
    held_out, overlapping = load_excluded_ids(clean_dir)
    excluded = held_out | overlapping

    corpus_ids: set[str] = set()
    trainable: list[dict[str, str]] = []
    for row in iter_jsonl(corpus_path):
        corpus_ids.add(row["id"])
        if row["id"] not in excluded:
            trainable.append({"id": row["id"], "title": row["title"]})
    missing = excluded - corpus_ids
    if missing:
        raise ValueError(f"{len(missing)} excluded IDs are not in the corpus")
    splits = assign_splits(trainable, val_fraction, seed)

    out_dir = data_dir / TOKENS_DIR
    out_dir.mkdir(exist_ok=True)
    counts = pack_corpus(corpus_path, splits, tokenizer, out_dir, block_size)

    params = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "tokenizer": {
            "name": tokenizer.name,
            "revision": tokenizer.revision,
            "vocab_size": tokenizer.vocab_size,
            "eos_id": tokenizer.eos_id,
        },
        "block_size": block_size,
        "dtype": TOKEN_DTYPE,
        "byteorder": sys.byteorder,
        "val_fraction": val_fraction,
        "seed": seed,
        "held_out_reports": len(held_out),
        "overlapping_reports": len(overlapping),
        "splits": counts,
        "val_ids": sorted(id_ for id_, split in splits.items() if split == "val"),
    }
    (out_dir / PARAMS_FILE).write_text(json.dumps(params, indent=2))
    for name, count in counts.items():
        print(
            f"{name}: {count['reports']:,} reports, {count['tokens']:,} tokens, "
            f"{count['blocks']:,} blocks of {block_size}"
        )
    print(
        f"left out {len(held_out):,} held-out reports and {len(overlapping):,} "
        "training reports that repeat their text"
    )


def main() -> None:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE)
    parser.add_argument("--val-fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    prepare_data(
        args.data_dir,
        load_tokenizer(args.model),
        args.block_size,
        args.val_fraction,
        args.seed,
    )


if __name__ == "__main__":
    main()
