"""Hold out NTRS reports for evaluation, so that training never sees them.

Reports are held out in groups of similar titles, because NTRS often holds
several volumes or versions of one study and they share most of their text.

Example:
    uv run python -m finetuning.pretraining.split_corpus
"""

import argparse
import json
import random
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from finetuning.pretraining.clean_corpus import CLEAN_DIR, CORPUS_FILE, write_jsonl
from finetuning.pretraining.harvest_ntrs import DEFAULT_DATA_DIR, load_jsonl

HELD_OUT_FILE = "heldout.jsonl"
HELD_OUT_IDS_FILE = "heldout_ids.json"
DEFAULT_HELD_OUT_REPORTS = 500
DEFAULT_SEED = 42
# Titles of volumes and versions of one study usually agree on their first words.
TITLE_GROUP_WORDS = 8
VOLUME_SUFFIX = re.compile(r"\b(?:part|volume|vol|appendix|supplement)\b.*$")


def title_group(title: str) -> str:
    """Return a key shared by reports that are parts or versions of one study.

    Args:
        title: Report title.

    Returns:
        The first words of the title, lowercased, without volume or part names.
    """
    words = re.sub(r"[^a-z0-9 ]+", " ", title.lower())
    return " ".join(VOLUME_SUFFIX.sub("", words).split()[:TITLE_GROUP_WORDS])


def choose_held_out(reports: list[dict[str, str]], target: int, seed: int) -> set[str]:
    """Pick whole title groups at random until enough reports are held out.

    Args:
        reports: Corpus rows with ``id`` and ``title``.
        target: Minimum number of reports to hold out.
        seed: Seed of the random choice.

    Returns:
        The IDs of the held-out reports.

    Raises:
        ValueError: If the corpus has fewer reports than the target.
    """
    if target > len(reports):
        raise ValueError(f"cannot hold out {target} of {len(reports)} reports")
    groups: dict[str, list[str]] = defaultdict(list)
    for report in reports:
        groups[title_group(report["title"])].append(report["id"])
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    held_out: set[str] = set()
    for key in keys:
        if len(held_out) >= target:
            break
        held_out.update(groups[key])
    return held_out


def split_corpus(data_dir: Path, target: int, seed: int) -> None:
    """Write the held-out reports and their IDs next to the corpus.

    The corpus itself is left as it is; training skips the listed IDs.

    Args:
        data_dir: Directory holding the cleaned corpus.
        target: Minimum number of reports to hold out.
        seed: Seed of the random choice.

    Raises:
        FileNotFoundError: If the corpus has not been cleaned yet.
    """
    clean_dir = data_dir / CLEAN_DIR
    corpus_path = clean_dir / CORPUS_FILE
    if not corpus_path.exists():
        raise FileNotFoundError(f"{corpus_path} is missing; run clean_corpus first")
    reports = load_jsonl(corpus_path)
    held_out = choose_held_out(reports, target, seed)

    write_jsonl(
        clean_dir / HELD_OUT_FILE, (row for row in reports if row["id"] in held_out)
    )
    record = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "target": target,
        "reports": len(reports),
        "held_out": len(held_out),
        "ids": sorted(held_out),
    }
    (clean_dir / HELD_OUT_IDS_FILE).write_text(json.dumps(record, indent=2))
    print(f"held out {len(held_out):,} of {len(reports):,} reports")


def main() -> None:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--reports", type=int, default=DEFAULT_HELD_OUT_REPORTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    split_corpus(args.data_dir, args.reports, args.seed)


if __name__ == "__main__":
    main()
