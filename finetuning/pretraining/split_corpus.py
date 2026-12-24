"""Hold out NTRS reports for evaluation, so that training never sees them.

Reports are held out in groups of similar titles, because NTRS often holds
several volumes or versions of one study and they share most of their text.
Related reports can also have different titles, such as a conference paper and
its journal version, or a paper and the proceedings volume that contains it. So
training reports that repeat a held-out report's text are listed for exclusion
from training as well.

Repeated text is found with shingles: runs of ``SHINGLE_WORDS`` consecutive
words. Shingles that many training reports share, such as NASA's standard
front matter, are ignored as boilerplate.

Example:
    uv run python -m finetuning.pretraining.split_corpus
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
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
# Runs of 13 words rarely repeat by chance outside copied or boilerplate text.
SHINGLE_WORDS = 13
# Keeping one shingle in four keeps memory small; any long copy still matches.
SHINGLE_SAMPLE = 4
SHINGLE_HASH_BYTES = 8
SHINGLE_WORD = re.compile(r"[a-z0-9]+")
# Shingles found in this many training reports are boilerplate, not copies.
BOILERPLATE_MIN_REPORTS = 3
# Exclude a training report that repeats this share of a held-out report's text.
DEFAULT_MIN_OVERLAP_SHARE = 0.05


@dataclass(frozen=True)
class Overlap:
    """A training report that repeats part of a held-out report.

    Attributes:
        held_out_id: The held-out report.
        train_id: The training report that repeats its text.
        share: Share of the held-out report's non-boilerplate shingles that
            the training report contains.
    """

    held_out_id: str
    train_id: str
    share: float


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


def shingle_hashes(text: str) -> set[int]:
    """Hash a sample of the word shingles of a text.

    The sample is chosen by hash value, so two texts keep the same shingles
    wherever they share text.

    Args:
        text: Text to hash.

    Returns:
        The hashes of the sampled shingles.
    """
    words = SHINGLE_WORD.findall(text.lower())
    hashes: set[int] = set()
    for start in range(len(words) - SHINGLE_WORDS + 1):
        shingle = " ".join(words[start : start + SHINGLE_WORDS]).encode()
        digest = hashlib.blake2b(shingle, digest_size=SHINGLE_HASH_BYTES).digest()
        value = int.from_bytes(digest)
        if value % SHINGLE_SAMPLE == 0:
            hashes.add(value)
    return hashes


def find_overlaps(
    held_out: dict[str, str], training: Iterable[tuple[str, str]], min_share: float
) -> list[Overlap]:
    """Find training reports that repeat a share of a held-out report's text.

    Args:
        held_out: Text of each held-out report, by ID.
        training: ``(id, text)`` of each training report.
        min_share: Smallest share of a held-out report's non-boilerplate
            shingles that counts as an overlap.

    Returns:
        The overlaps, largest share first.
    """
    held_hashes = {id_: shingle_hashes(text) for id_, text in held_out.items()}
    all_held = set().union(*held_hashes.values())
    reports_with: Counter[int] = Counter()
    matches: list[tuple[str, set[int]]] = []
    for train_id, text in training:
        shared = shingle_hashes(text) & all_held
        if shared:
            matches.append((train_id, shared))
            reports_with.update(shared)

    distinctive = {
        id_: {h for h in hashes if reports_with[h] < BOILERPLATE_MIN_REPORTS}
        for id_, hashes in held_hashes.items()
    }
    owners: dict[int, list[str]] = defaultdict(list)
    for id_, hashes in distinctive.items():
        for value in hashes:
            owners[value].append(id_)

    overlaps: list[Overlap] = []
    for train_id, shared in matches:
        counts = Counter(id_ for value in shared for id_ in owners.get(value, ()))
        for held_id, count in counts.items():
            share = count / len(distinctive[held_id])
            if share >= min_share:
                overlaps.append(Overlap(held_id, train_id, round(share, 4)))
    return sorted(overlaps, key=lambda overlap: -overlap.share)


def exclude_overlaps(
    held_out: dict[str, str], training: dict[str, str], min_share: float
) -> list[Overlap]:
    """Find every training report to exclude because it repeats held-out text.

    Excluding a report can turn text it shared with other training reports
    from boilerplate into a copy, so the search repeats on the remaining
    reports until it finds nothing new.

    Args:
        held_out: Text of each held-out report, by ID.
        training: Text of each training report, by ID.
        min_share: Smallest share of a held-out report's non-boilerplate
            shingles that counts as an overlap.

    Returns:
        The overlaps of all rounds, in the order found.
    """
    overlaps: list[Overlap] = []
    excluded: set[str] = set()
    while True:
        remaining = (
            (id_, text) for id_, text in training.items() if id_ not in excluded
        )
        found = find_overlaps(held_out, remaining, min_share)
        if not found:
            return overlaps
        overlaps.extend(found)
        excluded.update(overlap.train_id for overlap in found)


def split_corpus(
    data_dir: Path, target: int, seed: int, min_overlap_share: float
) -> None:
    """Write the held-out reports and their IDs next to the corpus.

    The corpus itself is left as it is; training skips the held-out IDs and
    the training reports that repeat held-out text.

    Args:
        data_dir: Directory holding the cleaned corpus.
        target: Minimum number of reports to hold out.
        seed: Seed of the random choice.
        min_overlap_share: Share of a held-out report's text that a training
            report must repeat to be excluded from training.

    Raises:
        FileNotFoundError: If the corpus has not been cleaned yet.
    """
    clean_dir = data_dir / CLEAN_DIR
    corpus_path = clean_dir / CORPUS_FILE
    if not corpus_path.exists():
        raise FileNotFoundError(f"{corpus_path} is missing; run clean_corpus first")
    reports = load_jsonl(corpus_path)
    held_out = choose_held_out(reports, target, seed)
    overlaps = exclude_overlaps(
        {row["id"]: row["text"] for row in reports if row["id"] in held_out},
        {row["id"]: row["text"] for row in reports if row["id"] not in held_out},
        min_overlap_share,
    )
    excluded = {overlap.train_id for overlap in overlaps}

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
        "overlap": {
            "shingle_words": SHINGLE_WORDS,
            "shingle_sample": SHINGLE_SAMPLE,
            "boilerplate_min_reports": BOILERPLATE_MIN_REPORTS,
            "min_share": min_overlap_share,
            "excluded_ids": sorted(excluded),
            "pairs": [asdict(overlap) for overlap in overlaps],
        },
    }
    (clean_dir / HELD_OUT_IDS_FILE).write_text(json.dumps(record, indent=2))
    print(f"held out {len(held_out):,} of {len(reports):,} reports")
    print(f"excluded {len(excluded):,} training reports that repeat held-out text")


def main() -> None:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--reports", type=int, default=DEFAULT_HELD_OUT_REPORTS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--min-overlap-share", type=float, default=DEFAULT_MIN_OVERLAP_SHARE
    )
    args = parser.parse_args()
    split_corpus(args.data_dir, args.reports, args.seed, args.min_overlap_share)


if __name__ == "__main__":
    main()
