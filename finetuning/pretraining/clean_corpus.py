"""Clean the harvested NTRS texts into one pre-training corpus.

Each report is stripped of markup, page furniture and table debris, then kept
only if it is long enough, readable, not held out and not a duplicate.

Example:
    uv run python -m finetuning.pretraining.clean_corpus
"""

import argparse
import hashlib
import html
import json
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from finetuning.pretraining.harvest_ntrs import (
    DEFAULT_DATA_DIR,
    HELD_OUT_TERMS,
    MANIFEST_FILE,
    TEXT_DIR,
    load_jsonl,
)

CLEAN_DIR = "clean"
CORPUS_FILE = "corpus.jsonl"
REJECTED_FILE = "rejected.jsonl"
REPORT_FILE = "clean_report.json"
PROGRESS_EVERY = 1000

# A line must be mostly letters to count as prose; tables and OCR noise are not.
MIN_LINE_LETTER_SHARE = 0.5
# Running headers and footers repeat on every page.
REPEATED_LINE_MIN_COUNT = 4
REPEATED_LINE_MAX_CHARS = 80
# Some scans put every word on its own line; their paragraphs are rejoined.
SHREDDED_MAX_WORDS_PER_LINE = 3
# After rejoining, shorter lines are figure labels, table cells or jumbled
# column scans. Short headings are lost too, which costs little.
MIN_LINE_WORDS = 4
MIN_CHARS = 2000
# Thresholds were chosen by reading samples on both sides of them.
MIN_WORD_SHARE = 0.6
MAX_SINGLE_LETTER_SHARE = 0.15
# Unlike the harvester, the full text is checked, so the short acronym is
# matched as a whole word and in capitals only.
HELD_OUT_PATTERN = re.compile(
    "|".join([*map(re.escape, HELD_OUT_TERMS), r"(?-i:\bOSU\b)"]), re.IGNORECASE
)

# Words in capitals do not count, so the few reports typed in capitals are
# dropped; counting them would also let more jumbled slide decks through.
WORD = re.compile(r"[(\"']?[A-Za-z][a-z]{2,}[.,;:)\"'?!]*")
SINGLE_LETTERS_ALLOWED = frozenset({"a", "A", "I"})
HTML_HEAD = re.compile(r"<head>.*?</head>", re.DOTALL | re.IGNORECASE)
HTML_BREAK = re.compile(r"</p>|</div>|<br\s*/?>", re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
LINE_END_HYPHEN = re.compile(r"(?<=[a-z])-\n(?=[a-z])")
SPACES = re.compile(r"[ \t\f\v]+")
BLANK_LINES = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class Quality:
    """Readability measures of a cleaned text.

    Attributes:
        chars: Number of characters.
        word_share: Share of tokens that look like ordinary words.
        single_letter_share: Share of tokens that are single letters, a sign
            of letter-spaced OCR such as "t h e".
    """

    chars: int
    word_share: float
    single_letter_share: float


def strip_markup(text: str) -> str:
    """Turn the XHTML that NTRS serves for some reports into plain text.

    Args:
        text: Raw report text, with or without markup.

    Returns:
        The text without tags, with paragraph breaks kept.
    """
    if not text.lstrip().lower().startswith("<html"):
        return text
    text = HTML_BREAK.sub("\n", HTML_HEAD.sub("", text))
    return html.unescape(HTML_TAG.sub("", text))


def is_text_line(line: str) -> bool:
    """Decide whether a line is prose rather than table or OCR debris.

    Args:
        line: One stripped line.

    Returns:
        True if most of its visible characters are letters.
    """
    visible = line.replace(" ", "")
    letters = sum(char.isalpha() for char in visible)
    return letters >= 2 and letters >= MIN_LINE_LETTER_SHARE * len(visible)


def drop_repeated_lines(lines: list[str]) -> list[str]:
    """Remove short lines that repeat across pages, such as running headers.

    Args:
        lines: Stripped lines of one report.

    Returns:
        The lines without the repeated ones.
    """
    counts = Counter(line for line in lines if len(line) <= REPEATED_LINE_MAX_CHARS)
    return [line for line in lines if counts[line] < REPEATED_LINE_MIN_COUNT]


def reflow_if_shredded(text: str) -> str:
    """Rejoin paragraphs whose words were split onto separate lines.

    Args:
        text: Text with paragraphs separated by blank lines.

    Returns:
        The text with each paragraph on one line if most lines held only a
        word or two, otherwise unchanged.
    """
    lines = [line for line in text.split("\n") if line]
    if not lines:
        return text
    words_per_line = statistics.median(len(line.split()) for line in lines)
    if words_per_line >= SHREDDED_MAX_WORDS_PER_LINE:
        return text
    paragraphs = text.split("\n\n")
    return "\n\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)


def clean_text(raw: str) -> str:
    """Clean the text of one report.

    Args:
        raw: Report text as downloaded from NTRS.

    Returns:
        The cleaned text: prose lines only, with paragraphs separated by
        blank lines.
    """
    text = strip_markup(raw).replace("\r\n", "\n").replace("\r", "\n")
    text = LINE_END_HYPHEN.sub("", text)
    lines = [SPACES.sub(" ", line).strip() for line in text.split("\n")]
    kept = set(drop_repeated_lines([line for line in lines if is_text_line(line)]))
    text = "\n".join(line if line in kept else "" for line in lines)
    text = reflow_if_shredded(BLANK_LINES.sub("\n\n", text).strip())
    lines = [
        line if len(line.split()) >= MIN_LINE_WORDS else "" for line in text.split("\n")
    ]
    return BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def measure_quality(text: str) -> Quality:
    """Measure how readable a cleaned text is.

    Args:
        text: Cleaned report text.

    Returns:
        Its readability measures.
    """
    tokens = text.split()
    total = max(1, len(tokens))
    words = sum(bool(WORD.fullmatch(token)) for token in tokens)
    single_letters = sum(
        len(token) == 1 and token.isalpha() and token not in SINGLE_LETTERS_ALLOWED
        for token in tokens
    )
    return Quality(len(text), words / total, single_letters / total)


def rejection_reason(raw: str, quality: Quality) -> str | None:
    """Decide why a report is left out of the corpus, if it is.

    Duplicates are found separately, because they depend on the other reports.

    Args:
        raw: Report text as downloaded, checked for held-out material.
        quality: Readability measures of the cleaned text.

    Returns:
        The reason, or None if the report is kept.
    """
    if HELD_OUT_PATTERN.search(raw):
        return "held_out"
    if quality.chars < MIN_CHARS:
        return "too_short"
    if quality.word_share < MIN_WORD_SHARE:
        return "unreadable"
    if quality.single_letter_share > MAX_SINGLE_LETTER_SHARE:
        return "letter_spaced"
    return None


def content_key(text: str) -> str:
    """Return a key that is equal for texts differing only in case or spacing.

    Args:
        text: Cleaned report text.

    Returns:
        A hash of the normalized text.
    """
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return hashlib.sha256(normalized.encode()).hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    """Write rows to a JSON Lines file.

    Args:
        path: File to write.
        rows: Rows to write.
    """
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_corpus(data_dir: Path) -> None:
    """Clean every harvested report and write the corpus and a report.

    Args:
        data_dir: Directory holding the harvested manifest and texts.

    Raises:
        FileNotFoundError: If no reports have been harvested yet.
    """
    manifest_path = data_dir / MANIFEST_FILE
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} is missing; harvest first")
    reports = sorted(load_jsonl(manifest_path), key=lambda row: row["id"])
    out_dir = data_dir / CLEAN_DIR
    out_dir.mkdir(exist_ok=True)

    seen: dict[str, str] = {}
    rejected: list[dict[str, object]] = []
    raw_chars = kept_chars = 0
    with (out_dir / CORPUS_FILE).open("w", encoding="utf-8") as corpus:
        for count, report in enumerate(reports, start=1):
            raw = (data_dir / TEXT_DIR / f"{report['id']}.txt").read_text("utf-8")
            text = clean_text(raw)
            quality = measure_quality(text)
            raw_chars += len(raw)
            reason = rejection_reason(raw, quality)
            if reason is None:
                key = content_key(text)
                if key in seen:
                    reason = f"duplicate_of_{seen[key]}"
                else:
                    seen[key] = report["id"]
            if reason is None:
                kept_chars += quality.chars
                row = {"id": report["id"], "title": report["title"], "text": text}
                corpus.write(json.dumps(row, ensure_ascii=False) + "\n")
            else:
                rejected.append({"id": report["id"], "reason": reason, **vars(quality)})
            if count % PROGRESS_EVERY == 0:
                print(f"{count:,}/{len(reports):,}", flush=True)

    write_jsonl(out_dir / REJECTED_FILE, rejected)
    reasons = Counter(row["reason"].split("_of_")[0] for row in rejected)
    summary = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "reports": len(reports),
        "kept": len(seen),
        "rejected": dict(reasons.most_common()),
        "raw_chars": raw_chars,
        "kept_chars": kept_chars,
        "min_chars": MIN_CHARS,
        "min_word_share": MIN_WORD_SHARE,
        "max_single_letter_share": MAX_SINGLE_LETTER_SHARE,
        "held_out_pattern": HELD_OUT_PATTERN.pattern,
    }
    (out_dir / REPORT_FILE).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args()
    clean_corpus(args.data_dir)


if __name__ == "__main__":
    main()
