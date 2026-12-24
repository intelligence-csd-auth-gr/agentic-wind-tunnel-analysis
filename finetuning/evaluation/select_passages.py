"""Pick the most readable passage of each held-out report.

The passages set the topics of the evaluation questions, so that the questions
cover the same range of subjects as the corpus.

Example:
    uv run python -m finetuning.evaluation.select_passages
"""

import argparse
from pathlib import Path

from finetuning.pretraining.clean_corpus import CLEAN_DIR, measure_quality, write_jsonl
from finetuning.pretraining.harvest_ntrs import DEFAULT_DATA_DIR, load_jsonl
from finetuning.pretraining.split_corpus import HELD_OUT_FILE

EVAL_DIR = Path(__file__).resolve().parents[1] / "data" / "eval"
PASSAGES_FILE = "passages.jsonl"
PASSAGE_CHARS = 2000


def best_passage(text: str, size: int) -> str:
    """Return the run of whole paragraphs of about the given size that reads best.

    Args:
        text: Cleaned report text, with paragraphs separated by blank lines.
        size: Number of characters a passage should reach.

    Returns:
        The passage with the highest share of ordinary words; the earliest one
        wins a tie. Shorter texts are returned whole.
    """
    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    best, best_score = text.strip(), -1.0
    for start in range(len(paragraphs)):
        window: list[str] = []
        for paragraph in paragraphs[start:]:
            window.append(paragraph)
            if sum(map(len, window)) >= size:
                break
        else:
            break
        passage = "\n\n".join(window)
        score = measure_quality(passage).word_share
        if score > best_score:
            best, best_score = passage, score
    return best


def select_passages(data_dir: Path, out_dir: Path) -> None:
    """Write one passage per held-out report.

    Args:
        data_dir: Directory holding the harvested and cleaned data.
        out_dir: Directory to write the passages to.

    Raises:
        FileNotFoundError: If the corpus has not been split yet.
    """
    held_out_path = data_dir / CLEAN_DIR / HELD_OUT_FILE
    if not held_out_path.exists():
        raise FileNotFoundError(f"{held_out_path} is missing; run split_corpus first")
    rows = (
        {
            "report_id": report["id"],
            "report_title": report["title"],
            "passage": best_passage(report["text"], PASSAGE_CHARS),
        }
        for report in load_jsonl(held_out_path)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / PASSAGES_FILE, rows)
    print(f"wrote passages to {out_dir / PASSAGES_FILE}")


def main() -> None:
    """Run the command line interface."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=EVAL_DIR)
    args = parser.parse_args()
    select_passages(args.data_dir, args.out_dir)


if __name__ == "__main__":
    main()
