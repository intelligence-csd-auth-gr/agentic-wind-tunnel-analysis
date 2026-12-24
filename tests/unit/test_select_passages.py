"""Tests for the passage selection."""

from finetuning.evaluation import select_passages

PROSE = "The boundary layer separates from the upper surface near the trailing edge."
NOISE = "Fig 3 xx Cp 0.4 qq zz 12 kk ab"


def test_best_passage_prefers_readable_paragraphs() -> None:
    """The window of prose wins over the window of noise."""
    text = "\n\n".join([NOISE] * 5 + [PROSE] * 5)

    passage = select_passages.best_passage(text, size=2 * len(PROSE))

    assert passage == "\n\n".join([PROSE] * 2)


def test_best_passage_returns_short_text_whole() -> None:
    """A text shorter than the passage size is returned as it is."""
    assert select_passages.best_passage(PROSE, size=10_000) == PROSE
