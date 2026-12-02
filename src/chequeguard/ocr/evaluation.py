"""Exact aggregate errors for pre-aligned, transcribed region pairs."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorRate:
    edits: int
    reference_units: int

    @property
    def rate(self) -> float | None:
        return self.edits / self.reference_units if self.reference_units else None


def _distance(reference: Sequence[str], prediction: Sequence[str]) -> int:
    row = list(range(len(prediction) + 1))
    for i, expected in enumerate(reference, 1):
        next_row = [i]
        for j, actual in enumerate(prediction, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (expected != actual)))
        row = next_row
    return row[-1]


def transcription_errors(pairs: Iterable[tuple[str, str]]) -> tuple[ErrorRate, ErrorRate]:
    """Return micro-averaged CER and WER counts, with literal Unicode comparison.

    Callers exclude unavailable transcriptions and supply an empty prediction for
    missed transcribed regions. CER includes whitespace. WER splits on whitespace.
    """
    chars = words = char_edits = word_edits = 0
    for reference, prediction in pairs:
        char_edits += _distance(reference, prediction)
        chars += len(reference)
        ref_words, pred_words = reference.split(), prediction.split()
        word_edits += _distance(ref_words, pred_words)
        words += len(ref_words)
    return ErrorRate(char_edits, chars), ErrorRate(word_edits, words)
