"""Conservative normalization for Persian OCR and exact field parsing."""

import unicodedata
from dataclasses import dataclass

_SUBSTITUTIONS = str.maketrans({
    **dict(zip("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789", strict=True)),
    "ي": "ی", "ى": "ی", "ك": "ک",
    "،": ",", "٬": ",", "٫": ".", "؛": ";", "؟": "?",
    "：": ":", "／": "/", "－": "-", "−": "-", "．": ".",
    # Remove display-only marks; retain ZWNJ and distinct letters (e.g. آ and ا).
    **dict.fromkeys("ـ\u200e\u200f\u061c\ufeff\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069", None),
    **dict.fromkeys("\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652", None),
})


@dataclass(frozen=True)
class NormalizedText:
    original: str
    normalized: str


def normalize_persian(text: str) -> NormalizedText:
    """Normalize logical text without bidi reordering, spell correction or digit loss."""
    normalized = unicodedata.normalize("NFC", text).translate(_SUBSTITUTIONS)
    return NormalizedText(text, " ".join(normalized.split()))
