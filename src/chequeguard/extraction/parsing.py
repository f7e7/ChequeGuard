"""Strict, locale-specific parsers for integers, amounts and Solar Hijri dates."""

import re
from dataclasses import dataclass
from typing import Literal

from chequeguard.core.normalization import normalize_persian

Currency = Literal["rial", "toman"]
CURRENCY_NAMES: dict[str, Currency] = {"ریال": "rial", "تومان": "toman"}
SOLAR_MARKERS = ("هجری شمسی", "شمسی", "خورشیدی")
_MAX_RIALS = (1 << 63) - 1


class FieldParseError(ValueError):
    def __init__(self, reason: str, *, ambiguous: bool = False) -> None:
        super().__init__(reason)
        self.ambiguous = ambiguous


@dataclass(frozen=True)
class Amount:
    value: int
    unit: Currency

    @property
    def rials(self) -> int:
        return self.value * (10 if self.unit == "toman" else 1)


@dataclass(frozen=True)
class SolarHijriDate:
    year: int
    month: int
    day: int

    @property
    def calendar(self) -> Literal["solar_hijri"]:
        return "solar_hijri"

    def isoformat(self) -> str:
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"


_ONES = {word: n for n, word in enumerate("یک دو سه چهار پنج شش هفت هشت نه".split(), 1)}
_TEENS = {word: n for n, word in enumerate("ده یازده دوازده سیزده چهارده پانزده شانزده هفده هجده نوزده".split(), 10)}
_TEENS.update({"هیفده": 17, "هیجده": 18, "هژده": 18})
_TENS = {word: n * 10 for n, word in enumerate("بیست سی چهل پنجاه شصت هفتاد هشتاد نود".split(), 2)}
_HUNDREDS = {word: n * 100 for n, word in enumerate("صد دویست سیصد چهارصد پانصد ششصد هفتصد هشتصد نهصد".split(), 1)}
_HUNDREDS["یکصد"] = 100
_SCALES = {"هزار": 10**3, "میلیون": 10**6, "میلیارد": 10**9, "تریلیون": 10**12}
_SMALL = _ONES | _TEENS | _TENS | _HUNDREDS
_HUNDREDS_VARIANT = re.compile(r"\b(یک|سی|چهار|پان|شش|هفت|هشت|نه)[ \u200c]+صد\b")
_DATE = re.compile(r"([0-9]{4})\s*([./-])\s*([0-9]{1,2})\s*\2\s*([0-9]{1,2})")
_DATE_TRIPLE = re.compile(r"[0-9]+\s*[./-]\s*[0-9]+\s*[./-]\s*[0-9]+")


def _below_thousand(parts: list[str]) -> int:
    if not parts or any(part not in _SMALL for part in parts):
        raise FieldParseError("unsupported_number_words")
    values = [_SMALL[part] for part in parts]
    # A hundred, then a single 1–19 component or a tens component with optional ones.
    index = int(values[0] >= 100)
    tail = values[index:]
    if len(tail) > 2 or (tail and tail[0] >= 100) or (
        len(tail) == 2 and not (20 <= tail[0] <= 90 and 1 <= tail[1] <= 9)
    ):
        raise FieldParseError("invalid_number_word_order")
    return sum(values)


def parse_persian_number(text: str) -> int:
    """Parse an integer in the documented written Persian grammar."""
    text = normalize_persian(text).normalized
    text = " ".join(_HUNDREDS_VARIANT.sub(r"\1صد", text).replace("\u200c", " ").split())
    if text == "صفر":
        return 0
    parts = text.split(" و ")
    total, previous_scale = 0, max(_SCALES.values()) + 1
    pending: list[str] = []
    for part in parts:
        words = part.split()
        if words and words[-1] in _SCALES:
            scale = _SCALES[words[-1]]
            multiplier = 1 if part == "هزار" and not pending else _below_thousand(
                [*pending, " ".join(words[:-1])],
            )
            if scale >= previous_scale:
                raise FieldParseError("invalid_number_scale_order")
            total += multiplier * scale
            previous_scale = scale
            pending.clear()
        else:
            pending.append(part)
    return total + (_below_thousand(pending) if pending else 0)


def parse_amount(text: str, *, written: bool = False, label_unit: Currency | None = None) -> Amount:
    """Parse a complete integer amount. Currency must come from explicit evidence."""
    text = normalize_persian(text).normalized
    if label_unit not in (None, "rial", "toman"):
        raise FieldParseError("unsupported_currency", ambiguous=True)
    suffix = re.fullmatch(r"(.*?)(ریال|تومان)", text)
    if suffix:
        text, unit_text = suffix[1].strip(), suffix[2]
        unit = CURRENCY_NAMES[unit_text]
        if label_unit is not None and label_unit != unit:
            raise FieldParseError("conflicting_currency", ambiguous=True)
    elif label_unit is not None:
        unit = label_unit
    else:
        raise FieldParseError("currency_required", ambiguous=True)
    if written:
        value = parse_persian_number(text)
    else:
        if not re.fullmatch(r"[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+", text):
            raise FieldParseError("invalid_integer_amount")
        digits = text.replace(",", "").lstrip("0") or "0"
        if len(digits) > 19:
            raise FieldParseError("amount_out_of_range")
        value = int(digits)
    amount = Amount(value, unit)
    if amount.rials > _MAX_RIALS:
        raise FieldParseError("amount_out_of_range")
    return amount


def parse_solar_hijri_date(text: str, *, calendar_is_solar: bool = False) -> SolarHijriDate:
    """Validate year-first dates within the project's modern Solar Hijri range."""
    text = normalize_persian(text).normalized
    for marker in SOLAR_MARKERS:
        if text.startswith(marker + " "):
            text = text[len(marker):].lstrip()
            calendar_is_solar = True
            break
        if text.endswith(" " + marker):
            text = text[: -len(marker)].rstrip()
            calendar_is_solar = True
            break
    match = _DATE.fullmatch(text)
    if match is None:
        ambiguous = _DATE_TRIPLE.fullmatch(text) is not None and not re.match(r"^[0-9]{4}\s*[./-]", text)
        raise FieldParseError("date_order_or_century" if ambiguous else "invalid_date_format", ambiguous=ambiguous)
    if not calendar_is_solar:
        raise FieldParseError("calendar_required", ambiguous=True)
    year, month, day = int(match[1]), int(match[3]), int(match[4])
    if not 1300 <= year <= 1499:
        raise FieldParseError("unsupported_solar_hijri_year", ambiguous=True)
    if not 1 <= month <= 12:
        raise FieldParseError("invalid_date_month")
    # ICU's 33-year rule has no correction entries in this bounded modern range.
    leap = (25 * year + 11) % 33 < 8
    max_day = 31 if month <= 6 else 30 if month < 12 else 29 + leap
    if not 1 <= day <= max_day:
        raise FieldParseError("invalid_date_day")
    return SolarHijriDate(year, month, day)
