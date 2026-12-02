"""Extract labelled document fields while retaining each OCR candidate."""

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from chequeguard.core.normalization import NormalizedText, normalize_persian

from .parsing import (
    CURRENCY_NAMES, SOLAR_MARKERS, Amount, Currency, FieldParseError,
    SolarHijriDate, parse_amount, parse_solar_hijri_date,
)

if TYPE_CHECKING:
    from chequeguard.ocr import OCRRegion


class FieldName(StrEnum):
    DOCUMENT_TYPE = "document_type"
    AMOUNT_NUMERIC = "amount_numeric"
    AMOUNT_IN_WORDS = "amount_in_words"
    DATE = "date"
    RECIPIENT = "recipient"
    ISSUER = "issuer"
    BANK_NAME = "bank_name"


class Validation(StrEnum):
    VALID = "valid"
    MISSING = "missing"
    AMBIGUOUS = "ambiguous"
    LOW_CONFIDENCE = "low_confidence"
    INVALID = "invalid"


FieldValue = str | Amount | SolarHijriDate
Method = Literal["inline_label", "below_label", "label_only", "document_title"]
BBox = tuple[float, float, float, float]
_LABELS = {
    "نوع سند": FieldName.DOCUMENT_TYPE,
    "مبلغ عددی": FieldName.AMOUNT_NUMERIC, "مبلغ به عدد": FieldName.AMOUNT_NUMERIC,
    "مبلغ به حروف": FieldName.AMOUNT_IN_WORDS,
    "مبلغ حروفی": FieldName.AMOUNT_IN_WORDS,
    "تاریخ": FieldName.DATE,
    **{f"تاریخ {marker}": FieldName.DATE for marker in SOLAR_MARKERS},
    "گیرنده": FieldName.RECIPIENT, "دریافت کننده": FieldName.RECIPIENT, "در وجه": FieldName.RECIPIENT,
    "صادرکننده": FieldName.ISSUER, "صادر کننده": FieldName.ISSUER,
    "بانک": FieldName.BANK_NAME, "نام بانک": FieldName.BANK_NAME,
}
_TYPES = {
    "چک": "cheque", "چک بانکی": "cheque", "چک آموزشی": "cheque",
    "رسید": "receipt", "رسید آزمایشی": "receipt", "رسید پرداخت": "receipt",
    "حواله": "voucher", "حواله تمرینی": "voucher", "حواله بانکی": "voucher",
}
_NON_TARGET_LABELS = {"شرح", "بابت", "شناسه", "شماره سند", "شناسه سند", "شماره چک"}
_UNREADABLE = {"ناخوانا", "نامشخص", "[ناخوانا]", "…", "...", "-", "--", "---"}
_UNIT_LABEL = re.compile(r"(.*?)\s*(?:\((ریال|تومان)\)|(ریال|تومان))")


@dataclass(frozen=True)
class TextEvidence:
    region_index: int
    text: NormalizedText
    confidence: float
    original_bbox: BBox


@dataclass(frozen=True)
class FieldCandidate:
    normalized_text: str
    sources: tuple[TextEvidence, ...]
    method: Method
    status: Validation
    reason: str
    parsed_value: FieldValue | None = None

    @property
    def confidence(self) -> float:
        return min(source.confidence for source in self.sources)


@dataclass(frozen=True)
class FieldEvidence:
    field: FieldName
    status: Validation
    normalized_value: FieldValue | None
    candidates: tuple[FieldCandidate, ...]
    reason: str

    @property
    def confidence(self) -> float | None:
        live = tuple(candidate for candidate in self.candidates if candidate.status != Validation.MISSING)
        return min((candidate.confidence for candidate in live or self.candidates), default=None)

    @property
    def sources(self) -> tuple[TextEvidence, ...]:
        by_index = {source.region_index: source for candidate in self.candidates for source in candidate.sources}
        return tuple(by_index[index] for index in sorted(by_index))

    @property
    def original_text(self) -> tuple[str, ...]:
        return tuple(source.text.original for source in self.sources)

    @property
    def methods(self) -> tuple[Method, ...]:
        return tuple(dict.fromkeys(candidate.method for candidate in self.candidates))


class AmountAgreementStatus(StrEnum):
    MATCH = "match"
    MISMATCH = "mismatch"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class AmountAgreement:
    status: AmountAgreementStatus
    numeric_rials: int | None
    written_rials: int | None


@dataclass(frozen=True)
class ExtractionResult:
    fields: Mapping[FieldName, FieldEvidence]
    amount_agreement: AmountAgreement


@dataclass(frozen=True)
class _Anchor:
    field: FieldName
    source: TextEvidence
    inline_text: str
    unit: Currency | None = None
    solar: bool = False


def _anchor(source: TextEvidence) -> _Anchor | None:
    label, _, value = source.text.normalized.partition(":")
    label = " ".join(label.replace("\u200c", " ").split())
    unit = None
    unit_match = _UNIT_LABEL.fullmatch(label)
    if unit_match and _LABELS.get(unit_match[1].strip()) in {FieldName.AMOUNT_NUMERIC, FieldName.AMOUNT_IN_WORDS}:
        label = unit_match[1].strip()
        unit = CURRENCY_NAMES[unit_match[2] or unit_match[3]]
    field = _LABELS.get(label)
    if field is None:
        return None
    return _Anchor(field, source, value.strip(), unit, field == FieldName.DATE and label != "تاریخ")


def _is_value_below(label: TextEvidence, value: TextEvidence) -> bool:
    left, top, right, bottom = label.original_bbox
    vleft, vtop, vright, vbottom = value.original_bbox
    h = bottom - top
    min_width = min(right - left, vright - vleft)
    overlap = min(right, vright) - max(left, vleft)
    if h <= 0 or min_width <= 0 or vbottom <= vtop:
        return False
    return (
        vtop + vbottom > top + bottom + h
        and -0.5 * h <= vtop - bottom <= 2.5 * h
        and abs(right - vright) <= 1.5 * h
        and overlap >= 0.5 * min_width
    )


def _parse_candidate(
    field: FieldName, text: str, sources: tuple[TextEvidence, ...], method: Method,
    confidence_floor: float, *, unit: Currency | None = None, solar: bool = False, shared: bool = False,
) -> FieldCandidate:
    def result(status: Validation, reason: str, value: FieldValue | None = None) -> FieldCandidate:
        return FieldCandidate(text, sources, method, status, reason, value)

    if not text:
        return result(Validation.MISSING, "no_value_at_anchor")
    if shared:
        return result(Validation.AMBIGUOUS, "value_shared_by_multiple_fields")
    if any(source.confidence < confidence_floor for source in sources):
        return result(Validation.LOW_CONFIDENCE, "ocr_confidence_below_floor")
    try:
        value = parse_field_value(field, text, label_unit=unit, calendar_is_solar=solar)
    except FieldParseError as exc:
        return result(Validation.AMBIGUOUS if exc.ambiguous else Validation.INVALID, str(exc))
    return result(Validation.VALID, "validated", value)


def parse_field_value(
    field: FieldName, text: str, *, label_unit: Currency | None = None, calendar_is_solar: bool = False,
) -> FieldValue:
    """Use the same strict value grammar for OCR candidates and independent submissions."""
    text = normalize_persian(text).normalized
    if text in _UNREADABLE or "?" in text or "\ufffd" in text:
        raise FieldParseError("unreadable_value", ambiguous=True)
    if field in {FieldName.AMOUNT_NUMERIC, FieldName.AMOUNT_IN_WORDS}:
        return parse_amount(text, written=field == FieldName.AMOUNT_IN_WORDS, label_unit=label_unit)
    if field == FieldName.DATE:
        return parse_solar_hijri_date(text, calendar_is_solar=calendar_is_solar)
    if field == FieldName.DOCUMENT_TYPE:
        if text not in _TYPES:
            raise FieldParseError("unrecognized_document_type", ambiguous=True)
        return _TYPES[text]
    if not any(char.isalpha() for char in text) or not all(char.isalpha() or char in " \u200c-." for char in text):
        raise FieldParseError("invalid_name_characters")
    return text


def _resolve(field: FieldName, candidates: tuple[FieldCandidate, ...]) -> FieldEvidence:
    live = tuple(candidate for candidate in candidates if candidate.status != Validation.MISSING)
    if not live:
        reason = "no_value_at_anchor" if candidates else "no_anchor_or_title"
        return FieldEvidence(field, Validation.MISSING, None, candidates, reason)
    first = live[0]
    if len(live) == 1 or all(
        item.status == Validation.VALID and item.parsed_value == first.parsed_value for item in live
    ):
        return FieldEvidence(field, first.status, first.parsed_value, candidates, first.reason)
    if all(item.status == Validation.LOW_CONFIDENCE for item in live):
        return FieldEvidence(field, Validation.LOW_CONFIDENCE, None, candidates, "all_candidates_below_floor")
    return FieldEvidence(field, Validation.AMBIGUOUS, None, candidates, "competing_field_candidates")


def _amount_agreement(fields: Mapping[FieldName, FieldEvidence]) -> AmountAgreement:
    numeric = fields[FieldName.AMOUNT_NUMERIC].normalized_value
    written = fields[FieldName.AMOUNT_IN_WORDS].normalized_value
    a, b = (numeric.rials if isinstance(numeric, Amount) else None, written.rials if isinstance(written, Amount) else None)
    status = AmountAgreementStatus.UNRESOLVED if a is None or b is None else (
        AmountAgreementStatus.MATCH if a == b else AmountAgreementStatus.MISMATCH
    )
    return AmountAgreement(status, a, b)


def extract_fields(regions: Iterable["OCRRegion"], *, confidence_floor: float = 0.80) -> ExtractionResult:
    """Use explicit anchors within a single OCR document and never choose by score."""
    if not 0 <= confidence_floor <= 1:
        raise ValueError("confidence_floor must be between zero and one")
    sources = tuple(sorted((
        TextEvidence(r.index, normalize_persian(r.text), r.confidence, r.original_bbox) for r in regions
    ), key=lambda source: source.region_index))
    if len({s.region_index for s in sources}) != len(sources):
        raise ValueError("OCR region indices must be unique within a document")
    if any(not 0 <= s.confidence <= 1 or not all(map(math.isfinite, s.original_bbox)) for s in sources):
        raise ValueError("Invalid OCR confidence or coordinates")
    anchors, titles, possible_values = [], [], []
    for source in sources:
        anchor = _anchor(source)
        if anchor is not None:
            anchors.append(anchor)
        elif source.text.normalized in _TYPES:
            titles.append(source)
            # A bare type may also be the value under an explicit `نوع سند` label.
            possible_values.append(source)
        elif source.text.normalized.partition(":")[0].strip() not in _NON_TARGET_LABELS and source.text.normalized:
            possible_values.append(source)

    neighbors: dict[int, tuple[TextEvidence, ...]] = {}
    owners: dict[int, set[FieldName]] = defaultdict(set)
    for anchor in anchors:
        if not anchor.inline_text:
            values = tuple(s for s in possible_values if (
                (s.text.normalized not in _TYPES or anchor.field == FieldName.DOCUMENT_TYPE)
                and _is_value_below(anchor.source, s)
            ))
            neighbors[anchor.source.region_index] = values
            for source in values:
                owners[source.region_index].add(anchor.field)

    found: dict[FieldName, list[FieldCandidate]] = defaultdict(list)
    for anchor in anchors:
        candidates = found[anchor.field]
        nearby = neighbors.get(anchor.source.region_index, ())
        if anchor.inline_text or not nearby:
            candidates.append(_parse_candidate(
                anchor.field, anchor.inline_text, (anchor.source,),
                "inline_label" if anchor.inline_text else "label_only", confidence_floor,
                unit=anchor.unit, solar=anchor.solar,
            ))
        else:
            for source in nearby:
                candidates.append(_parse_candidate(
                    anchor.field, source.text.normalized, (anchor.source, source), "below_label", confidence_floor,
                    unit=anchor.unit, solar=anchor.solar, shared=len(owners[source.region_index]) > 1,
                ))
    for source in titles:
        if source.region_index not in owners:
            found[FieldName.DOCUMENT_TYPE].append(_parse_candidate(
                FieldName.DOCUMENT_TYPE, source.text.normalized, (source,), "document_title", confidence_floor,
            ))
    fields = MappingProxyType({field: _resolve(field, tuple(found[field])) for field in FieldName})
    return ExtractionResult(fields, _amount_agreement(fields))
