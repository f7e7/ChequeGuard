"""Contracts for the Stage 12 decision policy and its evidence audit trail."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from chequeguard.extraction import FieldEvidence, FieldName, Validation
from chequeguard.extraction.fields import FieldValue
from chequeguard.extraction.parsing import Currency


class Classification(StrEnum):
    CONSISTENT = "consistent"
    INCONSISTENT = "inconsistent"
    UNCERTAIN = "uncertain"


class Conflict(StrEnum):
    DOCUMENT_TYPE = "document_type_mismatch"
    AMOUNT = "amount_mismatch"
    AMOUNT_IN_WORDS = "amount_in_words_mismatch"
    DATE = "date_mismatch"
    RECIPIENT = "recipient_mismatch"
    ISSUER_OR_BANK = "issuer_or_bank_mismatch"
    SEMANTIC = "semantic_mismatch"
    MISSING_EVIDENCE = "missing_or_unreadable_evidence"


class ComparisonStatus(StrEnum):
    EQUAL = "equal"
    DIFFERENT = "different"
    UNRESOLVED = "unresolved"


class ContextStatus(StrEnum):
    UNAVAILABLE = "unavailable"
    UNCALIBRATED = "uncalibrated"
    CONCERN = "concern"
    INDETERMINATE = "indeterminate"
    SUPPORTS = "supports"


@dataclass(frozen=True)
class Submission:
    """Independently supplied fields and text; callers must not populate these from OCR."""

    fields: Mapping[FieldName, str]
    description: str = ""
    currency: Currency | None = None
    date_is_solar_hijri: bool = False

    def __post_init__(self) -> None:
        if self.currency not in (None, "rial", "toman"):
            raise ValueError("Invalid submitted currency declaration")


@dataclass(frozen=True)
class Calibration:
    """An externally validated profile. There is intentionally no shipped calibration."""

    profile_id: str
    validation_ref: str
    ocr_identity: tuple[str, str, str, str]  # detector, recognizer, preprocessing profile, variant
    clip_identity: tuple[str, str, str, str, str]  # channel, image id/revision, text id/revision
    blip_identity: tuple[str, str, int]  # caption model id/revision, max new tokens
    ocr_confidence_floor: float
    clip_concern_below: float
    clip_support_at_or_above: float

    def __post_init__(self) -> None:
        if not self.profile_id.strip() or not self.validation_ref.strip():
            raise ValueError("Calibration requires a versioned profile ID and validation reference")
        if (len(self.ocr_identity) != 4 or len(self.clip_identity) != 5 or len(self.blip_identity) != 3
                or not all(value.strip() for value in (*self.ocr_identity, *self.clip_identity, *self.blip_identity[:2]))
                or type(self.blip_identity[2]) is not int or self.blip_identity[2] <= 0):
            raise ValueError("Calibration requires complete stage identities")
        if not math.isfinite(self.ocr_confidence_floor) or not 0 <= self.ocr_confidence_floor <= 1:
            raise ValueError("OCR floor must be within [0, 1]")
        if not -1 <= self.clip_concern_below < self.clip_support_at_or_above <= 1:
            raise ValueError("CLIP boundaries must be ordered within [-1, 1]")


@dataclass(frozen=True)
class VerifiedSemanticConflict:
    """Independent, attributed comparison of visible content and the submitted text."""

    image_sha256: str
    text_sha256: str
    review_ref: str
    explanation: str

    def __post_init__(self) -> None:
        if not self.review_ref.strip() or not self.explanation.strip():
            raise ValueError("Semantic conflict requires attributed review and an explanation")


@dataclass(frozen=True)
class SubmittedEvidence:
    original: str | None
    normalized_value: FieldValue | None
    status: Validation
    reason: str


@dataclass(frozen=True)
class FieldComparison:
    field: FieldName
    image: FieldEvidence | None
    submitted: SubmittedEvidence
    status: ComparisonStatus


@dataclass(frozen=True)
class AmountCrossCheck:
    source: Literal["image", "submission"]
    numeric_rials: int | None
    written_rials: int | None
    status: ComparisonStatus


@dataclass(frozen=True)
class EvidenceSource:
    source: Literal["ocr", "submission", "clip", "blip", "independent_review"]
    status: Literal["used", "unavailable", "rejected"]
    provenance: tuple[str, ...] = ()


@dataclass(frozen=True)
class DecisionResult:
    classification: Classification
    conflict_categories: tuple[Conflict, ...]
    evidence_sources: tuple[EvidenceSource, ...]
    field_results: tuple[FieldComparison, ...]
    amount_cross_checks: tuple[AmountCrossCheck, ...]
    rationale: Literal["supported_conflict", "insufficient_evidence", "uncalibrated", "context_review", "sufficient_evidence"]
    review_required: bool
    explanation: str
    warnings: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    image_sha256: str
    text_sha256: str | None
    clip_cosine: float | None
    clip_context: ContextStatus
    blip_caption: str | None
    semantic_review: VerifiedSemanticConflict | None
    policy_version: str
    calibration: Calibration | None
