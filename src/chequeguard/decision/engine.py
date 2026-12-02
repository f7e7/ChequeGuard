"""Deterministic fusion of already collected evidence; does not initialize models."""

import math
import re
from hashlib import sha256
from typing import TYPE_CHECKING, Iterable, Literal

from chequeguard.core.normalization import normalize_persian
from chequeguard.extraction import Amount, FieldName, FieldParseError, Validation, extract_fields, parse_field_value
from chequeguard.extraction.fields import FieldValue
from chequeguard.multimodal.clip_analyzer import prepare_clip_text

from .models import (
    AmountCrossCheck, Calibration, Classification, ComparisonStatus, Conflict, ContextStatus, DecisionResult,
    EvidenceSource, FieldComparison, Submission, SubmittedEvidence, VerifiedSemanticConflict,
)

if TYPE_CHECKING:
    from chequeguard.multimodal.blip_captioner import CaptionReport
    from chequeguard.multimodal.clip_analyzer import ClipReport
    from chequeguard.ocr import OCRDocument

POLICY_VERSION = "full-evidence-v1"
# Stage 9's extraction guard for experimental comparisons, not a calibrated error probability.
_EXPERIMENTAL_OCR_FLOOR = 0.80
_CONFLICTS = {
    FieldName.DOCUMENT_TYPE: Conflict.DOCUMENT_TYPE,
    FieldName.AMOUNT_NUMERIC: Conflict.AMOUNT,
    FieldName.AMOUNT_IN_WORDS: Conflict.AMOUNT_IN_WORDS,
    FieldName.DATE: Conflict.DATE,
    FieldName.RECIPIENT: Conflict.RECIPIENT,
    FieldName.ISSUER: Conflict.ISSUER_OR_BANK,
    FieldName.BANK_NAME: Conflict.ISSUER_OR_BANK,
}


def _submitted(field: FieldName, submission: Submission) -> SubmittedEvidence:
    raw = submission.fields.get(field)
    if raw is None or not normalize_persian(raw).normalized:
        return SubmittedEvidence(raw, None, Validation.MISSING, "no_submitted_value")
    try:
        value = parse_field_value(field, raw, label_unit=submission.currency,
                                  calendar_is_solar=submission.date_is_solar_hijri)
    except FieldParseError as exc:
        status = Validation.AMBIGUOUS if exc.ambiguous else Validation.INVALID
        return SubmittedEvidence(raw, None, status, str(exc))
    return SubmittedEvidence(raw, value, Validation.VALID, "validated")


def _compare(left: FieldValue | None, right: FieldValue | None) -> ComparisonStatus:
    if left is None or right is None:
        return ComparisonStatus.UNRESOLVED
    if isinstance(left, Amount) and isinstance(right, Amount):
        return ComparisonStatus.EQUAL if left.rials == right.rials else ComparisonStatus.DIFFERENT
    return ComparisonStatus.EQUAL if left == right else ComparisonStatus.DIFFERENT


def _cross_check(
    source: Literal["image", "submission"], values: Iterable[FieldValue | None],
) -> AmountCrossCheck:
    numeric, written = (value.rials if isinstance(value, Amount) else None for value in values)
    status = (ComparisonStatus.UNRESOLVED if numeric is None or written is None else
              ComparisonStatus.EQUAL if numeric == written else ComparisonStatus.DIFFERENT)
    return AmountCrossCheck(source, numeric, written, status)


def _clip_evidence(
    report: "ClipReport | None", image_sha: str, text_sha: str | None, calibration: Calibration | None,
) -> tuple[EvidenceSource, float | None, ContextStatus, str | None]:
    if report is None:
        return EvidenceSource("clip", "unavailable"), None, ContextStatus.UNAVAILABLE, None
    identity = (report.channel, report.vision_id, report.vision_revision, report.text_id, report.text_revision)
    if report.image_sha256 != image_sha:
        return EvidenceSource("clip", "rejected", identity), None, ContextStatus.UNAVAILABLE, "clip_image_mismatch"
    # All matching entries must be unambiguous. Never choose the largest candidate score.
    candidates = [score for score in report.scores if text_sha is not None and score.text_sha256 == text_sha]
    if len(candidates) != 1:
        return EvidenceSource("clip", "rejected", identity), None, ContextStatus.UNAVAILABLE, "clip_submission_binding_failed"
    cosine = candidates[0].cosine_similarity
    if not math.isfinite(cosine) or not -1 <= cosine <= 1:
        return EvidenceSource("clip", "rejected", identity), None, ContextStatus.UNAVAILABLE, "clip_invalid_cosine"
    if calibration is not None and calibration.clip_identity != identity:
        return EvidenceSource("clip", "rejected", identity), None, ContextStatus.UNAVAILABLE, "clip_outside_calibration"
    if calibration is None:
        context = ContextStatus.UNCALIBRATED
    elif cosine < calibration.clip_concern_below:
        context = ContextStatus.CONCERN
    elif cosine >= calibration.clip_support_at_or_above:
        context = ContextStatus.SUPPORTS
    else:
        context = ContextStatus.INDETERMINATE
    return EvidenceSource("clip", "used", identity), cosine, context, None


def decide(
    image_sha256: str, submission: Submission, *, ocr: "OCRDocument | None" = None,
    clip: "ClipReport | None" = None, blip: "CaptionReport | None" = None,
    calibration: Calibration | None = None, semantic_review: VerifiedSemanticConflict | None = None,
) -> DecisionResult:
    """Apply the full profile; missing or misbound artifacts never supply positive evidence."""
    if not re.fullmatch(r"[0-9a-f]{64}", image_sha256):
        raise ValueError("Expected the lowercase SHA-256 of the source image")
    text = prepare_clip_text(submission.description)
    text_sha = sha256(text.encode("utf-8")).hexdigest() if text else None
    sources: list[EvidenceSource] = [EvidenceSource("submission", "used")]
    warnings: list[str] = []
    missing: list[str] = []
    conflicts: list[Conflict] = []
    extraction = None
    if ocr is None:
        sources.append(EvidenceSource("ocr", "unavailable"))
    else:
        identity = (ocr.detector, ocr.recognizer, ocr.profile, ocr.variant)
        floor = _EXPERIMENTAL_OCR_FLOOR if calibration is None else calibration.ocr_confidence_floor
        if ocr.image_sha256 != image_sha256:
            warnings.append("ocr_image_mismatch")
        elif calibration is not None and calibration.ocr_identity != identity:
            warnings.append("ocr_outside_calibration")
        else:
            try:
                extraction = extract_fields(ocr.regions, confidence_floor=floor)
            except ValueError:
                warnings.append("ocr_regions_invalid")
        sources.append(EvidenceSource("ocr", "used" if extraction is not None else "rejected", identity))
    if extraction is None or not ocr or not ocr.regions:
        missing.append("ocr")

    fields: list[FieldComparison] = []
    image_values: dict[FieldName, FieldValue | None] = {}
    submitted_values: dict[FieldName, FieldValue | None] = {}
    for field in FieldName:
        image = extraction.fields[field] if extraction is not None else None
        supplied = _submitted(field, submission)
        image_value = image.normalized_value if image is not None and image.status == Validation.VALID else None
        submitted_value = supplied.normalized_value if supplied.status == Validation.VALID else None
        image_values[field] = image_value
        submitted_values[field] = submitted_value
        status = _compare(image_value, submitted_value)
        fields.append(FieldComparison(field, image, supplied, status))
        if image_value is None:
            missing.append(f"image.{field.value}")
        if submitted_value is None:
            missing.append(f"submission.{field.value}")
        if status == ComparisonStatus.DIFFERENT:
            conflicts.append(_CONFLICTS[field])

    amount_fields = (FieldName.AMOUNT_NUMERIC, FieldName.AMOUNT_IN_WORDS)
    cross_checks = (_cross_check("image", (image_values[key] for key in amount_fields)),
                    _cross_check("submission", (submitted_values[key] for key in amount_fields)))
    for check in cross_checks:
        if check.status == ComparisonStatus.DIFFERENT:
            conflicts.append(Conflict.AMOUNT_IN_WORDS)

    if text_sha is None:
        missing.append("submission.description")
    clip_source, cosine, context, clip_warning = _clip_evidence(clip, image_sha256, text_sha, calibration)
    sources.append(clip_source)
    if clip_warning:
        warnings.append(clip_warning)
    if context == ContextStatus.UNAVAILABLE:
        missing.append("clip")
    elif context == ContextStatus.UNCALIBRATED:
        warnings.append("clip_cosine_uncalibrated")
    elif context in {ContextStatus.CONCERN, ContextStatus.INDETERMINATE}:
        warnings.append(f"clip_context_{context.value}")

    caption = None
    if blip is None:
        sources.append(EvidenceSource("blip", "unavailable"))
    else:
        caption_identity = (blip.model_id, blip.revision, blip.max_new_tokens)
        identity_str = (blip.model_id, blip.revision, str(blip.max_new_tokens))
        if blip.image_sha256 != image_sha256:
            warnings.append("blip_image_mismatch")
        elif calibration is not None and calibration.blip_identity != caption_identity:
            warnings.append("blip_outside_calibration")
        elif not blip.caption.strip() or not 1 <= blip.generated_tokens <= blip.max_new_tokens:
            warnings.append("blip_invalid_caption")
        else:
            caption = blip.caption
            warnings.append("blip_caption_unverified_context_only")
            if blip.hit_token_limit:
                warnings.append("blip_caption_may_be_incomplete")
            if context in {ContextStatus.CONCERN, ContextStatus.INDETERMINATE}:
                warnings.append("blip_cannot_resolve_clip_context")
        sources.append(EvidenceSource("blip", "used" if caption is not None else "rejected", identity_str))
    if caption is None:
        missing.append("blip")

    if semantic_review is not None:
        if text_sha is not None and (semantic_review.image_sha256, semantic_review.text_sha256) == (image_sha256, text_sha):
            sources.append(EvidenceSource("independent_review", "used", (semantic_review.review_ref,)))
            conflicts.append(Conflict.SEMANTIC)
        else:
            sources.append(EvidenceSource("independent_review", "rejected", (semantic_review.review_ref,)))
            warnings.append("semantic_review_binding_failed")
            semantic_review = None

    if calibration is None:
        warnings.append("no_validated_acceptance_profile")
    if conflicts:
        label, rationale = Classification.INCONSISTENT, "supported_conflict"
        disagreements = [field.field.value for field in fields if field.status == ComparisonStatus.DIFFERENT]
        disagreements += [f"{item.source} numeric vs written amount" for item in cross_checks
                          if item.status == ComparisonStatus.DIFFERENT]
        if semantic_review is not None:
            disagreements.append(f"independent semantic review ({semantic_review.review_ref})")
        explanation = "Confirmed differences: " + ", ".join(disagreements) + "."
    elif missing:
        label, rationale = Classification.UNCERTAIN, "insufficient_evidence"
        explanation = "Required evidence was missing, unreadable, invalid, or rejected."
    elif calibration is None:
        label, rationale = Classification.UNCERTAIN, "uncalibrated"
        explanation = "Required fields agree, but no validated acceptance profile is configured."
    elif context != ContextStatus.SUPPORTS:
        label, rationale = Classification.UNCERTAIN, "context_review"
        explanation = "Required fields agree, but CLIP context did not reach validated support. Review the image and text."
    else:
        label, rationale = Classification.CONSISTENT, "sufficient_evidence"
        explanation = "No inconsistency detected within the checked fields and calibrated context."
    if missing:
        conflicts.append(Conflict.MISSING_EVIDENCE)
    return DecisionResult(
        label, tuple(dict.fromkeys(conflicts)), tuple(sources), tuple(fields), cross_checks, rationale,
        label == Classification.UNCERTAIN or bool(missing) or calibration is None or context != ContextStatus.SUPPORTS
        or "blip_caption_may_be_incomplete" in warnings,
        explanation, tuple(warnings), tuple(missing), image_sha256, text_sha, cosine, context, caption,
        semantic_review, POLICY_VERSION, calibration,
    )
