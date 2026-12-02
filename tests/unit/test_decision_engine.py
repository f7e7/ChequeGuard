"""Deterministic decisions with realistic OCR regions and mocked model artifacts."""

from dataclasses import replace
from hashlib import sha256
import unittest

from chequeguard.decision import Calibration, Classification, ComparisonStatus, Conflict, ContextStatus
from chequeguard.decision import Submission, VerifiedSemanticConflict, decide
from chequeguard.extraction import FieldName, Validation
from chequeguard.multimodal.blip_captioner import CaptionReport
from chequeguard.multimodal.clip_analyzer import ClipReport, ClipScore, prepare_clip_text
from chequeguard.ocr import OCRDocument, OCRRegion

IMAGE_SHA = "a" * 64
DESCRIPTION = "چک تمرینی برای خرید تجهیزات"
OCR_ID = ("test-detector", "test-recognizer", "test-profile", "rgb")
CLIP_ID = ("test-channel", "test-vision", "test-vision-rev", "test-text", "test-text-rev")
BLIP_ID = ("test-blip", "test-blip-rev", 16)
# Deliberate fixtures, never a deployed calibration.
CALIBRATION = Calibration("tests-v1", "synthetic test fixture", OCR_ID, CLIP_ID, BLIP_ID, .90, .10, .25)
FIELDS = {
    FieldName.DOCUMENT_TYPE: "چک",
    FieldName.AMOUNT_NUMERIC: "۱۰۰ تومان",
    FieldName.AMOUNT_IN_WORDS: "هزار ریال",
    FieldName.DATE: "۱۴۰۳/۰۱/۲۹",
    FieldName.RECIPIENT: "گیرنده خیالی",
    FieldName.ISSUER: "ناشر تمرینی",
    FieldName.BANK_NAME: "بانک خیالی",
}
LABELS = ("نوع سند", "مبلغ عددی", "مبلغ به حروف", "تاریخ شمسی", "گیرنده", "صادرکننده", "بانک")


def ocr_fixture(lines, digest=IMAGE_SHA):
    regions = []
    for i, (text, score) in enumerate(lines):
        y = float(i * 35)
        poly = ((10., y), (400., y), (400., y + 20), (10., y + 20))
        regions.append(OCRRegion(i, text, score, poly, poly, 0., "{}"))
    detector, recognizer, profile, variant = OCR_ID
    return OCRDocument(digest, profile, variant, detector, recognizer, tuple(regions), "{}", 0., 0., 0)


def clip_fixture(description, score=.31, digest=IMAGE_SHA):
    text_sha = sha256(prepare_clip_text(description).encode()).hexdigest()
    return ClipReport(*CLIP_ID, digest, (ClipScore(0, score, 10, False, 0., text_sha),), 0., 0., False, 0.)


def blip_fixture(digest=IMAGE_SHA, text="a card with writing"):
    model, rev, limit = BLIP_ID
    return CaptionReport(model, rev, digest, text, limit, 8, False, False, 0., 0., 0., 0.)


def good_evidence():
    image_values = ["چك", "۱٬۰۰۰ ریال", "یک هزار ریال", "١٤٠٣-٠١-٢٩", "گيرنده خيالي", "ناشر تمرینی", "بانك خيالي"]
    ocr = ocr_fixture(((f"{label}: {value}", .95) for label, value in zip(LABELS, image_values, strict=True)))
    return dict(ocr=ocr, clip=clip_fixture(DESCRIPTION), blip=blip_fixture(), calibration=CALIBRATION)


class DecisionTests(unittest.TestCase):
    def evaluate(self, fields=None, **changes):
        evidence = good_evidence() | changes
        return decide(IMAGE_SHA, Submission(FIELDS if fields is None else fields, DESCRIPTION, date_is_solar_hijri=True),
                      **evidence)

    def test_sufficient_calibrated_match_and_provenance(self):
        result = self.evaluate()
        self.assertEqual(result.classification, Classification.CONSISTENT)
        self.assertFalse(result.review_required)
        self.assertFalse(result.conflict_categories)
        self.assertTrue(all(compare.status == ComparisonStatus.EQUAL for compare in result.field_results))
        amount = result.field_results[1]
        self.assertEqual(amount.image.sources[0].region_index, 1)
        self.assertIn("۱٬۰۰۰", amount.image.original_text[0])
        self.assertEqual(amount.submitted.original, "۱۰۰ تومان")
        self.assertEqual(amount.image.normalized_value.rials, amount.submitted.normalized_value.rials)
        self.assertTrue(all(check.numeric_rials == check.written_rials == 1000 for check in result.amount_cross_checks))

    def test_each_exact_category_beats_model_support(self):
        for field, new, category in (
            (FieldName.AMOUNT_NUMERIC, "۹۰۰ ریال", Conflict.AMOUNT),
            (FieldName.AMOUNT_IN_WORDS, "نهصد ریال", Conflict.AMOUNT_IN_WORDS),
            (FieldName.DATE, "۱۴۰۳/۱/۳۰", Conflict.DATE),
            (FieldName.RECIPIENT, "گیرنده دیگر", Conflict.RECIPIENT),
            (FieldName.ISSUER, "ناشر دیگر", Conflict.ISSUER_OR_BANK),
            (FieldName.BANK_NAME, "بانک دیگر", Conflict.ISSUER_OR_BANK),
            (FieldName.DOCUMENT_TYPE, "رسید", Conflict.DOCUMENT_TYPE),
        ):
            with self.subTest(field=field):
                result = self.evaluate(FIELDS | {field: new}, clip=clip_fixture(DESCRIPTION, .99))
                self.assertEqual(result.classification, Classification.INCONSISTENT)
                self.assertIn(category, result.conflict_categories)
                self.assertEqual([x.field for x in result.field_results if x.status == ComparisonStatus.DIFFERENT], [field])

    def test_internal_mismatch_even_when_corresponding_fields_match(self):
        fields = FIELDS | {FieldName.AMOUNT_IN_WORDS: "نهصد ریال"}
        regions = [(f"{label}: {fields[field]}", .95) for label, field in zip(LABELS, FieldName, strict=True)]
        result = self.evaluate(fields, ocr=ocr_fixture(regions))
        self.assertTrue(all(field.status == ComparisonStatus.EQUAL for field in result.field_results))
        self.assertEqual(result.conflict_categories, (Conflict.AMOUNT_IN_WORDS,))
        self.assertTrue(all(check.status == ComparisonStatus.DIFFERENT for check in result.amount_cross_checks))

    def test_known_conflict_survives_missing_models_other_fields_and_calibration(self):
        fields = FIELDS | {FieldName.BANK_NAME: "بانک دیگر"}
        fields.pop(FieldName.DATE)
        result = self.evaluate(fields, clip=None, blip=None, calibration=None)
        self.assertEqual(result.classification, Classification.INCONSISTENT)
        self.assertTrue(result.review_required)
        self.assertEqual(result.conflict_categories, (Conflict.ISSUER_OR_BANK, Conflict.MISSING_EVIDENCE))
        self.assertEqual(result.missing_evidence, ("submission.date", "clip", "blip"))

    def test_no_ocr_cannot_be_filled_from_caption_or_clip(self):
        result = self.evaluate(ocr=None, blip=blip_fixture(text=DESCRIPTION))
        self.assertEqual(result.classification, Classification.UNCERTAIN)
        self.assertIn("ocr", result.missing_evidence)
        self.assertEqual(result.conflict_categories, (Conflict.MISSING_EVIDENCE,))
        self.assertEqual(len([v for v in result.missing_evidence if v.startswith("image.")]), len(FieldName))

    def test_unreadable_low_confidence_and_competing_ocr_do_not_confirm_mismatch(self):
        for text, confidence, extra, status in (
            ("تاریخ شمسی: ناخوانا", .95, (), Validation.AMBIGUOUS),
            ("تاریخ شمسی: ۱۴۰۳/۰۱/۳۰", .85, (), Validation.LOW_CONFIDENCE),
            ("تاریخ شمسی: ۱۴۰۳/۰۱/۳۰", .95, (("تاریخ شمسی: ۱۴۰۳/۰۱/۲۹", .98),), Validation.AMBIGUOUS),
        ):
            with self.subTest(status=status, text=text):
                other = [(r.text, r.confidence) for r in good_evidence()["ocr"].regions if r.index != 3]
                result = self.evaluate(ocr=ocr_fixture([*other, (text, confidence), *extra]))
                self.assertEqual(result.classification, Classification.UNCERTAIN)
                self.assertEqual(result.field_results[3].image.status, status)
                self.assertNotIn(Conflict.DATE, result.conflict_categories)

    def test_invalid_submitted_date_or_currency_are_unresolved(self):
        result = self.evaluate(FIELDS | {FieldName.AMOUNT_NUMERIC: "１００", FieldName.DATE: "۱۴۰۳/۱۳/۱"})
        self.assertEqual(result.classification, Classification.UNCERTAIN)
        self.assertIn("submission.amount_numeric", result.missing_evidence)
        self.assertIn("submission.date", result.missing_evidence)

    def test_low_or_gray_clip_means_review_even_with_plausible_caption(self):
        for score, expected in ((.09, ContextStatus.CONCERN), (.10, ContextStatus.INDETERMINATE),
                                (.249, ContextStatus.INDETERMINATE), (.25, ContextStatus.SUPPORTS)):
            with self.subTest(score=score):
                result = self.evaluate(clip=clip_fixture(DESCRIPTION, score), blip=blip_fixture(text="a cheque"))
                self.assertEqual(result.clip_context, expected)
                if expected != ContextStatus.SUPPORTS:
                    self.assertEqual(result.classification, Classification.UNCERTAIN)
                    self.assertIn("blip_cannot_resolve_clip_context", result.warnings)
                else:
                    self.assertEqual(result.classification, Classification.CONSISTENT)
                self.assertNotIn(Conflict.SEMANTIC, result.conflict_categories)

    def test_caption_hallucination_or_token_cap_never_acts_as_a_verdict(self):
        bad = replace(blip_fixture(text="a car race"), generated_tokens=16, hit_token_limit=True)
        result = self.evaluate(blip=bad)
        self.assertEqual(result.classification, Classification.CONSISTENT)
        self.assertEqual(result.blip_caption, "a car race")
        self.assertTrue(result.review_required)
        self.assertIn("blip_caption_may_be_incomplete", result.warnings)
        self.assertIn("blip_caption_unverified_context_only", result.warnings)

    def test_reviewed_semantic_conflict_wins_even_with_high_similarity(self):
        review = VerifiedSemanticConflict(IMAGE_SHA, sha256(DESCRIPTION.encode()).hexdigest(), "review/001",
                                          "Image is an equipment-return record, not a purchase record.")
        result = self.evaluate(semantic_review=review)
        self.assertEqual(result.classification, Classification.INCONSISTENT)
        self.assertEqual(result.conflict_categories, (Conflict.SEMANTIC,))
        self.assertEqual(result.semantic_review.explanation, review.explanation)
        stale = self.evaluate(semantic_review=replace(review, text_sha256="b" * 64))
        self.assertNotIn(Conflict.SEMANTIC, stale.conflict_categories)
        self.assertIn("semantic_review_binding_failed", stale.warnings)

    def test_uncalibrated_complete_evidence_is_not_an_acceptance(self):
        result = self.evaluate(calibration=None)
        self.assertEqual(result.classification, Classification.UNCERTAIN)
        self.assertEqual(result.clip_context, ContextStatus.UNCALIBRATED)
        self.assertEqual(result.clip_cosine, .31)
        self.assertFalse(result.missing_evidence)

    def test_stale_malformed_or_wrong_profile_artifacts_are_excluded(self):
        evidence = good_evidence()
        same = evidence["clip"].scores[0]
        for changed, warning in (
            ({"ocr": replace(evidence["ocr"], image_sha256="b"*64)}, "ocr_image_mismatch"),
            ({"ocr": replace(evidence["ocr"], variant="gray")}, "ocr_outside_calibration"),
            ({"clip": clip_fixture("other text")}, "clip_submission_binding_failed"),
            ({"clip": replace(evidence["clip"], scores=(same, replace(same, candidate_index=1)))},
             "clip_submission_binding_failed"),
            ({"clip": clip_fixture(DESCRIPTION, float("nan"))}, "clip_invalid_cosine"),
            ({"clip": replace(evidence["clip"], text_revision="unknown")}, "clip_outside_calibration"),
            ({"blip": blip_fixture("b"*64)}, "blip_image_mismatch"),
            ({"blip": replace(evidence["blip"], revision="unknown")}, "blip_outside_calibration"),
        ):
            with self.subTest(warning=warning):
                result = self.evaluate(**changed)
                self.assertEqual(result.classification, Classification.UNCERTAIN)
                self.assertIn(warning, result.warnings)

    def test_validated_profile_rejects_unspecified_and_crossed_thresholds(self):
        with self.assertRaises(ValueError):
            replace(CALIBRATION, validation_ref=" ")
        with self.assertRaises(ValueError):
            replace(CALIBRATION, clip_concern_below=.29)
