"""Stage 8-shaped OCR fixtures, without Paddle or model downloads."""

import unittest
from dataclasses import replace

from chequeguard.extraction import AmountAgreementStatus, FieldName, Validation, extract_fields
from chequeguard.ocr import OCRRegion


def region(index: int, text: str, *, box=(100, 100, 200, 115), confidence=0.94) -> OCRRegion:
    x, y, right, bottom = box
    polygon = ((x, y), (right, y), (right, bottom), (x, bottom))
    return OCRRegion(index, text, confidence, polygon, polygon, 1, "{}")


class FieldExtractionTests(unittest.TestCase):
    def test_extracts_all_anchored_fields_and_compares_currency(self) -> None:
        raw_recipient = "گيرنده：  كيان‌آبی"
        result = extract_fields([
            region(6, "نام بانک: نمونه‌پژوهش"), region(1, "مبلغ عددی: ۴٢٠ ریال"),
            region(0, "چك آموزشی"), region(2, "مبلغ به حروف: چهل و دو تومان"),
            region(3, "تاريخ شمسی: ۱۴۰۳/۱۲/۳۰"), region(4, raw_recipient),
            region(5, "صادرکننده: کاج‌ابر"),
        ])
        fields = result.fields
        self.assertEqual(set(fields), set(FieldName))
        self.assertTrue(all(field.status == Validation.VALID for field in fields.values()))
        self.assertEqual(fields["document_type"].normalized_value, "cheque")
        self.assertEqual(fields["bank_name"].normalized_value, "نمونه‌پژوهش")
        self.assertEqual(fields["issuer"].normalized_value, "کاج‌ابر")
        recipient = fields["recipient"]
        self.assertEqual(recipient.normalized_value, "کیان‌آبی")
        self.assertEqual(recipient.original_text, (raw_recipient,))
        self.assertEqual(recipient.sources[0].region_index, 4)
        self.assertEqual(recipient.sources[0].original_bbox, (100, 100, 200, 115))
        self.assertEqual(recipient.methods, ("inline_label",))
        self.assertEqual(result.amount_agreement.status, AmountAgreementStatus.MATCH)
        self.assertEqual((result.amount_agreement.numeric_rials, result.amount_agreement.written_rials), (420, 420))

    def test_geometric_labels_align_by_right_edge_and_never_steal_other_column(self) -> None:
        result = extract_fields([
            region(0, "گيرنده", box=(130, 10, 180, 22), confidence=0.88),
            region(1, "ابر‌کاج", box=(106, 34, 180, 52), confidence=0.94),
            region(2, "صادر کننده", box=(285, 10, 360, 22)),
            region(3, "کوه‌مه", box=(298, 34, 360, 52)),
            region(4, "بدون برچسب", box=(126, 117, 180, 127)),
        ])
        recipient = result.fields["recipient"]
        self.assertEqual(recipient.normalized_value, "ابر‌کاج")
        self.assertEqual(recipient.original_text, ("گيرنده", "ابر‌کاج"))
        self.assertEqual(recipient.confidence, 0.88)
        self.assertEqual(recipient.methods, ("below_label",))
        self.assertEqual(result.fields["issuer"].normalized_value, "کوه‌مه")

    def test_rotated_original_keeps_upright_layout_and_provenance(self):
        label = region(0, "گیرنده", box=(130, 10, 180, 22))
        value = region(1, "ابرکاج", box=(106, 34, 180, 52))
        rotated = [replace(r, original_polygon=tuple((y, 200-x) for x, y in r.processed_polygon))
                   for r in (label, value)]
        field = extract_fields(rotated).fields["recipient"]
        self.assertEqual(field.normalized_value, "ابرکاج")
        self.assertEqual(field.sources[1].original_bbox, (34, 20, 52, 94))
        self.assertEqual(field.sources[1].processed_bbox, (106, 34, 180, 52))

    def test_invalid_quadrilateral_cannot_supply_inline_evidence(self):
        source = region(0, "گیرنده: ابرکاج")
        for bad in (((1, 2),) * 4, ((float("nan"), 2),) + source.original_polygon[1:], ()):
            for key in ("processed_polygon", "original_polygon"):
                with self.assertRaises(ValueError):
                    extract_fields([replace(source, **{key: bad})])

    def test_missing_labels_or_values_do_not_fall_back_to_free_text(self) -> None:
        result = extract_fields([region(0, "گیرنده:"), region(1, "۱۴۰۴/۱/۱"), region(2, "شرح: پرداخت با حواله")])
        self.assertEqual(result.fields["recipient"].methods, ("label_only",))
        self.assertTrue(all(field.status == Validation.MISSING for field in result.fields.values()))
        self.assertEqual(result.amount_agreement.status, AmountAgreementStatus.UNRESOLVED)

    def test_multiple_candidates_are_retained_and_not_chosen_by_confidence(self) -> None:
        result = extract_fields([region(1, "گیرنده: ابرکاج", confidence=0.91), region(0, "گيرنده: بادنگار", confidence=0.99)])
        recipient = result.fields["recipient"]
        self.assertEqual(recipient.status, Validation.AMBIGUOUS)
        self.assertIsNone(recipient.normalized_value)
        self.assertEqual([x.parsed_value for x in recipient.candidates], ["بادنگار", "ابرکاج"])

    def test_shared_value_cannot_validate_two_fields(self) -> None:
        result = extract_fields([
            region(0, "گیرنده", box=(130, 10, 180, 24)),
            region(1, "صادرکننده", box=(123, 13, 184, 27)),
            region(2, "ابرکاج", box=(116, 35, 182, 50)),
        ])
        for key in ("recipient", "issuer"):
            field = result.fields[key]
            self.assertEqual((field.status, field.reason), (Validation.AMBIGUOUS, "value_shared_by_multiple_fields"))

    def test_low_confidence_anchor_propagates_and_blocks_amount_comparison(self) -> None:
        result = extract_fields([
            region(0, "مبلغ عددی (ریال)", confidence=0.4, box=(120, 10, 200, 24)),
            region(1, "۱۲۰", box=(151, 34, 200, 50)), region(2, "مبلغ به حروف: دوازده تومان"),
        ])
        field = result.fields["amount_numeric"]
        self.assertEqual(field.status, Validation.LOW_CONFIDENCE)
        self.assertEqual(field.confidence, 0.4)
        self.assertEqual(field.candidates[0].normalized_text, "120")
        self.assertIsNone(field.normalized_value)
        self.assertEqual(result.amount_agreement.status, AmountAgreementStatus.UNRESOLVED)

    def test_unreadable_values_ambiguous_calendar_and_invalid_amount(self) -> None:
        result = extract_fields([
            region(0, "صادرکننده: �برکاج"), region(1, "بانک: ؟"), region(2, "تاریخ: ۱۴۰۳/۱۲/۳۰"),
            region(3, "مبلغ عددی: ۱۲,۵ ریال"), region(4, "مبلغ به حروف: ده"),
        ])
        for key in ("issuer", "bank_name", "date", "amount_in_words"):
            self.assertEqual(result.fields[key].status, Validation.AMBIGUOUS)
            self.assertIsNone(result.fields[key].normalized_value)
        self.assertEqual(result.fields["amount_numeric"].status, Validation.INVALID)

    def test_amount_mismatch_and_duplicate_agreeing_readings(self) -> None:
        result = extract_fields([
            region(0, "مبلغ به عدد (تومان): ۲۵"), region(1, "مبلغ عددی: ٢٥ تومان"),
            region(2, "مبلغ به حروف: دویست و شصت ریال"),
        ])
        self.assertEqual(result.fields["amount_numeric"].status, Validation.VALID)
        self.assertEqual(len(result.fields["amount_numeric"].sources), 2)
        self.assertEqual(result.amount_agreement.status, AmountAgreementStatus.MISMATCH)
        self.assertEqual((result.amount_agreement.numeric_rials, result.amount_agreement.written_rials), (250, 260))

    def test_rejects_invalid_confidence_metadata(self) -> None:
        with self.assertRaises(ValueError):
            extract_fields([region(0, "چک", confidence=float("nan"))])
        with self.assertRaises(ValueError):
            extract_fields([region(0, "چک"), region(0, "رسید")])
