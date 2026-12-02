"""Exercise extraction on Stage 6 reference text and simulated OCR geometry."""

import json
import os
import unittest
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from chequeguard.core.normalization import normalize_persian
from chequeguard.extraction import AmountAgreementStatus, Validation, extract_fields
from scripts.generate_dataset import LABELS, SIZE, font
from tests.unit.test_field_extraction import region

DATASET = os.environ.get("CHEQUEGUARD_TEST_DATASET")
_FIELD_NAMES = {"document_type": "document_type", "bank": "bank_name", "issuer": "issuer",
                "recipient": "recipient", "date": "date", "amount": "amount_numeric",
                "amount_in_words": "amount_in_words"}
_LAYOUTS = (
    (("bank", "date"), ("recipient", "issuer")),
    (("issuer", "recipient"), ("date", "bank")),
    (("date", "issuer"), ("bank", "recipient")),
)


@unittest.skipUnless(DATASET, "mount the generated dataset and set CHEQUEGUARD_TEST_DATASET")
class ExtractionDatasetTests(unittest.TestCase):
    def test_all_unique_reference_transcriptions_with_synthetic_boxes(self) -> None:
        manifest = json.loads((Path(DATASET) / "manifest.json").read_text(encoding="utf-8"))
        images = {row["image_sha256"]: row for row in manifest["samples"]}
        draw = ImageDraw.Draw(Image.new("L", SIZE))
        counts = Counter()
        for row in images.values():
            raw, reference = row["image_transcription"], row["document_fields"]
            regions = []

            def add(text: str, x: int, y: int, size: int) -> None:
                # Simulate ideal segmentation from the generator's untilted print positions.
                box = draw.textbbox((x, y), text, font=font(size), direction="rtl", language="fa", anchor="rm")
                regions.append(region(len(regions), text, box=box))

            if raw["document_type"] is not None:
                add(raw["document_type"], 1047, 80, 34)
            layout = _LAYOUTS[int(row["template"].rsplit("_", 1)[1]) - 1]
            cells = [(key, x, y) for keys, y in zip(layout, (123, 194), strict=True)
                     for key, x in zip(keys, (1057, 545), strict=True)]
            cells.extend((("amount", 1057, 265), ("purpose", 545, 265), ("amount_in_words", 1057, 336)))
            for key, x, y in cells:
                add(LABELS[key], x, y + 13, 16)
                if raw[key] is not None:
                    add(raw[key], x, y + 40, 24)
            result = extract_fields(reversed(regions))
            for key, name in _FIELD_NAMES.items():
                with self.subTest(image=row["image_sha256"], field=key):
                    field = result.fields[name]
                    expected = reference[key]
                    if raw[key] is None:
                        self.assertEqual(field.status, Validation.MISSING)
                        self.assertIsNone(field.normalized_value)
                        counts["missing"] += 1
                        continue
                    self.assertEqual(field.status, Validation.VALID)
                    value = field.normalized_value
                    if key in {"amount", "amount_in_words"}:
                        self.assertEqual((value.value, value.unit, value.rials),
                                         (expected["value"], expected["unit"], expected["rials"]))
                    elif key == "date":
                        self.assertEqual((value.calendar, value.year, value.month, value.day),
                                         tuple(expected[p] for p in ("calendar", "year", "month", "day")))
                    else:
                        self.assertEqual(value, expected if key == "document_type" else normalize_persian(raw[key]).normalized)
                    counts["valid"] += 1
            a, b = reference["amount"], reference["amount_in_words"]
            expected_status = AmountAgreementStatus.UNRESOLVED if a is None or b is None else (
                AmountAgreementStatus.MATCH if a["rials"] == b["rials"] else AmountAgreementStatus.MISMATCH
            )
            self.assertEqual(result.amount_agreement.status, expected_status)
            counts[expected_status] += 1
        self.assertEqual(len(images), 175)
        self.assertEqual(counts["valid"] + counts["missing"], 175 * len(_FIELD_NAMES))
        self.assertGreater(counts["missing"], 0)
        self.assertGreater(counts[AmountAgreementStatus.MISMATCH], 0)
        self.assertGreater(counts[AmountAgreementStatus.UNRESOLVED], 0)
