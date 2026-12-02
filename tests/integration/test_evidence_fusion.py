"""Exercise the data boundaries without downloading or initializing any models."""

import io
import json
import os
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from chequeguard.decision import Classification, Conflict, Submission, decide
from chequeguard.extraction import FieldName
from chequeguard.multimodal.clip_analyzer import ClipAnalyzer
from scripts.generate_dataset import LABELS
from tests.unit.test_decision_engine import (
    CALIBRATION, DESCRIPTION, FIELDS, blip_fixture, clip_fixture, good_evidence, ocr_fixture,
)


class EvidenceFusionTests(unittest.TestCase):
    def test_clips_candidate_binding_prevents_using_top_control_score(self):
        image = io.BytesIO()
        Image.new("RGB", (320, 320), "white").save(image, format="PNG")
        content = image.getvalue()
        digest = sha256(content).hexdigest()

        class Encoder:
            def image(self, _):
                return (1., 0.) + (0.,) * 510

            def text(self, candidate):
                return (self.image(None) if candidate == "control" else (0., 1.) + (0.,) * 510), 3

        with patch("chequeguard.multimodal.clip_analyzer._load_encoder", return_value=Encoder()):
            report = ClipAnalyzer().score(content, ["control", f"  {DESCRIPTION}  "])
        profile = replace(CALIBRATION, clip_identity=(report.channel, report.vision_id, report.vision_revision,
                                                      report.text_id, report.text_revision))
        ocr = replace(good_evidence()["ocr"], image_sha256=digest)
        result = decide(digest, Submission(FIELDS, DESCRIPTION, date_is_solar_hijri=True), ocr=ocr,
                        clip=report, blip=blip_fixture(digest), calibration=profile)
        self.assertEqual(report.scores[0].cosine_similarity, 1.)
        self.assertEqual(result.clip_cosine, 0.)
        self.assertEqual(result.classification, Classification.UNCERTAIN)

    @unittest.skipUnless(os.environ.get("CHEQUEGUARD_TEST_DATASET"), "mount the synthetic Stage 6 dataset")
    def test_held_out_manifest_registrations_with_simulated_image_and_model_evidence(self):
        root = Path(os.environ["CHEQUEGUARD_TEST_DATASET"])
        rows = [row for row in json.loads((root / "manifest.json").read_text())["samples"] if row["split"] == "test"]
        names = dict(zip(("document_type", "amount", "amount_in_words", "date", "recipient", "issuer", "bank"),
                         FieldName, strict=True))
        expected_categories = {
            "amount_mismatch": Conflict.AMOUNT, "amount_in_words_mismatch": Conflict.AMOUNT_IN_WORDS,
            "date_mismatch": Conflict.DATE, "recipient_mismatch": Conflict.RECIPIENT,
            "bank_or_issuer_mismatch": Conflict.ISSUER_OR_BANK, "document_type_mismatch": Conflict.DOCUMENT_TYPE,
        }
        self.assertEqual(len(rows), 80)
        for row in rows:
            with self.subTest(sample=row["id"]):
                digest = sha256((root / row["image_path"]).read_bytes()).hexdigest()
                self.assertEqual(digest, row["image_sha256"])
                transcription = row["image_transcription"]
                lines = [(f"{LABELS[key]}: {transcription[key]}", .95) for key in names if transcription[key] is not None]
                description = row["submitted_text"]
                by_label = {label: value.strip() for label, _, value in (line.partition(":") for line in description.splitlines())}
                fields = {field: by_label[LABELS[key]] for key, field in names.items()}
                result = decide(digest, Submission(fields, description, date_is_solar_hijri=True),
                                ocr=ocr_fixture(lines, digest), clip=clip_fixture(description, digest=digest),
                                blip=blip_fixture(digest))
                category = row["category"]  # Only an assertion oracle; never an evidence input.
                if category in expected_categories:
                    self.assertEqual(result.classification, Classification.INCONSISTENT)
                    self.assertIn(expected_categories[category], result.conflict_categories)
                else:
                    self.assertEqual(result.classification, Classification.UNCERTAIN)
                    if row["expected_classification"] == "uncertain":
                        self.assertIn(Conflict.MISSING_EVIDENCE, result.conflict_categories)
                    else:
                        # Complete exact/semantic-only pairs cannot auto-pass the uncalibrated profile.
                        self.assertEqual(result.rationale, "uncalibrated")
