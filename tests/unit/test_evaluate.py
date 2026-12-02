"""Check three-way metrics, calibration split behavior and the OCR proxy boundary."""

import unittest
from copy import deepcopy

from scripts.evaluate import CLASSES, CATEGORIES, clip_class, fit_clip, metrics, separation, transcript_ocr
from scripts.evaluation_inference import description
from scripts.generate_dataset import LABELS


class EvaluationTests(unittest.TestCase):
    def test_confusion_orientation_and_abstained_conflict(self):
        c, i, u = CLASSES
        result = metrics([c, i, i, u], [c, i, u, i])
        self.assertEqual(result["confusion_matrix"], [[1, 0, 0], [0, 1, 1], [0, 1, 0]])
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["per_class"][i]["false_negative_rate"], .5)
        self.assertEqual(result["per_class"][i]["false_positive_rate"], .5)
        self.assertEqual(result["macro_f1"], .5)
        self.assertEqual(result["uncertain_rate"], .25)
        self.assertIsNone(metrics([i], [u])["per_class"][i]["precision"])

    def test_fitting_consumes_only_passed_validation_rows(self):
        cases = [{"id": str(n), "expected_classification": label} for n, label in enumerate(CLASSES)]
        scores = {str(n): {"cosine_similarity": value} for n, value in enumerate((.75, .1, .4))}
        fit = fit_clip(cases, scores)
        self.assertEqual(fit["metrics"]["macro_f1"], 1.)
        scores["unseen-case"] = {"cosine_similarity": -.95}
        self.assertEqual(fit_clip(cases, scores), fit)
        self.assertEqual(clip_class(None, fit["low"], fit["high"]), CLASSES[2])

    def test_only_visible_transcription_and_submission_values_become_inputs(self):
        keys = dict.fromkeys(LABELS, "printed")
        keys["amount"] = None
        row = {"image_sha256": "a" * 64, "image_transcription": keys,
               "submitted_text": "\n".join(f"{label}: submitted {key}" for key, label in LABELS.items())}
        altered = deepcopy(row) | {"latent_fields": {"amount": "secret-text"},
                                   "category": next(iter(CATEGORIES)), "expected_classification": "inconsistent"}
        self.assertEqual(transcript_ocr(row), transcript_ocr(altered))
        self.assertEqual(description(row), description(altered))
        self.assertNotIn("مبلغ عددی", " ".join(region.text for region in transcript_ocr(row).regions))

    def test_separation_handles_ties_and_same_image_pair(self):
        base = {"group_id": "g", "image_sha256": "same"}
        matched = {"row": base | {"expected_classification": "consistent", "category": "fully_consistent"}, "score": .4}
        wrong = {"row": base | {"expected_classification": "inconsistent", "category": "amount_mismatch"}, "score": .4}
        result = separation([matched, wrong])
        self.assertEqual(result["rank_auc_consistent_vs_inconsistent"], .5)
        self.assertEqual(result["same_image_delta_consistent_minus_inconsistent"]["amount_mismatch"]["strictly_positive"], 0)
