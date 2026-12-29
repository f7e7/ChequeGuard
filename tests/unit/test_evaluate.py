"""Check three-way metrics, calibration split behavior and the OCR proxy boundary."""

import unittest
from hashlib import sha256
from copy import deepcopy

from chequeguard.multimodal.blip_captioner import BLIP_MODEL_ID, BLIP_REVISION, DEFAULT_MAX_NEW_TOKENS
from scripts.evaluate import (
    CLASSES, CATEGORIES, bound_score, clip_class, fit_clip, metrics, separation, transcript_ocr, validate_captions,
)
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

    def test_unknown_class_cannot_disappear_from_matrix(self):
        for truth, guess in ((CLASSES[0], "invalid"), ("invalid", CLASSES[0])):
            with self.assertRaises(ValueError):
                metrics([truth], [guess])

    def test_calibration_and_test_scores_require_both_input_hashes_and_valid_cosine(self):
        row = {"image_sha256": "a" * 64, "submitted_text": "\n".join(f"{label}: داده" for label in LABELS.values())}
        score = dict(image_sha256=row["image_sha256"], text_sha256=sha256(description(row).encode()).hexdigest(),
                     candidate_index=0, cosine_similarity=.2, tokens=10, text_cache_hit=False, text_ms=1.)
        self.assertEqual(bound_score(row, score).cosine_similarity, .2)
        for change in ({"image_sha256": "b" * 64}, {"text_sha256": "c" * 64},
                       {"cosine_similarity": float("nan")}, {"cosine_similarity": 1.01}):
            with self.assertRaises(ValueError):
                bound_score(row, score | change)

    def test_caption_audit_rejects_mixed_models_or_unbound_images(self):
        image = "a" * 64
        raw = dict(image_sha256=image, model_id=BLIP_MODEL_ID, revision=BLIP_REVISION, caption="fixture",
                   generated_tokens=2, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, hit_token_limit=False,
                   cache_hit=False, load_ms=0., preprocessing_ms=0., inference_ms=0., total_ms=0.)
        self.assertEqual(validate_captions({image: raw})[0], BLIP_MODEL_ID)
        for change in ({"image_sha256": "b" * 64}, {"revision": "other"}, {"caption": " "}, {"generated_tokens": 0}):
            with self.assertRaises(ValueError):
                validate_captions({image: raw | change})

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
