"""Connect actual preprocessing to simulated predictor output without weights."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from chequeguard.ocr import PaddleOCRWorker
from chequeguard.preprocessing import PreprocessingProfile, preprocess_document

DATASET = os.environ.get("CHEQUEGUARD_TEST_DATASET")


class FakeResult(dict):
    @property
    def json(self) -> dict:
        return {"res": self}


@unittest.skipUnless(DATASET, "mount the generated dataset and set CHEQUEGUARD_TEST_DATASET")
class OCRPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(DATASET)
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        sample = next(row for row in manifest["samples"] if row["split"] == "test")
        self.document = preprocess_document(root / sample["image_path"], PreprocessingProfile(max_side=320, deskew=False))
        self.assertEqual(self.document.original.sha256, sample["image_sha256"])
        self.detector, self.recognizer, self.crop = Mock(), Mock(), Mock()
        self.worker = PaddleOCRWorker(self.detector, self.recognizer, self.crop)
        self.addCleanup(self.worker.close)

    def test_preserves_mixed_scripts_raw_results_and_geometry_at_low_resolution(self) -> None:
        polygons = [[[20, 20], [60, 20], [60, 30], [20, 30]], [[22, 38], [60, 38], [60, 50], [22, 50]]]
        expected = [FakeResult(rec_text="کیان ۱۲۳ ١٢٣ 123", rec_score=0.92), FakeResult(rec_text="كيان", rec_score=0.03)]
        self.detector.predict.return_value = [FakeResult(dt_polys=polygons, dt_scores=[0.78, 0.6])]
        crops = [np.zeros((10, 40, 3), dtype=np.uint8), np.zeros((12, 38, 3), dtype=np.uint8)]
        self.crop.return_value = crops
        self.recognizer.predict.side_effect = [[item] for item in expected + expected]
        for variant in ("color", "grayscale"):
            result = self.worker.recognize(self.document, variant=variant)
            self.assertEqual((result.variant, result.image_sha256), (variant, self.document.original.sha256))
            self.assertEqual([r.index for r in result.regions], [0, 1])
            self.assertEqual([r.confidence for r in result.regions], [0.92, 0.03])
            self.assertEqual([r.text for r in result.regions], [v["rec_text"] for v in expected])
            self.assertEqual([json.loads(r.raw_json)["res"] for r in result.regions], expected)
            self.assertEqual(json.loads(result.raw_detection_json)["res"]["dt_polys"], polygons)
            np.testing.assert_allclose(result.regions[0].original_polygon, self.document.to_original(polygons[0]))
            first = result.regions[0]
            self.assertLess(first.original_bbox[0], first.original_bbox[2])
            self.assertTrue(all(0 <= region.recognition_ms <= result.total_ms for region in result.regions))
            self.assertLessEqual(result.detection_ms, result.total_ms)
            self.assertGreater(result.process_peak_rss_kib, 0)
        np.testing.assert_array_equal(
            self.detector.predict.call_args_list[0].args[0],
            cv2.cvtColor(self.document.variants["color"], cv2.COLOR_RGB2BGR),
        )
        self.assertEqual(self.detector.predict.call_count, 2)
        self.assertEqual(self.recognizer.predict.call_count, 4)
        for call in self.detector.predict.call_args_list + self.recognizer.predict.call_args_list:
            self.assertEqual(call.kwargs, {"batch_size": 1})

    def test_empty_detection_skips_recognition_and_worker_can_close(self) -> None:
        self.detector.predict.return_value = [FakeResult(dt_polys=[], dt_scores=[])]
        self.assertEqual(self.worker.recognize(self.document).regions, ())
        self.recognizer.predict.assert_not_called()
        self.crop.assert_not_called()
        self.worker.close()
        self.worker.close()
        self.recognizer.close.assert_called_once()
        self.detector.close.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.worker.recognize(self.document)
