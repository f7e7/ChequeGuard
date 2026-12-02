"""Opt-in real BLIP inference on a held-out document and a rendered control."""

import json
import os
import unittest
from pathlib import Path

from chequeguard.multimodal.blip_captioner import BLIP_MODEL_ID, BLIP_REVISION, BlipCaptioner, check_blip_availability
from scripts.evaluate_blip import control_images

DATASET = os.environ.get("CHEQUEGUARD_TEST_DATASET")


@unittest.skipUnless(os.environ.get("CHEQUEGUARD_TEST_BLIP") == "1" and DATASET, "opt in with local BLIP weights and dataset")
class BlipInferenceTests(unittest.TestCase):
    def test_offline_captioning_with_reuse_and_real_token_bound(self) -> None:
        self.assertTrue(check_blip_availability().cached)
        dataset = Path(DATASET)
        manifest = json.loads((dataset / "manifest.json").read_bytes())
        row = next(item for item in manifest["samples"] if item["split"] == "test" and item["category"] == "fully_consistent")
        image = (dataset / row["image_path"]).read_bytes()
        worker = BlipCaptioner()
        result = worker.caption(image)
        self.assertEqual((result.model_id, result.revision), (BLIP_MODEL_ID, BLIP_REVISION))
        self.assertEqual(result.image_sha256, row["image_sha256"])
        self.assertTrue(result.caption)
        self.assertTrue(1 <= result.generated_tokens <= result.max_new_tokens)
        self.assertGreater(result.inference_ms, 0)
        cached = worker.caption(image)
        self.assertTrue(cached.cache_hit)
        self.assertEqual(cached.caption, result.caption)
        short = worker.caption(control_images()[0][1], max_new_tokens=4)
        self.assertTrue(short.caption)
        self.assertTrue(1 <= short.generated_tokens <= 4)
        self.assertEqual(short.load_ms, 0)
