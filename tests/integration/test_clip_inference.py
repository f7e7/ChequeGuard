"""Opt-in CLIP evaluation with local weights and the read-only dataset."""

import math
import os
import unittest
from pathlib import Path

from chequeguard.multimodal.clip_analyzer import ClipAnalyzer, ClipInputError
from scripts.evaluate_clip import CONDITIONS, evaluate
from tests.unit.test_clip_analyzer import _image

DATASET = os.environ.get("CHEQUEGUARD_TEST_DATASET")


@unittest.skipUnless(os.environ.get("CHEQUEGUARD_TEST_CLIP") == "1" and DATASET, "opt in with local CLIP weights and dataset")
class ClipInferenceTests(unittest.TestCase):
    def test_local_pair_scores_all_four_conditions_and_rejects_long_text(self) -> None:
        analyzer = ClipAnalyzer(cpu_threads=2)
        result = evaluate(Path(DATASET), analyzer)
        self.assertEqual(tuple(result["distributions"]), CONDITIONS)
        self.assertEqual(len(result["observations"]), 8)
        for stats in result["distributions"].values():
            self.assertEqual(stats["n"], 8)
            self.assertTrue(all(math.isfinite(value) for value in stats.values()))
            self.assertTrue(-1 <= stats["min"] <= stats["median"] <= stats["max"] <= 1)
        self.assertTrue(all(0 < count <= 128 for row in result["observations"] for count in row["tokens"]))
        with self.assertRaisesRegex(ClipInputError, "limit is 128"):
            analyzer.score(_image(), ["تصویر " * 180])
