"""Validate the published dataset via a read-only mount in Docker."""

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import unittest

from PIL import Image

from scripts import generate_dataset as generator

DATASET = os.environ.get("CHEQUEGUARD_TEST_DATASET")
FIELDS = frozenset(generator.LABELS)
EXTERNAL_FIELDS = {
    "amount_mismatch": {"amount"},
    "amount_in_words_mismatch": {"amount_in_words"},
    "date_mismatch": {"date"},
    "recipient_mismatch": {"recipient"},
    "bank_or_issuer_mismatch": {"bank", "issuer"},
    "document_type_mismatch": {"document_type"},
    "semantic_inconsistency": {"purpose"},
}
UNCERTAIN = {
    "missing_information": "missing",
    "unreadable_or_ambiguous_text": "unreadable",
}


class GeneratorTests(unittest.TestCase):
    def test_persian_number_words(self) -> None:
        for value, expected in {
            0: "صفر", 19: "نوزده", 102: "صد و دو", 1001: "یک هزار و یک",
            2_045_718: "دو میلیون و چهل و پنج هزار و هفتصد و هجده",
        }.items():
            with self.subTest(value=value):
                self.assertEqual(generator.persian_words(value), expected)


@unittest.skipUnless(DATASET, "mount a generated dataset and set CHEQUEGUARD_TEST_DATASET")
class PublishedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(DATASET).resolve()
        cls.manifest = json.loads((cls.root / "manifest.json").read_text(encoding="utf-8"))
        cls.rows = cls.manifest["samples"]

    def test_manifest_counts_and_unique_ids(self) -> None:
        self.assertEqual(self.manifest["schema_version"], 1)
        self.assertIs(self.manifest["synthetic"], True)
        self.assertEqual(self.manifest["generator_sha256"], generator.sha256(Path(generator.__file__)))
        self.assertEqual(self.manifest["summary"], generator.summarize(self.rows))
        self.assertEqual(len({row["id"] for row in self.rows}), 500)
        self.assertEqual(len(self.rows), 500)
        self.assertEqual(Counter(row["category"] for row in self.rows), dict.fromkeys(generator.CASES, 50))
        self.assertEqual(Counter(row["split"] for row in self.rows), {"train": 350, "validation": 70, "test": 80})
        self.assertEqual(Counter(row["expected_classification"] for row in self.rows),
                         {"consistent": 50, "inconsistent": 350, "uncertain": 100})
        self.assertEqual(Counter(row["image_quality"] for row in self.rows), {"clean": 250, "degraded": 250})

    def test_image_integrity_and_group_isolation(self) -> None:
        by_group = defaultdict(list)
        hash_owner = {}
        image_expectations = {}
        for row in self.rows:
            by_group[row["group_id"]].append(row)
            path = Path(row["image_path"])
            self.assertFalse(path.is_absolute())
            asset = (self.root / path).resolve()
            self.assertTrue(asset.is_relative_to(self.root / "images"))
            self.assertEqual(hash_owner.setdefault(row["image_sha256"], row["group_id"]), row["group_id"])
            self.assertEqual(image_expectations.setdefault(asset, row["image_sha256"]), row["image_sha256"])
        self.assertEqual(len(by_group), 50)
        self.assertEqual(len(image_expectations), 175)
        self.assertEqual(set((self.root / "images").iterdir()), set(image_expectations))
        recipient_owners = {}
        issuer_owners = {}
        for group, rows in by_group.items():
            self.assertEqual({row["category"] for row in rows}, set(generator.CASES))
            self.assertEqual(len({row["split"] for row in rows}), 1)
            control = next(row for row in rows if row["category"] == "fully_consistent")
            for row in rows:
                if row["conflict_scope"] in {"external", "context"}:
                    self.assertEqual(row["image_path"], control["image_path"])
                elif row["conflict_scope"] in {"coverage", "internal"}:
                    self.assertNotEqual(row["image_path"], control["image_path"])
                for key, owners in (("recipient", recipient_owners), ("issuer", issuer_owners)):
                    for side in ("document_fields", "submitted_fields"):
                        value = row[side][key]
                        if value is not None:
                            self.assertEqual(owners.setdefault(value, group), group)
        for asset, expected in image_expectations.items():
            self.assertEqual(hashlib.sha256(asset.read_bytes()).hexdigest(), expected)
            with Image.open(asset) as image:
                self.assertEqual((image.format, image.mode, image.size), ("JPEG", "RGB", (1120, 480)))
                image.load()

    def test_fields_labels_and_unobservable_evidence(self) -> None:
        scopes = Counter()
        for row in self.rows:
            with self.subTest(sample=row["id"]):
                doc, submitted = row["document_fields"], row["submitted_fields"]
                category, affected = row["category"], row["affected_field"]
                self.assertEqual(set(doc), FIELDS)
                self.assertEqual(set(submitted), FIELDS)
                self.assertEqual(set(row["image_transcription"]), FIELDS)
                self.assertTrue(row["explanation"])
                self.assertIn(row["difficulty"], {"easy", "medium", "hard"})
                self.assertEqual(row["expected_classification"], generator.CASES[category][0])
                self.assertEqual(row["conflict_categories"], [category] if affected else [])
                scopes[row["conflict_scope"]] += 1
                different = set()
                for key in FIELDS:
                    left, right = doc[key], submitted[key]
                    if key in {"amount", "amount_in_words"}:
                        for value in (left, right):
                            if value is not None:
                                self.assertIs(type(value["value"]), int)
                                self.assertIn(value["unit"], {"rial", "toman"})
                                self.assertEqual(value["rials"], value["value"] * (10 if value["unit"] == "toman" else 1))
                        left, right = None if left is None else left["rials"], right["rials"]
                    if key == "date":
                        for value in (left, right):
                            if value is not None:
                                self.assertEqual(value["calendar"], "solar_hijri")
                                self.assertIn(value["month"], range(1, 13))
                                self.assertIn(value["day"], range(1, 32 if value["month"] <= 6 else 31))
                    if left != right:
                        different.add(key)
                    state = UNCERTAIN[category] if category in UNCERTAIN and key == affected else "visible"
                    self.assertEqual(row["field_visibility"][key], state)
                    self.assertEqual(left is None, state != "visible")
                    self.assertEqual(row["image_transcription"][key] is None, state != "visible")
                self.assertEqual(different, {affected} if affected else set())
                if category in EXTERNAL_FIELDS:
                    self.assertIn(affected, EXTERNAL_FIELDS[category])
                self.assertEqual(set(row["latent_fields"]),
                                 {affected} if category == "unreadable_or_ambiguous_text" else set())
                if row["conflict_scope"] == "internal":
                    self.assertNotEqual(doc["amount"]["rials"], doc["amount_in_words"]["rials"])
                elif doc["amount"] is not None and doc["amount_in_words"] is not None:
                    self.assertEqual(doc["amount"]["rials"], doc["amount_in_words"]["rials"])
        self.assertEqual(scopes, {"none": 50, "external": 275, "internal": 25, "context": 50, "coverage": 100})

    def test_script_currency_and_template_coverage_per_split(self) -> None:
        for split in ("train", "validation", "test"):
            visible = [row for row in self.rows if row["split"] == split and row["category"] == "fully_consistent"]
            self.assertEqual({row["image_quality"] for row in visible}, {"clean", "degraded"})
            self.assertEqual({row["template"] for row in visible}, {"layout_1", "layout_2", "layout_3"})
            self.assertEqual({row["document_fields"]["document_type"] for row in visible}, set(generator.TYPES))
            self.assertEqual({row["document_fields"]["amount"]["unit"] for row in visible}, {"rial", "toman"})
            self.assertEqual({row["image_letter_style"] for row in visible}, {"persian", "arabic_kaf_yeh"})
            self.assertEqual({row["image_digit_script"] for row in visible}, set(generator.DIGITS))
            for row in visible:
                digits = {char for char in row["image_transcription"]["date"] if char.isdecimal()}
                self.assertLessEqual(digits, set(generator.DIGITS[row["image_digit_script"]]))
                self.assertTrue(digits)
                if row["image_letter_style"] == "arabic_kaf_yeh":
                    self.assertIn("ك", row["image_transcription"]["bank"])
                    self.assertIn("ي", row["image_transcription"]["bank"])
