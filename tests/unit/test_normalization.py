"""Pure Python Persian text and typed financial value checks."""

import unittest

from chequeguard.core.normalization import normalize_persian
from chequeguard.extraction import FieldParseError, parse_amount, parse_persian_number, parse_solar_hijri_date


class NormalizationTests(unittest.TestCase):
    def test_retains_raw_text_and_normalizes_persian_graphic_variants(self) -> None:
        raw = "\u200f  كِـي و على\xa0\tمی‌رود\nآ  ة"
        text = normalize_persian(raw)
        self.assertEqual(text.original, raw)
        self.assertEqual(text.normalized, "کی و علی می‌رود آ ة")
        self.assertEqual(normalize_persian(text.normalized).normalized, text.normalized)

    def test_normalizes_mixed_digits_and_punctuation_without_losing_zeros(self) -> None:
        text = normalize_persian("۰۰٠1：١۴٠۳／۰٩／۰１؛ ۱٬٢٣٤٫۵؟")
        self.assertEqual(text.normalized, "0001:1403/09/0１; 1,234.5?")

    def test_retains_logical_order_and_unknown_characters(self) -> None:
        self.assertEqual(normalize_persian("الف \u202b۰۲\u202c ب �").normalized, "الف 02 ب �")


class NumericAmountTests(unittest.TestCase):
    def test_explicit_units_and_label_conversion(self) -> None:
        rial = parse_amount("۱٬٢٣4 ريال")
        toman = parse_amount("١۲۳٤تومان")
        self.assertEqual((rial.value, rial.unit, rial.rials), (1234, "rial", 1234))
        self.assertEqual((toman.value, toman.unit, toman.rials), (1234, "toman", 12340))
        self.assertEqual(parse_amount("۰۰۴۲", label_unit="toman").rials, 420)

    def test_missing_and_conflicting_units_are_ambiguous(self) -> None:
        for text, unit in [("۱۲۳", None), ("۱۲۳ ریال", "toman")]:
            with self.subTest(text=text, unit=unit), self.assertRaises(FieldParseError) as error:
                parse_amount(text, label_unit=unit)
            self.assertTrue(error.exception.ambiguous)

    def test_invalid_grouping_fraction_sign_and_overflow(self) -> None:
        for text in ("1,23 ریال", "12 345 ریال", "1٫5 تومان", "−1 ریال", "+1 ریال", "1۰x ریال", "922337203685477581 تومان"):
            with self.subTest(text=text), self.assertRaises(FieldParseError) as error:
                parse_amount(text)
            self.assertFalse(error.exception.ambiguous)
        self.assertEqual(parse_amount("9,223,372,036,854,775,807 ریال").rials, (1 << 63) - 1)


class PersianNumberTests(unittest.TestCase):
    def test_supported_patterns_and_spelling_variants(self) -> None:
        for text, number in {
            "صفر": 0, "يك": 1, "یک هزار": 1000, "هزار و یک": 1001,
            "بیست‌ و دو": 22, "سی و‌ پنج": 35,
            "یک‌صد و یک": 101, "یک میلیون و هزار و پنج": 1_001_005,
            "چهار‌صد و بیست و سه هزار و پان صد و هیجده": 423_518,
            "دو میلیارد و چهار میلیون و چهل و پنج هزار و هفتصد و هجده": 2_004_045_718,
            "صد و بیست و سه میلیون و چهارصد و پنجاه و شش هزار و هفتصد و هشتاد و نه": 123_456_789,
        }.items():
            with self.subTest(text=text):
                self.assertEqual(parse_persian_number(text), number)
        self.assertEqual(parse_amount("چهل و دو تومان", written=True).rials, 420)

    def test_rejects_malformed_or_unsupported_words(self) -> None:
        for text in ("", "دو و سه", "صفر هزار", "بیست و ده", "هزار هزار", "دو هزار و یک میلیون", "یک میلیون و", "۲ هزار", "نیم", "یک و نیم", "منفی دو", "چهل دو"):
            with self.subTest(text=text), self.assertRaises(FieldParseError):
                parse_persian_number(text)


class SolarHijriDateTests(unittest.TestCase):
    def test_explicit_calendar_and_multiple_formats(self) -> None:
        for text, declared in [("۱۴۰۳/۱۲/۳۰", True), ("١٤٠٣-١٢-٣٠ هجری شمسی", False), ("شمسی 1403 . 12 . 30", False)]:
            with self.subTest(text=text):
                date = parse_solar_hijri_date(text, calendar_is_solar=declared)
                self.assertEqual((date.calendar, date.isoformat()), ("solar_hijri", "1403-12-30"))
        self.assertEqual(parse_solar_hijri_date("1404/6/31 شمسی").isoformat(), "1404-06-31")

    def test_ambiguous_formats_and_calendar_are_not_guessed(self) -> None:
        for text, declared in [("۱۴۰۳/۱۲/۳۰", False), ("03/12/30", True), ("30/12/1403", True), ("2025-03-20", True), ("1500/1/1", True)]:
            with self.subTest(text=text), self.assertRaises(FieldParseError) as error:
                parse_solar_hijri_date(text, calendar_is_solar=declared)
            self.assertTrue(error.exception.ambiguous)

    def test_invalid_dates_are_rejected(self) -> None:
        for text in ("1404/12/30", "1402/12/30", "1403/0/1", "1403/13/1", "1403/7/31", "1403/6/0", "1403/02-01"):
            with self.subTest(text=text), self.assertRaises(FieldParseError) as error:
                parse_solar_hijri_date(text, calendar_is_solar=True)
            self.assertFalse(error.exception.ambiguous)
        self.assertEqual(parse_solar_hijri_date("1399/12/30 شمسی").day, 30)
