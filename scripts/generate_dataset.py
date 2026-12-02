"""Generate fictional Iranian financial document pairs with local Pillow rendering."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont, __version__ as pillow_version, features

SEED = 20261202
FAMILY_COUNT = 50
FONT = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
SIZE = (1120, 480)
DIGITS = {
    "persian": "۰۱۲۳۴۵۶۷۸۹",
    "arabic_indic": "٠١٢٣٤٥٦٧٨٩",
    "western": "0123456789",
}
ARABIC_LETTERS = str.maketrans("یک", "يك")
TYPES = {"cheque": "چک آموزشی", "receipt": "رسید آزمایشی", "voucher": "حواله تمرینی"}
PURPOSES = ("پرداخت هزینه پژوهشی", "بازپرداخت هزینه آموزشی", "تسویه خرید تجهیزات")
BANKS = ("ابرکاغذ", "پرتوگرد", "کاج‌آبی", "چرخ‌مه", "بادنگار")
ALIASES = ("ابرکاج", "مه‌چین", "آب‌برگ", "پرکوه", "کاج‌باد", "شب‌سنگ", "ابرماه", "برگ‌رنگ", "موج‌برگ", "کوه‌مه")
LABELS = {
    "document_type": "نوع سند", "bank": "بانک", "issuer": "صادرکننده",
    "recipient": "گیرنده", "date": "تاریخ شمسی", "amount": "مبلغ عددی",
    "amount_in_words": "مبلغ به حروف", "purpose": "شرح",
}
CASES = {
    "fully_consistent": ("consistent", "All declared fields and the transaction purpose agree."),
    "amount_mismatch": ("inconsistent", "The registered numeric amount differs after conversion to rials."),
    "amount_in_words_mismatch": ("inconsistent", "The amount written in words differs from the intended amount."),
    "date_mismatch": ("inconsistent", "The registered Solar Hijri day differs."),
    "recipient_mismatch": ("inconsistent", "The registered fictional recipient differs."),
    "bank_or_issuer_mismatch": ("inconsistent", "The registered bank or issuer differs."),
    "document_type_mismatch": ("inconsistent", "The registration names another document type."),
    "semantic_inconsistency": ("inconsistent", "The registered transaction purpose contradicts the printed description while the exact fields agree."),
    "missing_information": ("uncertain", "A required image field is empty; comparison cannot establish agreement."),
    "unreadable_or_ambiguous_text": ("uncertain", "An opaque obstruction covers a required image field; its latent value is unobservable."),
}
UNITS = ("", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
TEENS = ("ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده")
TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
HUNDREDS = ("", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد")
FieldMap = dict[str, Any]


def persian_words(number: int) -> str:
    """Spell the positive integer range used by the generator."""
    if not 0 <= number < 1_000_000_000:
        raise ValueError("Amount exceeds the synthetic Persian number grammar")
    if number == 0:
        return "صفر"
    parts = []
    for scale, suffix in ((1_000_000, " میلیون"), (1_000, " هزار")):
        quotient, number = divmod(number, scale)
        if quotient:
            parts.append(persian_words(quotient) + suffix)
    hundreds, remainder = divmod(number, 100)
    if hundreds:
        parts.append(HUNDREDS[hundreds])
    if 10 <= remainder < 20:
        parts.append(TEENS[remainder - 10])
    else:
        tens, ones = divmod(remainder, 10)
        parts.extend(word for word in (TENS[tens], UNITS[ones]) if word)
    return " و ".join(parts)


def money(value: int, unit: str) -> FieldMap:
    return {"value": value, "unit": unit, "rials": value * (10 if unit == "toman" else 1)}


def human_amount(amount: FieldMap, *, words: bool = False) -> str:
    unit = {"rial": "ریال", "toman": "تومان"}[amount["unit"]]
    number = persian_words(amount["value"]) if words else f'{amount["value"]:,}'
    return f"{number} {unit}"


def display_fields(fields: FieldMap, digit_script: str, letter_script: str) -> dict[str, str | None]:
    date = fields["date"]
    raw = {
        **fields,
        "document_type": TYPES[fields["document_type"]],
        "date": f'{date["year"]:04d}/{date["month"]:02d}/{date["day"]:02d}',
        "amount": human_amount(fields["amount"]),
        "amount_in_words": human_amount(fields["amount_in_words"], words=True),
    }
    digit_map = str.maketrans(DIGITS["western"], DIGITS[digit_script])
    return {
        key: (value.translate(digit_map).translate(ARABIC_LETTERS) if letter_script == "arabic_kaf_yeh"
              else value.translate(digit_map))
        for key, value in raw.items()
    }


@dataclass(frozen=True)
class Family:
    index: int
    split: str
    document_type: str
    template: int
    quality: str
    digits: str
    letters: str
    angle: float
    blur: float

    @property
    def id(self) -> str:
        return f"CG-SYN-{self.index + 1:04d}"


def families(rng: random.Random) -> list[Family]:
    ordering = list(range(FAMILY_COUNT))
    rng.shuffle(ordering)
    result = []
    for position, index in enumerate(ordering):
        split = "train" if position < 35 else "validation" if position < 42 else "test"
        degraded = position % 2 == 1
        result.append(Family(
            index, split, tuple(TYPES)[position % len(TYPES)], (position // len(TYPES)) % 3,
            "degraded" if degraded else "clean", tuple(DIGITS)[(position + position // 3) % 3],
            "arabic_kaf_yeh" if position % 4 in (1, 2) else "persian",
            rng.choice((-2.0, -1.5, 1.5, 2.0)) if degraded else 0.0,
            rng.choice((0.55, 0.8, 1.05)) if degraded else 0.0,
        ))
    return sorted(result, key=lambda group: group.index)


def original_fields(group: Family, rng: random.Random) -> FieldMap:
    i = group.index
    alias = f"{ALIASES[i % 10]} {ALIASES[i // 10]}"
    amount = money(rng.randint(1200, 99000) * 10, "toman" if i % 2 else "rial")
    return {
        "document_type": group.document_type,
        "bank": f"بانک خیالی {BANKS[i % len(BANKS)]}",
        "issuer": f"ناشر تمرینی {alias}",
        "recipient": f"دریافت‌کننده فرضی {alias}",
        "amount": amount,
        "amount_in_words": amount.copy(),
        "date": {"calendar": "solar_hijri", "year": rng.randrange(1402, 1406),
                 "month": rng.randrange(1, 13), "day": rng.randrange(1, 28)},
        "purpose": PURPOSES[(i + i // 10) % len(PURPOSES)],
    }


@lru_cache(maxsize=8)
def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT), size, layout_engine=ImageFont.Layout.RAQM)


def render(path: Path, group: Family, raw: dict[str, str | None], hidden: str | None) -> None:
    palette = (
        ("#f7faf4", "#245253", "#e4ece3"),
        ("#fcf7ed", "#5a533a", "#f0e8d8"),
        ("#f5f6fd", "#463e65", "#e8e7f2"),
    )
    paper, ink, panel = palette[group.template]
    image = Image.new("RGB", SIZE, "#e0e0df")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((36, 34, 1084, 446), radius=20, fill=paper, outline=ink, width=3)
    draw.rounded_rectangle((53, 49, 1067, 111), radius=10, fill=panel)

    def rtl(x: int, y: int, value: str, size: int) -> None:
        face = font(size)
        draw.text((x, y), value, font=face, fill=ink, direction="rtl", language="fa", anchor="rm")

    def field(key: str, left: int, top: int, right: int, bottom: int) -> None:
        draw.rounded_rectangle((left, top, right, bottom), radius=7, outline=panel, width=2)
        rtl(right - 10, top + 13, LABELS[key], 16)
        if key == hidden:
            draw.rectangle((left + 12, top + 27, right - 12, bottom - 8), fill="#66646b")
        elif value := raw[key]:
            if draw.textlength(value, font=font(24), direction="rtl", language="fa") > right - left - 20:
                raise ValueError(f"Synthetic value exceeds layout bounds for {key}")
            rtl(right - 10, top + 40, value, 24)

    rtl(1047, 80, raw["document_type"] or "", 34)
    rtl(740, 80, "نمونه ساختگی • فاقد اعتبار مالی", 25)
    pairs = (
        (("bank", "date"), ("recipient", "issuer")),
        (("issuer", "recipient"), ("date", "bank")),
        (("date", "issuer"), ("bank", "recipient")),
    )
    for y, row in zip((123, 194), pairs[group.template], strict=True):
        field(row[0], 562, y, 1067, y + 63)
        field(row[1], 53, y, 555, y + 63)
    field("amount", 562, 265, 1067, 328)
    field("purpose", 53, 265, 555, 328)
    field("amount_in_words", 53, 336, 1067, 399)
    draw.text((57, 423), f"SYNTHETIC  |  {group.id}  |  NO FINANCIAL VALUE", font=font(17), fill=ink, anchor="lm")
    if group.quality == "degraded":
        image = image.rotate(group.angle, Image.Resampling.BICUBIC, fillcolor="#d2d2d2")
        image = image.filter(ImageFilter.GaussianBlur(group.blur))
    image.save(path, format="JPEG", quality=57 if group.quality == "degraded" else 91, subsampling=0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate_family(group: Family, pristine: FieldMap, output: Path) -> list[FieldMap]:
    rows = []
    assets: dict[str, tuple[str, str]] = {}
    digits = tuple(DIGITS)
    submission_digits = digits[(digits.index(group.digits) + 1) % len(digits)]
    submission_letters = "persian" if group.letters == "arabic_kaf_yeh" else "arabic_kaf_yeh"
    for index, (case, (label, explanation)) in enumerate(CASES.items(), start=1):
        document = copy.deepcopy(pristine)
        submitted = copy.deepcopy(pristine)
        issue_field = None
        variant = "v0"
        scope = "none"

        # Benign currency conversion on the control and external pairs.
        if group.index % 3 == 0:
            for field in ("amount", "amount_in_words"):
                original = pristine[field]
                unit = "rial" if original["unit"] == "toman" else "toman"
                submitted[field] = money(original["rials"] // (10 if unit == "toman" else 1), unit)

        if case == "amount_mismatch":
            issue_field = "amount"
            a = submitted[issue_field]
            submitted[issue_field] = money(a["value"] * 10, a["unit"])
        elif case == "amount_in_words_mismatch":
            issue_field = "amount_in_words"
            internal = group.index % 2 == 0
            target = document if internal else submitted
            a = target[issue_field]
            target[issue_field] = money(a["value"] + 20, a["unit"])
            if internal:
                variant, scope = "v1", "internal"
                explanation = "The printed written amount contradicts the printed numeric amount and the registration."
            else:
                explanation = "The registered written amount differs from the printed written amount."
        elif case == "date_mismatch":
            issue_field = "date"
            submitted[issue_field]["day"] += 1
        elif case == "recipient_mismatch":
            issue_field = "recipient"
            submitted[issue_field] += " شاخه دوم"
        elif case == "bank_or_issuer_mismatch":
            issue_field = "bank" if group.index % 2 == 0 else "issuer"
            submitted[issue_field] += " شعبه فرعی"
            explanation = f"The registered {issue_field} differs from the fictional name printed on the image."
        elif case == "document_type_mismatch":
            issue_field = "document_type"
            types = tuple(TYPES)
            submitted[issue_field] = types[(types.index(group.document_type) + 1) % len(types)]
        elif case == "semantic_inconsistency":
            issue_field, scope = "purpose", "context"
            submitted[issue_field] = PURPOSES[(PURPOSES.index(document[issue_field]) + 1) % len(PURPOSES)]
        elif case == "missing_information":
            issue_field, variant, scope = ("recipient", "date", "amount")[group.index % 3], "v2", "coverage"
        elif case == "unreadable_or_ambiguous_text":
            issue_field, variant, scope = ("issuer", "amount_in_words", "bank")[group.index % 3], "v3", "coverage"

        if issue_field and scope == "none":
            scope = "external"
        raw = display_fields(document, group.digits, group.letters)
        visibility = dict.fromkeys(raw, "visible")
        latent_fields = {}
        if scope == "coverage" and issue_field is not None:
            raw[issue_field] = None
            if variant == "v2":
                visibility[issue_field] = "missing"
            else:
                visibility[issue_field] = "unreadable"
                latent_fields[issue_field] = document[issue_field]
            document[issue_field] = None
        if variant not in assets:
            image_path = f"images/{group.id}-{variant}.jpg"
            render(output / image_path, group, raw, issue_field if variant == "v3" else None)
            assets[variant] = (image_path, sha256(output / image_path))
        asset, image_hash = assets[variant]
        submission = display_fields(submitted, submission_digits, submission_letters)
        rows.append({
            "id": f"{group.id}-{index:02d}", "group_id": group.id, "split": group.split,
            "image_path": asset, "image_sha256": image_hash, "category": case,
            "expected_classification": label, "conflict_categories": [] if issue_field is None else [case],
            "conflict_scope": scope, "affected_field": issue_field, "explanation": explanation,
            "difficulty": "hard" if scope == "coverage" else "medium" if group.quality == "degraded" else "easy",
            "image_quality": group.quality, "rotation_degrees_ccw": group.angle, "blur_radius": group.blur,
            "template": f"layout_{group.template + 1}",
            "image_digit_script": group.digits, "image_letter_style": group.letters,
            "submitted_digit_script": submission_digits, "submitted_letter_style": submission_letters,
            "document_fields": document, "image_transcription": raw,
            "field_visibility": visibility, "latent_fields": latent_fields,
            "submitted_fields": submitted,
            "submitted_text": "\n".join(f"{LABELS[key]}: {submission[key]}" for key in LABELS),
        })
    return rows


def summarize(rows: list[FieldMap]) -> FieldMap:
    return {
        "samples": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        "images": len({row["image_path"] for row in rows}),
        **{key: dict(sorted(Counter(row[key] for row in rows).items())) for key in (
            "split", "category", "expected_classification", "image_quality", "difficulty",
            "template", "image_digit_script", "image_letter_style", "conflict_scope",
        )},
    }


def generate(output: Path, seed: int = SEED) -> FieldMap:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Dataset directory already exists: {output}")
    if not features.check_feature("raqm") or not FONT.is_file():
        raise RuntimeError("Persian text shaping requires the Docker dataset-tools target")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory(prefix=".chequeguard-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        (staging / "images").mkdir(parents=True)
        rows = [row for group in families(rng)
                for row in generate_family(group, original_fields(group, rng), staging)]
        manifest = {
            "schema_version": 1, "synthetic": True, "seed": seed,
            "generator_sha256": sha256(Path(__file__)),
            "rendering": {"dimensions": list(SIZE), "format": "JPEG", "font": FONT.name,
                          "font_sha256": sha256(FONT), "pillow": pillow_version,
                          "raqm": features.version_feature("raqm"),
                          "freetype": features.version_module("freetype2")},
            "summary": summarize(rows), "samples": rows,
        }
        (staging / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        staging.rename(output)
    return manifest["summary"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    try:
        summary = generate(args.output, args.seed)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Dataset generation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
