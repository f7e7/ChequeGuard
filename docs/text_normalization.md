# Stage 9: Persian text normalization

`chequeguard.core.normalization.normalize_persian(text)` returns both the
original OCR string and a normalized string. The normalizer applies Unicode NFC,
maps `ي` and `ى` to `ی` and `ك` to `ک`, and translates Persian and Arabic-Indic
numerals to ASCII. Western digits stay as written, including leading zeros.
Arabic separators and selected punctuation map to ASCII (`٬` to `,`, `٫` to
`.`, `؟` to `?`). Whitespace runs become a single space. Tatweel, common short
vowel marks, and directional formatting marks are removed from the normalized
copy. The original Stage 8 region and its raw evidence remain untouched.

The normalizer preserves logical character order, Persian half-spaces (ZWNJ),
and distinct letters such as `آ` and `ا`. It does not repair OCR typos, discard
replacement characters, infer missing text, or equate two differently written
names. Label matching may treat half-spaces like spaces in its own copy.
Do not use normalized text as a substitute for raw evidence.

## Money

The supported document convention is integer rial or integer toman. The unit
must appear as a suffix in the amount or in its own field label. A suffix and
a label unit must agree. No bank, template, other amount, or adjacent text is
used to supply a unit. `Amount` stores the integer and its unit. Its `rials`
property computes `toman × 10` or returns the original rial count. This is the
same explicit convention used by the synthetic dataset. For example,
`۴۲۰ ریال` and `چهل و دو تومان` both evaluate to 420 rials.

Numeric amounts accept ungrouped digits or comma-separated groups of three.
Negative values, decimal values, malformed grouping, and values greater than
`2**63 - 1` rials are rejected. Zero is representable; this parser does not
establish whether an amount is appropriate for a cheque.

Written amounts use a small grammar for zero, units, teens, tens, hundreds,
and descending scales from thousand to trillion. Components use `و` in the
appropriate positions. The allowlist includes spellings such as `هیجده`,
`یکصد`, and compounds with a space or ZWNJ such as `چهار‌صد`. The number parser collapses adjacent spaces and
half-spaces around conjunctions, including in `بیست‌ و دو`. Name comparison
continues to preserve half-spaces. Bare `هزار`
can mean one thousand when no multiplier precedes it. Unexpected words, mixed
numeric and written expressions, fractions, and invalid scale order are
rejected. No edit distance or language model is used.

## Solar Hijri dates

`parse_solar_hijri_date` accepts year-first dates with a four-digit year,
one- or two-digit month/day, and one consistent separator (`/`, `-`, or `.`).
A Solar Hijri declaration must come from an explicit date label, a calendar
qualifier such as `شمسی` in the value, or a caller-provided declaration for
already typed inputs. A plausible year is insufficient on its own. Short years,
alternative date orders, and unsupported years are unresolved. Malformed dates
and impossible month/day components are invalid.

The parser covers Solar Hijri years **1300–1499**. It validates month lengths
and Esfand leap days using the arithmetic used by
[ICU’s Persian calendar implementation](https://github.com/unicode-org/icu/blob/99c7453f43489c2959f808746655a9b820fbb6ea/icu4c/source/i18n/persncal.cpp#L153-L163)
within this range, before that implementation’s first leap correction.
For example, `۱۴۰۳/۱۲/۳۰ شمسی` is valid and `۱۴۰۴/۱۲/۳۰ شمسی` is not.
Results retain `calendar="solar_hijri"`; `isoformat()` produces a padded
`YYYY-MM-DD` representation in that calendar without conversion to Gregorian.
