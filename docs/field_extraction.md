# Stage 9: Structured field extraction

Call `extract_fields(ocr_document.regions)` to extract `document_type`,
`amount_numeric`, `amount_in_words`, `date`, `recipient`, `issuer`, and
`bank_name`. It runs locally in deterministic Python and does not initialize
Paddle, any other OCR engine, or a language model. It is an API for the
analysis pipeline; Streamlit and SQLite do not invoke it yet.

```python
from chequeguard.extraction import FieldName, extract_fields

result = extract_fields(ocr_document.regions, confidence_floor=0.80)
recipient = result.fields[FieldName.RECIPIENT]
print(recipient.status, recipient.normalized_value, result.amount_agreement.status)
```

The first implementation recognizes a small allowlist of Persian labels. It
supports `label: value` in one OCR region and separate, adjacent regions with
a value directly below a right-aligned label. The latter requires vertical
proximity, right-edge alignment, and horizontal overlap in the upright
processed image. The extractor retains both processed and encoded-image boxes
for review. It rejects missing, nonfinite or zero-width/height quadrilaterals. OCR region order does not determine the assignment. Known
standalone document titles can establish cheque, receipt, or voucher. Free
text and cell labels outside the target fields do not supply a field value.
Unknown templates, text beside labels, multiline values and distorted or
poorly segmented boxes are outside the verified geometry. The rules do not
use submitted text, generator metadata, or comparison results to pick values.

Every field includes its validation status, reason, typed normalized value
when available, and candidates. Candidates preserve their extraction method,
normalized value text, OCR region IDs, original boxes, confidence, and the
original and normalized **full region text**. For an inline field that includes
the label and separator. Source IDs refer back to the original OCR result,
which retains raw predictor JSON and polygons. A field can survive repeated
identical validated readings. It becomes ambiguous when supported readings
compete or a box could represent multiple fields. The threshold is inclusive
and configurable. Confidence is the minimum relevant OCR source score;
`0.80` is a test policy, not a calibrated probability.

- `valid`: supported, unambiguous parse with sufficient source confidence.
- `missing`: no usable value was located, including cases with no recognized
  anchor. This does not prove a field was absent in the original document.
- `ambiguous`: competing assignments, unreadable markers, missing currency or
  calendar context, or an unsupported date order/type.
- `low_confidence`: supporting OCR scores fall below the configured floor.
- `invalid`: the observed value violates the supported syntax or bounds.

Unresolved fields have no published normalized value. Low-confidence text is
kept as evidence without parsing it into a structured value. For numeric and
written amounts, the internal check returns `match`, `mismatch`, or
`unresolved`. It compares exact integer rials only when both fields validate.
It is separate from document-versus-registration comparison and does not
produce a final consistency classification. See [normalization rules](text_normalization.md).

## Docker validation

From the repository root, prepare the optional synthetic fixtures with the
[dataset commands](dataset_design.md) and run:

```bash
docker build --target dataset-tools -t chequeguard:stage9-validation .
docker run --rm --cpus=2 --memory=1g --network none \
  -e CHEQUEGUARD_TEST_DATASET=/data/datasets/generated \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  --entrypoint python chequeguard:stage9-validation -m unittest discover -s tests
```

All 77 tests passed on Debian in this network-disabled Docker run, including
21 new tests for normalization and extraction. The extraction integration
test feeds reference transcriptions and simulated
OCR boxes from all 175 unique Stage 6 images, across three layouts. Its
simulated geometry is based on untilted print positions. Unreadable or
missing reference values are omitted instead of supplying latent text. This
checks field parsing and evidence rules with known OCR input; it does not
measure OCR, geometric robustness on degraded images, or real-document
accuracy. Live OCR is still blocked on the target CPU as documented in the
[Stage 8 evaluation](../reports/ocr_initial_evaluation.md).
