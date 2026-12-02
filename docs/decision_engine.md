# Stage 12: Explainable evidence fusion

`chequeguard.decision.decide` evaluates one source image and its independently supplied registration. It returns `consistent`, `inconsistent`, or `uncertain`. The result describes disagreement or coverage within the checked scope. It does not authenticate a document, detect forgery, or judge the validity of a financial transaction.

## Evidence inputs and outputs

- Pass the lowercase SHA-256 of the original encoded image and a `Submission`. `fields` maps `FieldName` to raw values, including the Persian document type label (for example `چک`). `description` is the same independent text passed to CLIP. Supply explicit currency/date declarations when the values omit them. Keep missing keys absent; never reconstruct the submitted record from OCR or captions.
- Pass the Stage 8 `OCRDocument`, Stage 10 `ClipReport`, and Stage 11 `CaptionReport` if available. The engine is CPU-only deterministic logic. It reads no image file and initializes no model. OCR regions go through Stage 9 extraction with the applicable profile floor. The engine never extracts fields from a generated caption. Failed, skipped, or absent stages are passed as `None`.
- All three artifacts must match the source image hash. Each CLIP candidate now carries a hash of the UTF-8 description after NFC normalization and trimming. Only the single score with the submitted text hash is used; scores for alternatives, duplicates, and stale submissions are not substituted. Re-score older CLIP artifacts that have no candidate text hash. Hash checks prevent accidental cross-pair reuse; callers must provide artifacts from trusted stage code and keep the description independently tied to the submitted record.
- The result lists exact comparisons, both internal amount checks, conflict categories, provenance for accepted and rejected sources, source-region text and geometry, OCR confidence, submitted parse status/value, missing evidence by side and field, and stable decision/warning codes. It preserves the CLIP cosine and the BLIP caption when used, plus the profile and review record. `rationale`, `clip_context`, and `review_required` express uncertainty without producing a probability. The English `explanation` is a deterministic summary; the structured codes and evidence can drive Persian UI templates later.

```python
from chequeguard.decision import Submission, decide
from chequeguard.extraction import FieldName

submission = Submission(
    fields={FieldName.AMOUNT_NUMERIC: "۱۰۰ تومان"},
    description="چک تمرینی برای خرید تجهیزات",
)
result = decide(image_sha256, submission, ocr=ocr_document,
                clip=clip_report, blip=caption_report)
print(result.classification, result.rationale, result.missing_evidence)
```

This abbreviated submission cannot return `consistent`. The full profile requires all seven fields on both sides, a description, and all three usable stage artifacts. The default has no validated acceptance calibration. With the verified runtime still unavailable on the target Debian machine, pass `ocr=None`; the normal result is `uncertain` unless there is an independently supported conflict, such as contradictory submitted amounts. A caller that accepts a `VerifiedSemanticConflict` must verify reviewer authorization outside this library. Bind it to the same image and description hashes, include an attributed review reference and explain what visible content contradicts the submission. Do not construct it from model output or reference dataset labels.

The current stage does not wire the engine into Streamlit, SQLite, or the worker supervisor. See [the decision rules](decision_rules.md) for precedence and calibration.

## Docker verification

Run the suite with networking disabled. The decision tests use simulated OCR and model artifacts; no model weights are required. The mounted [Stage 6 dataset](dataset_design.md) enables the 80-pair held-out fusion regression; it supplies image bytes, registrations, and image-side reference transcriptions used as simulated OCR. It is not a measurement of OCR, CLIP, BLIP, or real-document decision accuracy.

```bash
docker build --target dataset-tools -t chequeguard:stage12-validation .
docker run --rm --cpus=2 --memory=1g --network none \
  -e CHEQUEGUARD_TEST_DATASET=/data/datasets/generated \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  --entrypoint python chequeguard:stage12-validation -m unittest discover -s tests
```
