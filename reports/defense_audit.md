# Defense audit • 29 December 2026

**Ready for a scoped research demonstration.** The system compares independent
registrations with synthetic document images. The default app can flag an
internal amount contradiction. It cannot confirm agreement with printed fields
while Persian OCR and an acceptance profile are unavailable. No result
establishes authenticity or detects forgery.

## Reproduction and findings

The local [synthetic corpus](../docs/dataset_statistics.md) matched the published
manifest SHA-256. The dataset suite checked 500 pairs, the 175 JPEGs and family
isolation. A visual check of CG-SYN-0009-v0 showed readable Persian labels,
digits and amount words with the synthetic watermark. This audit reused the
existing corpus rendered with Pillow 12.1.0. Regeneration under a different
renderer can change the manifest.

The [offline protocol](../docs/evaluation_methodology.md) ran with cached
pretrained weights, two CPUs, 4 GiB per container and networking disabled.
The current lock uses CPU PyTorch 2.10.0, Transformers 5.10.2 and
sentence-transformers 5.6.0. Two CLIP runs agreed exactly on 70 validation
and 80 test scores, with zero rejected inputs. BLIP generated captions for
all 29 distinct test images. No training or threshold tuning on test data
was performed. The test set has eight independent families.

| Method | Image text source | Correct out of 80 | Macro F1 | Sent to review¹ |
|---|---|---:|---:|---:|
| A · Rules | Reference transcript | 72 | 0.863 | 16 |
| B · CLIP alone | None | 56 | 0.275 | 0 |
| C · Rules and CLIP | Reference transcript | 64 | 0.530 | 32 |
| D · Rules with captions | Reference transcript | 72 | 0.863 | 16 |
| E · Full fusion | Reference transcript | 64 | 0.530 | 32 |

¹ Count of uncertain predictions, including cases with expected uncertainty.
The [comparison CSV](comparative_metrics.csv) was byte-identical on rerun.
The [historical study](evaluation_report.md) retains its original environment
and timings. Current validation boundaries were 0.237509 and 0.239061.
Raw cosines differed across releases. Neither set of boundaries is deployed.

CLIP alone predicted every test pair inconsistent. Its 70% accuracy equals
the inconsistent class prevalence. Rank AUC was 0.494. With reference text,
rules flagged 48 exact conflicts but accepted all eight purpose-only conflicts.
Fusion deferred those eight and all eight genuine matches. BLIP changed no
verdicts under this policy. Its captions mentioned “dictionary” on 14 of 29
images. A caption cannot verify text, and cosine similarity cannot establish
a field mismatch. These are repeat measurements on a known benchmark.

## Software checks and demonstration

- Docker runtime and dataset-tools builds, Compose configuration, pip dependency
  check, isolated Streamlit health and infrastructure status passed. The
  [offline suite](final_qa_report.md#repeat-the-automated-test-and-ocr-check)
  passed 124 tests with no skips. UI tests used Streamlit AppTest. A separate
  service run on CG-SYN-0009-v0 completed both model workers and reopened an
  uncertain SQLite result. No new browser or Windows qualification was run.
- The separate OCR probe exited 1 with missing Paddle. The prior
  [native CPU failure](ocr_initial_evaluation.md) remains unresolved.
  Geometry tests use simulated regions. CER, WER and native end-to-end
  accuracy remain unmeasured. Concurrent checks make this run unsuitable
  for latency comparisons.
- Follow the [Persian manual](../docs/user_manual.md). Upload the synthetic
  cheque, supply a short independent description and show the similarity,
  caption and missing OCR evidence. Then enter `۱۰۰ ریال` and `دویست ریال`.
  Show that the discrepancy comes from the registration itself. Disable BLIP
  and leave the description blank to demonstrate the same rule without model
  workers. Reopen the result in history and explain the skipped stages.
