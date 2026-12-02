# Stage 10: Initial multilingual CLIP evaluation

Measured on December 2, 2026 on the Debian Intel Core i5-2400S. The pinned
Sentence Transformers CLIP ViT-B/32 image tower and multilingual text encoder
ran locally in Linux amd64 Docker with networking disabled. Both checkpoint
snapshots came from the persistent model volume. SHA-256 verification passed
for the image weights, multilingual Transformer weights, and dense projection.
See the [integration guide](../docs/clip_integration.md) for revisions and commands.

## Protocol

Use the Stage 6 test split only. Take the fully consistent image from each
of the eight held-out source families and pair that same image with four
Persian descriptions. The matched description includes the submitted document
type, numeric amount, Solar Hijri date, recipient and bank. The factual near
miss uses the same description with only the numeric amount changed, taken
from the paired `amount_mismatch` sample. The clear context mismatch uses one
fixed description of a printed geometry worksheet. The unrelated control
uses one fixed description of a deer in a wooded mountain landscape. These
controls contrast a different printed-document context with a non-document
scene. The fixed control text is reused across images, so those scores are
not independent text samples. No OCR transcript, caption, or model-generated
text was used as input.

There were eight distinct images and 32 scores (eight per condition).
Texts used 21–70 tokens. The dataset manifest SHA-256 was
`8bd17545cc41ecd3afc02b5452e4bed32fcd1ab7b13a6685c2bf6a4e13851399`.
`scripts/evaluate_clip.py` emits the per-family results, summaries, revisions,
and timings. No thresholds were fit or chosen.

## Measured cosine distributions

Median, interquartile interval, and full range, rounded to four decimals:

- **Matched:** 0.2521 median, 0.2458–0.2536 interquartile, 0.2325–0.2640 range.
- **Clear context mismatch:** 0.2065 median, 0.1992–0.2089 interquartile,
  0.1797–0.2110 range.
- **Factual near miss (wrong amount):** 0.2499 median, 0.2438–0.2532
  interquartile, 0.2358–0.2637 range.
- **Unrelated:** 0.1532 median, 0.1491–0.1569 interquartile, 0.1392–0.1638 range.

Matched scores exceeded the worksheet and outdoor controls on all eight
images. They exceeded the wrong-amount scores on only **5 of 8**. The median
paired difference for matched minus wrong amount was 0.0009, with differences
ranging from −0.0033 to 0.0034. The overlap shows why broad context scores
cannot stand in for exact comparisons. The small synthetic sample and fixed
negative prompts do not establish population accuracy, calibration, or an
operating threshold. Date, recipient and bank substitutions were not measured
in this probe and must also remain the responsibility of exact field logic.

## Resource measurements

CPU FP32, two PyTorch threads, a two-CPU quota, and a 4 GiB container limit.
The measured first model load was **20.71 s**. Document scoring excluding
model load (one image and four candidates, with the repeated control texts
eligible for cache hits) took a median of **1.27 s** with a 1.13–1.43 s range.
Peak worker process RSS was **1.21 GiB** (1,271,576 KiB); this is a process
high-water mark, not a container budget or a prediction for every workload.
The three weight files total approximately 1.15 GB. No GPU or network
inference was used. WSL2, additional checkpoint pairs, real document
accuracy, and end-to-end OCR were outside the experiment.

The full Docker suite passed all 83 tests with the opt-in real-model test
enabled. The run without model weights passed 82 tests and skipped that one
opt-in test.
