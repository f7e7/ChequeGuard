# Stage 13: Scientific evaluation of ChequeGuard

The strongest result was from deterministic comparisons **given ideal reference transcriptions**, not from a working OCR pipeline. That diagnostic found all 48 test pairs with exact field contradictions. The full diagnostic kept those findings and sent the eight semantic-only conflicts to review, but it also sent all eight genuinely consistent pairs to review. BLIP changed no verdicts under the implemented policy. This synthetic corpus is **not a representative real-world banking dataset**.

## What ran and what did not

On December 2, 2026, the experiment scored 70 validation pairs and 80 held-out test pairs with native multilingual CLIP and captioned 29 unique test images with native BLIP. The test pairs represent only eight independent source families. The 350 train/development pairs were unused. All models ran offline on the Debian i5-2400S (four cores, AVX, no AVX2/FMA); the Docker runs used two CPU threads, a two-CPU quota and a 4 GiB limit. Host: Debian 13, Docker `26.1.5+dfsg1`. Container: Debian 12, Python `3.11.18`, PyTorch `2.10.0+cpu`, Transformers `4.57.6`, sentence-transformers `5.2.0`; checkpoint identities are in the [result JSON](evaluation_results.json).

The Stage 13 runtime probe reported that PaddlePaddle was absent from the default Docker image. That exclusion follows the [earlier native failure](ocr_initial_evaluation.md): the selected wheel raised `SIGILL` when imported on this CPU. Native A, C, D and E were therefore **blocked**. Their results below substitute the visible synthetic reference transcription for OCR and exercise actual normalization, extraction, comparison and fusion, with actual CLIP/BLIP where applicable. These results measure decision behavior under idealized OCR; they are not native accuracy estimates. Native OCR CER, WER, latency and peak memory, and native end-to-end latency and peak memory, are unavailable. They are `null` in the JSON.

## Held-out comparison

There were 8 expected consistent, 56 inconsistent, and 16 uncertain pairs. All metrics treat `uncertain` as a class. A missed inconsistency sent to review is a false negative for the inconsistent class, but it is not a false acceptance.

- **A — Rules with reference transcripts:** 90.0% accuracy, 0.863 macro F1, 20.0% uncertain. Inconsistent-class precision was 100.0% and recall 85.7%; false-positive rate was 0.0%. All six exact conflict categories had 8/8 correct classifications and expected flags. All 16 missing/unreadable pairs abstained. The eight semantic-only conflicts were incorrectly accepted because the checked fields agreed.
- **B — Native CLIP only:** 70.0% accuracy, 0.275 macro F1, 0.0% uncertain. It labeled all 80 pairs inconsistent, exactly matching the majority-class baseline on this split. Inconsistent-class recall was 100.0% and its false-positive rate was also 100.0%. It made no exact conflict-category findings.
- **C — Rules with reference transcripts + real CLIP:** 80.0% accuracy, 0.530 macro F1, 40.0% uncertain. It retained every exact conflict, accepted none of the eight semantic-only conflicts, and also accepted none of the eight genuine matches. All 16 were sent to review.
- **D — Rules with reference transcripts + real BLIP:** Same verdicts as A. The caption policy records descriptions without letting them vote.
- **E — Full fusion with reference transcripts and both real models:** Same verdicts as C. It correctly flagged 48 exact conflicts and abstained on the remaining 32 pairs. It confirmed no semantic-only conflict. The apparent false acceptance rate for expected inconsistent pairs fell from 8/56 in A to 0/56 in E, at the cost of automatic acceptance recall falling from 8/8 to 0/8. This trade-off was driven by indiscriminate CLIP abstention on exact matches, not demonstrated semantic discrimination.

The [confusion matrix](confusion_matrix.png), [CSV](comparative_metrics.csv), and [JSON](evaluation_results.json) record the class counts, false-positive/negative rates, per-class precision/recall/F1 and per-category results. The JSON distinguishes absent metrics from zero values.

## CLIP and BLIP findings

The CLIP gates were fixed on the validation families at **0.237659** and **0.239221** (validation macro F1 **0.330**). No test input failed to score. Yet the maximum of all test scores was **0.236344**, below both gates; the [similarity plot](clip_similarity.png) shows this directly. The held-out median cosine was **0.223353** for consistent pairs and **0.225731** for inconsistent pairs. Rank AUC for consistent versus inconsistent was **0.494** (0.5 is the no-ranking reference). Among same-image contrasts, the correct registration scored higher in **5/8** numeric amount edits and **4/8** purpose edits. The distributions overlap and show no useful separation under this setup. Do not select replacement gates from these test results.

BLIP did not use an explicit cheque term on any of the **11 cheque images** by the fixed lexical audit. It mentioned a payment on one cheque. On the 18 receipts/vouchers, five captions used the ambiguous “check card” phrase. Fourteen of 29 captions included “dictionary”; one receipt was described as “a picture of a person's visa card.” These are generated descriptions, not evidence that the image contains those objects. The lexical audit measures mentions, not recognition accuracy.

## Ablation and runtime

Removing BLIP from E changed **0/80** verdicts. Removing CLIP changed **16/80** verdicts, including those eight incorrect acceptances that exact comparisons cannot catch and the eight correct acceptances that CLIP suppressed. Removing OCR while keeping the full policy changed **37/80** verdicts; 11 conflicts remained because they were detectable within the submission alone. Disabling exact comparisons while retaining coverage and contextual gates changed **48/80** verdicts, and all 80 pairs went to review. The evidence supports keeping deterministic checks as the primary mechanism, keeping BLIP descriptive, and withholding a deployed CLIP acceptance profile. It does not show that a different, independently validated context model or policy could never improve results.

The CLIP worker took **20.10 s** to load and **0.572 s median per unique test image group** after excluding model load (0.333–3.049 s, with variable numbers of texts per image and cache reuse). Peak RSS was **1.22 GiB**. The BLIP worker took **22.68 s** to load and **4.879 s median per image** for generation and decoding (4.151–7.425 s); peak RSS was **1.75 GiB**. In the separate summary run, median image preprocessing was about **39 ms** per test image and median transcript/rules fusion was under **1 ms** per pair. These are separate measurements, not an end-to-end runtime estimate. BLIP added measurable compute with no observed classification gain in this implementation.

The full offline Docker suite passed all 109 tests, including the two real model tests. The model-free run passed 107 tests and skipped those two.

## Validity limits

Labels and source splits were unchanged. The validation and test families were disjoint, but related registrations reuse images within a family, and many examples share a generator/template. The small test set and constructed class proportions make the percentages descriptive. Ideal transcript injection removes the very recognition failures a deployed system would face. A future study needs a working, independently evaluated OCR runtime and a separately partitioned, authorized corpus covering real layouts, handwriting, capture conditions, and naturally occurring discrepancies before any operating-point claim. See the [complete protocol and Docker commands](../docs/evaluation_methodology.md).
