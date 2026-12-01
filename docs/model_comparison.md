# ChequeGuard — model comparison and evaluation protocol

Stage 2 · 2026-12-01. This document contains design comparisons and planned experiments, **not benchmark results**. Full per-model sources, architectures, licenses and resource assumptions: [model selection](model_selection.md). Scientific task and decision rules: [scientific background](scientific_background.md).

## 1. Candidate comparison

Resource figures below are unmeasured allowances for CPU FP32/batch one, carried forward from Stage 1. Parameter bytes, serialized artifact size, peak RAM and complete framework disk usage are different quantities.

| Candidate | Verified task/language basis | Size reference | Estimated process RAM and relative cost | License/provenance | Decision |
| --- | --- | --- | --- | --- | --- |
| PP-OCRv5 mobile detector | Text localization; recognition language is supplied separately | ~4.69 MB detector parameters file, official metadata | OCR pair: 0.5–2 GiB initially; detection cost scales with pixels | Apache-2.0, official PaddlePaddle card | Select for lightweight localization |
| Arabic PP-OCRv5 mobile recognizer | Textline transcription; official mapping explicitly includes Persian | ~7.92 MB parameters file, not 22.83 MB | OCR pair allowance above; cost grows with crop count and width | Apache-2.0, official PaddlePaddle card | Select conditionally; Persian cheque accuracy unknown |
| Original CLIP ViT-B/32 | Image/text retrieval-style embedding; English-oriented text | ~151M parameters; ~0.60 GB FP32 estimate | 1–3 GiB; fixed image/text forward passes | MIT upstream OpenAI repository | Shared image tower and English baseline |
| Sentence-Transformers multilingual CLIP text path | 50+ languages including `fa`, aligned to original CLIP image space | ~135M parameters; ~0.54 GB FP32 estimate | 2–4 GiB paired-stack allowance; text forwards can be cached | Apache-2.0 text checkpoint; image tower separate | Select for Persian semantic evidence |
| OpenCLIP with original OpenAI weights | Implementation alternative, same intended embedding space if configured identically | Same ViT-B/32 scale | Similar cost; no reason for duplicate resident weights | MIT code; original weights retain provenance | Optional equivalence control, not an extra vote |
| OpenCLIP LAION ViT-B/32 | Distinct English-trained contrastive checkpoint | ~151M scale, ~0.60 GB FP32 estimate | Similar 1–3 GiB allowance | MIT on specified LAION checkpoint card | Optional later baseline; no guaranteed multilingual alignment |
| M-CLIP XLM-R Large text encoder + original image tower | Separate multilingual text-model project; Persian cheque performance not established | ~560M text-backbone scale; ~2.2 GB FP32 before image tower, estimate | Allow roughly 4–8 GiB for paired process, estimate; heavier text cost | Project MIT code; checkpoint/base notices need separate review | Defer; smaller explicitly Persian-listed option preferred |
| BLIP image-captioning Base | Image-to-English caption generation; not ITM | ~247M scale; ~990 MB published PyTorch checkpoint | 2–5 GiB; autoregressive output length increases work | BSD-3-Clause checkpoint card | Select as bounded supporting evidence |
| Deterministic parser/comparator/fusion | Exact normalized-field checks with explicit unknown states | No pretrained weights | Small relative to models; linear string/field processing | Future project implementation, not yet licensed code | Required primary decision logic |

Official evidence: [Paddle detector](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det), [Paddle recognizer](https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec), [multilingual language mapping](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html), [CLIP config](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json), [multilingual checkpoint](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1), [OpenCLIP repository](https://github.com/mlfoundations/open_clip), [LAION checkpoint](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K), [M-CLIP checkpoint](https://huggingface.co/M-CLIP/XLM-Roberta-Large-Vit-B-32), [BLIP checkpoint](https://huggingface.co/Salesforce/blip-image-captioning-base).

All neural candidates are **unverified locally** on the AVX-only i5. Published CPU examples establish an available execution route, not exact-wheel compatibility or throughput. BLIP's nominally larger work differs from OCR's variable many-crop workload; do not assert a measured speed ranking. No GPU route is assumed, no large/server backbone is selected, and no fixed seconds/document target is invented.

## 2. Dataset and ground truth proposal

Define the unit as one document image plus independently supplied text/registration fields. Obtain representative authorized Iranian cheque/document samples with separate ground-truth transcriptions, field boxes and field-level agreement labels. Keep printed and handwritten subsets distinct. Record document category, bank/template, capture conditions, script/digit variants, currency unit, calendar and any unreadable field.

Use double annotation/adjudication for critical amounts, names and dates. Ground truth must not be generated by the same OCR model being evaluated. A difficult unreadable image may lack an assessable field label; preserve this as an uncertainty/coverage condition, not a ground-truth match. Document the source of every unit/calendar assumption.

Include three complementary negative types:

1. **External registration changes:** hold image fixed and alter exactly one submitted field. Cover inserted/deleted zero, rial/toman confusion, adjacent date, name substitution, similar bank name and numeric-versus-written amount. This isolates registration inconsistency without editing the image.
2. **Realistic paired mismatches:** pair an image with another document's fields, including similar templates and amounts. Include unrelated images as an easier coarse-context subset, not the majority of negatives.
3. **Internal contradictions:** separately label numeric amount versus words and other declared internal constraints. Any synthetically edited images need manual verification, matched benign edits and a separate reporting category to expose editing artifacts.

Include benign changes that should remain equal: Persian/Arabic-Indic/ASCII digits, accepted spacing and letter variants, explicit equivalent currencies and valid normalized date formats. Include genuinely ambiguous units, missing fields, crop loss, blur, rotation and stamps, which should elicit abstention. Do not claim support for untested handwriting from printed accuracy.

Split original physical documents and all derived crops/edits/pairs together. Group near duplicates and prevent recipient/account identifiers from leaking when feasible. For template generalization, add a separate bank/template-held-out test, since an in-template split answers a different question. Avoid a label/template confound in which a bank appears only among negatives. Freeze validation/test splits and candidate prompts before scoring. Dataset size is currently unknown; choose counts from available labelled material and report uncertainty rather than inventing a power claim.

## 3. Experiments and ablations

Keep pretrained weights frozen. Reuse cached embeddings/captions for consistent preprocessing and revisions. Use the same held-out pairs for paired comparisons.

| Experiment | Inputs and decision evidence | Question answered |
| --- | --- | --- |
| A: English CLIP baseline | Original image/text towers; English-authored parallel labels or controlled English descriptions | How well does generic coarse alignment work? Do not treat Persian-through-English-CLIP as validated Persian support |
| B: Multilingual CLIP baseline | Same original image tower, selected multilingual text path, Persian supplied descriptions | Does explicit Persian text coverage help contextual discrimination? |
| C: OCR + deterministic rules | OCR-localized fields versus independent submitted fields | How strong is the required exact-field baseline? |
| D: C + multilingual semantic channel | Same exact rules; added separate context/review channel | Does semantic evidence reduce failures without hiding field contradictions? |
| E: D + BLIP support | Frozen BLIP caption plus documented fusion policy | Does caption support add utility beyond its latency and correlated evidence? |
| Oracle transcription control | Ground-truth fields with the same deterministic comparator | How much error comes from OCR/extraction rather than rules? |
| Optional implementation control | Original CLIP weights loaded through OpenCLIP and reference loader | Are scores/preprocessing equivalent within measured tolerance? This is not a new pretrained-model comparison |

For A/B language comparisons, author/adjudicate parallel English/Persian descriptions offline without cloud translation. Separate language effects from image encoder changes. Predeclare prompt sets and scoring aggregation; do not choose the best prompt using test labels. If adding a LAION baseline, use its own matched text tower and keep it separate from the distilled original-CLIP pairing.

Report full-image versus selected-field-crop experiments separately; crop localization must not use test ground truth except in an explicitly named oracle control. Include runtime failures and unavailable-stage cases in end-to-end coverage. Caption-only results, if explored, are a weak exploratory contextual baseline, not a field verifier or ITM system.

## 4. Metrics

**OCR/localization:** detection precision/recall at a declared overlap policy; character error rate and word error rate with raw and normalized variants reported; whole-line exact accuracy; field-specific digit/name/date accuracy; right-to-left order errors and missing-field rate. CER is `(substitutions + deletions + insertions) / reference characters`; micro/macro aggregation must be specified. Give raw errors too so normalization cannot conceal OCR mistakes.

**Structured extraction:** field localization/assignment accuracy, parse success, correct unit/calendar rate, exact normalized-field accuracy, and numeric-versus-words consistency accuracy. Isolate template-assignment errors from transcription errors. Failed parsing is not equality.

**Decision quality:** inconsistency is the positive class. Report precision, recall, F1, confusion matrices and false-negative rate for each field and overall. For exploratory semantic scores use AUROC and especially AUPRC on the declared class mix; state whether score direction is inverted for inconsistency. Report real and synthetic negatives separately. Scores from different encoders are not automatically comparable on the same numeric threshold.

**Abstention:** report automatic coverage, abstention/review fraction and error among accepted decisions. Give the full three-way outcome counts, plus the conditional binary metrics; never exclude reviews without disclosing their number. A system that abstains on every difficult cheque must not appear perfect. Compare methods at matched review rates or publish risk–coverage curves.

**Incremental benefit:** compare D versus C and E versus D on identical pairs at predeclared review/false-negative constraints. Bootstrap confidence intervals by source document group, not individual near-duplicate pair. Report effect size and uncertainty; avoid a significance claim without sufficient independent samples. For captions, annotate whether descriptions are relevant, generic or hallucinated; BLEU/CIDEr are secondary only if suitable human reference captions exist and do not measure exact-field detection.

**Resources:** measure cold process startup/model load, warm stage latency, end-to-end latency and documents/minute; median and p95 with run counts; peak RSS, container memory, CPU threads, input size, line count, output tokens and disk/cache bytes. Separate first acquisition time from inference. Record all revisions, dependencies and Docker digest. No benchmarks are run in Stage 2.

## 5. Calibration and evidence policy

Choose thresholds only on validation data. Fix the OCR reliability gate, required field list, semantic concern threshold and any caption-based contextual rule before testing. Tune for the project's stated false-negative/review tradeoff, which has not yet been supplied; do not invent a deployment threshold such as cosine 0.8.

A supported field mismatch remains visible regardless of high semantic scores. Missing/uncertain fields are unresolved, not matches. CLIP and captions may adjust contextual-review status but must not overwrite exact-field evidence. Generated captions, CLIP vectors and OCR originate in the same image and have correlated errors; do not count them as independent votes or multiply their scores as probabilities.

Explain each tested decision using raw/normalized compared values, crop coordinates, source confidence, parser outcome, rule identifier, semantic scores and caption provenance. Recompute the decision from the recorded evidence to check explanation fidelity. Use model-free fixtures for automated rule tests; real-model checks later must be opt-in and offline-cache-only.

## 6. Hardware-aware decision and stop point

The preferred combination is **mobile PP-OCRv5 Persian-capable OCR + deterministic field comparison + shared original CLIP ViT-B/32 image encoder/multilingual text encoder + BLIP Base caption support + rule-based fusion**. It offers the requested experimental components without an LLM judge, training from scratch or cloud inference.

Follow Stage 1's CPU-only Python 3.11 Docker candidate; first resolve its dependency graph and verify native operations, particularly Paddle and OpenCV, when installation is authorized. Keep one worker/two threads initially, bounded image sizes, FP32 batch one and sequential model stages. Retain 3–4 GiB cache and the 20–30 GiB working-space allowance; actual RSS/latency may require tighter residency or fewer crops. No AVX2/FMA/FP16/INT8 acceleration guarantee is made.

If BLIP adds no held-out value, report it as supporting experimental evidence with its cost and failures rather than assigning it decision authority. If OCR fails on handwriting, scope demonstrated capability to the validated subset and retain review. The thesis should compare methods honestly, including negative findings and uncertainty.

No packages installed, model files downloaded, model inference performed or application implemented. Stop here for review.
