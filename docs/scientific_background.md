# ChequeGuard — scientific background and reasoning design

Stage 2 · 2026-12-01. Read [model selection](model_selection.md) for architectures, sources, licenses and resource estimates, and [model comparison](model_comparison.md) for the evaluation protocol. Stage 1 hardware and dependency constraints remain binding.

## 1. Define the scientific task before choosing a score

The primary input is a document image **I** and independently supplied registration text/fields **R**. The hypothesis is whether their supported content agrees. A second task checks internal agreement between the image's numeric amount and amount in words. These tasks must be labelled separately: an internally inconsistent cheque can still match one submitted field.

This is content inconsistency detection, not a claim of forgery detection, legal validity, bank verification or financial authenticity. No bank database or signature-verification model is part of the selected method. A consistent pair can still be fraudulent; a real document may have a transcription error.

Operational outcomes should be **inconsistency detected**, **no inconsistency detected within evaluated fields**, or **insufficient evidence/manual review**, with field-level states. Avoid labelling a document authentic because a model gave a high score. Source availability and uncertainty must be visible.

## 2. What the model objectives actually support

CLIP learns separate image and text embeddings using contrastive correspondence supervision. For unit-normalized embeddings, cosine similarity is `s(I,T) = v(I) · u(T)`, in [-1,1]. It is a measure of compatibility in that learned space, not a field-equality test or a calibrated probability. Softmax over candidate descriptions changes when the candidate set changes; it is not the probability that a cheque registration is correct. The original task is documented in [Radford et al., 2021](https://arxiv.org/abs/2103.00020).

Multilingual distillation maps translated sentences toward teacher embeddings; it can extend language coverage without changing the image tower. It does not impose an arithmetic or calendar-consistency objective. See [Reimers and Gurevych, 2020](https://arxiv.org/abs/2004.09813). ChequeGuard uses an already pretrained distilled checkpoint; no distillation/training is proposed here.

BLIP's broader pretraining framework combines understanding and generation tasks and uses caption bootstrapping. The selected downstream artifact generates captions from images. It must not be confused with BLIP retrieval/ITM checkpoints or assumed to return a match/non-match logit. See [Li et al., 2022](https://arxiv.org/abs/2201.12086) and the [captioning checkpoint card](https://huggingface.co/Salesforce/blip-image-captioning-base).

OCR is a localization-and-transcription stage: find text regions, recognize sequences, retain geometry/confidence. Differentiable-binarization detection explains the DB detector component; it is not itself a language model or structured-field parser. See [Liao et al., DB, 2019/2020](https://arxiv.org/abs/1911.08947). Persian capability is supported by the selected recognizer's official mapping and dictionary, not by the DB objective.

## 3. Why CLIP cannot establish exact cheque-field agreement

The following are proposed diagnostic cases, not observed model outputs:

| Field | Controlled difference | Why a global similarity score is insufficient | Required check |
| --- | --- | --- | --- |
| Amount | `۵۰۰۰۰۰۰ ریال` versus `۵۰۰۰۰۰۰۰ ریال` | One extra zero has little visual area and a similar linguistic context | OCR digits, explicit units, integer equality |
| Date | `۱۴۰۵/۰۹/۱۰` versus `۱۴۰۵/۰۹/۱۱` | One character changes while the document remains visually similar | OCR plus valid Solar Hijri date parsing and exact comparison |
| Recipient | `علی رضایی` versus `علی رضا` | Shared tokens and approximate semantics do not establish identity | Field-localized OCR and conservative name comparison |
| Bank | `بانک ملت` versus `بانک ملی` | Similar strings, layout priors and logos can dominate global vectors | OCR of bank label, explicit aliases/template provenance |
| Amount in words | `پنج میلیون ریال` versus `پنجاه میلیون ریال` | Small word changes have large numeric consequences | Deterministic number-word parser and unit conversion |

CLIP ViT-B/32 processes a resized 224-pixel image with 32-pixel patches; small cheque text may be illegible before encoding. Its contrastive objective rewards overall correspondence, not guaranteed digit preservation. Persian language mismatch adds another failure mode for original English CLIP. Even multilingual encoding does not repair insufficient visual resolution or force exact numeric semantics.

Compositional weaknesses are independently documented in the ARO study, [Yuksekgonul et al., 2023](https://arxiv.org/abs/2210.01936). That supports caution about relations/order; it is **not** a published measurement of Persian cheque-field error rates. Predicting failure on these cheque examples is a research hypothesis to evaluate.

Crops can improve visual detail but do not turn CLIP into OCR. Candidate prompt choice, token truncation and bank-template bias can change similarity. Use semantic scores to flag coarse contextual disagreement and measure their actual incremental benefit.

## 4. Structured extraction and deterministic comparison

Use OCR line boxes and the image coordinate system to identify fields with template regions, anchor labels and deterministic parsing. Do not assume a single right-to-left string order handles digit runs. Preserve both OCR strings and the ordered boxes used for each field. Unknown templates should fail to uncertainty rather than use arbitrary nearest text.

A proposed field evidence record contains: field name; submitted raw/normalized value; OCR raw/normalized value; bounding polygon/crop reference; OCR score; parsing status; unit/calendar; rule identifier/version; and comparison result. Model versions, image hashes and preprocessing settings belong to document provenance. This is a specification, not implemented application code.

Normalization must be field-specific:

- Convert Persian and Arabic-Indic digit glyphs to ASCII; preserve identifier leading zeros. Normalize spacing, Arabic/Persian yeh/kaf and appropriate Unicode forms while retaining originals. Do not erase meaningful distinctions in names.
- Parse integer monetary values with explicit currency units. Use 1 toman = 10 rials only when established by a visible field label or a documented template. A missing unit is unknown, not an assumed rial. Do not use binary floating-point for equality.
- Parse Persian amount words through a documented grammar for units/tens/hundreds/scales and conjunctions. Reject unsupported/ambiguous sequences rather than guessing. Compare numeric amount, written amount and submitted amount as separate constraints.
- Validate Solar Hijri month/day and leap-year boundaries with an independently tested calendar implementation. Require calendar/century evidence; invalid or ambiguous dates cannot become a match through string cleanup.
- Compare names conservatively after reversible normalization. An edit-distance suggestion can aid review but cannot prove recipient identity. Use explicit reviewed bank aliases, not an ungrounded semantic similarity match. A logo alone is not a verified bank-name transcription.

Deterministic rules remove model variability from equality checks; they do not make incorrect OCR true. An apparent mismatch from low-confidence handwriting must carry its uncertain origin. OCR character probabilities and line scores are not automatically calibrated correctness probabilities for amounts or identities.

## 5. BLIP's supporting role and its dependence on the image

An English caption can offer a compact description of coarse content: a document-like image, an unrelated street photo, or a visibly different scene. It may also produce an unhelpful generic caption. The selected model was not demonstrated here to read Iranian cheque fields. Hallucinated names, amounts, dates and bank labels must never be treated as observations.

Use a neutral/empty caption prompt and bounded greedy generation. Record the caption, decoding settings and whether it was missing or failed. Avoid injecting expected recipient/amount into a prompt, which would contaminate the claimed supporting evidence. If comparing English captions to Persian supplied text, use the aligned multilingual text space experimentally; do not rely on an external translation service or an English-only embedding comparison across languages.

A caption is derived from the same image as CLIP. A CLIP score of that caption against the image is not independent confirmation that the external registration agrees. Text similarity between an image-derived caption and image-derived OCR is also not a valid external-consistency test by itself. Keep supplied text independent, and label caption-derived channels as correlated. No BLIP ITM score is created by renaming caption likelihood.

## 6. Explainable fusion proposal

Start with a transparent decision list rather than a learned generative judge or an arbitrary weighted average. Separate **exact-field status**, **context status**, and **document-level review status**.

1. Check image quality, field localization, OCR/parser validity and required field coverage. Missing/unreliable required evidence is unresolved, never a successful match.
2. A supported exact contradiction sets the affected field to mismatch and reports both values, crop and rule. Another unknown field does not erase the detected contradiction; retain the unknown status as well.
3. High CLIP similarity or a plausible caption cannot override a supported field mismatch. Low similarity alone should produce contextual concern/review unless separately validated for a specific document-category test.
4. Exact agreement across the declared evaluated fields permits “no inconsistency detected in those fields” only when required coverage/quality criteria are met. Contextual conflict can still require review; it must not be labelled an exact-field mismatch.
5. A missing/failed semantic or caption stage is marked unavailable. If that stage is required by the evaluation protocol, the overall result is incomplete/review, not an invented neutral score.

Illustrative evidence: image OCR says `۵۰۰۰۰۰۰ ریال`, submission says `۵۰۰۰۰۰۰۰ ریال`; after validated parsing the report states normalized integers 5,000,000 and 50,000,000 rials, rule `amount_exact_equality`, mismatch, with the amount crop. This remains a mismatch even if a generic “cheque” caption and CLIP score agree about document type. This example is synthetic and is not a result from a model run.

Thresholds for OCR reliability and semantic concern must be selected on local validation data, frozen before test evaluation, and reported alongside abstention. Do not multiply uncalibrated OCR/CLIP/caption scores into a purported probability. Evidence fusion is explainable because every outcome can be traced to observed fields and explicit rules; a textual explanation alone is not evidence that a neural model reasons correctly.

## 7. Research claims that this design can test

Proposed hypotheses: OCR plus rules should outperform global similarity on exact field changes; multilingual text encoding should improve Persian contextual discrimination relative to English CLIP; BLIP may help coarse mismatch review but may add little exact-field utility. These are hypotheses, not established results.

Use real representative documents, minimal controlled field differences, near-duplicate-safe splits and ablations. Measure OCR, extraction, comparison, selective decision quality and CPU resource costs separately. If CLIP/BLIP offer no held-out benefit, report that negative result rather than increasing their decision weight to satisfy an expected narrative. The value of comparing methods academically does not depend on proving every model useful.

All models remain frozen and local. Rule selection and threshold calibration are not training a model from scratch. Fine-tuning, cloud APIs, Qwen/GPT/Gemini/LLaVA and an LLM reasoning engine are outside this method.
