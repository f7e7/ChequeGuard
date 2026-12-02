# ChequeGuard: Image–Text Inconsistency in Financial Documents

«طراحی و پیاده سازی روشهای تشخیص ناسازگاری معنایی میان متن و تصویر به کمک مدلهای چندوجهی (کاربرد آن در ثبت چک یا اسناد معتبر)(تحلیل و مقایسه)»

Final academic report — December 2026

## Abstract

ChequeGuard compares an independently entered registration with the image of a Persian financial document. The prototype separates exact field verification, coarse image–text similarity, generated captions, and unresolved evidence. The research used 500 **synthetic** image–registration pairs; the held-out comparison used 80 pairs from eight source families. The selected Persian OCR runtime could not initialize on the target CPU. With visible reference transcripts substituted for OCR, deterministic rules flagged all 48 exact-conflict pairs but accepted the eight purpose-only contradictions. Adding multilingual CLIP sent those eight contradictions and all eight genuine matches to review. Native CLIP alone labeled all 80 pairs inconsistent under the frozen validation thresholds. BLIP changed no verdicts under the implemented policy. Separate deployment QA verified the partial browser workflow and measured a median of 52.05 s per analysis over three synthetic documents on CPU. The results support keeping exact comparison and visible uncertainty central to the design; they do not establish native OCR accuracy, a deployable acceptance threshold, or document authenticity.

**Keywords:** Persian document processing; optical character recognition; multilingual CLIP; BLIP; deterministic comparison; abstention; synthetic evaluation.

## چکیده

چک‌گارد نمونه‌ای پژوهشی برای بررسی سازگاری میان تصویر سند مالی فارسی و اطلاعات ثبت‌شده از منبعی مستقل است. داده‌ها کاملاً ساختگی‌اند: از ۵۰۰ زوج تصویر و ثبت، ۸۰ زوج از هشت خانواده در آزمون نهایی به‌کار رفتند. اجرای OCR فارسی روی پردازندهٔ هدف ممکن نشد. در آزمایش تشخیصی با رونویسی مرجع، قواعد قطعی هر ۴۸ اختلاف فیلدی را شناسایی کردند. افزودن CLIP هشت اختلاف مربوط به هدف تراکنش و هر هشت زوج واقعاً سازگار را برای بازبینی فرستاد. توصیف‌های BLIP در سیاست به‌کاررفته هیچ حکم نهایی را تغییر ندادند. این نتایج دقت خوانش اسناد واقعی را نشان نمی‌دهند و برای تأیید اصالت سند، تشخیص جعل یا تصمیم بانکی کافی نیستند.

## Chapter 1 — Introduction

### 1.1 Problem and motivation

A registration can describe the right kind of document while giving the wrong date, recipient or amount. Conversely, the amount in digits and its written equivalent may differ in appearance yet denote the same integer after an explicit unit conversion. A document-level similarity score does not answer either question. Registration review needs a decision that identifies what differed, what could be compared, and what remains unreadable or uncertain.

ChequeGuard studies this distinction for Persian cheque-like documents, receipts and vouchers. Its objective is to compare deterministic and multimodal evidence on controlled examples and to implement a local prototype that exposes the basis for its output. The study distinguishes a confirmed inconsistency from an abstention and independently reports whether a software component actually ran.

### 1.2 Research questions and scope

1. Given legible, correctly localized image-side text, which exact contradictions can typed field rules resolve without a multimodal model?
2. Can a paired multilingual CLIP configuration discriminate correct registrations from exact and semantic near misses when thresholds are frozen on separate source families?
3. Which verdicts change when CLIP, BLIP, the image-side transcript input or exact comparisons are removed?
4. Which parts of the workflow run on the target CPU, and what latency and memory do the separately measured research and application workflows incur?

The study uses pretrained checkpoints without fine-tuning. It is limited to fictitious data, a small layout set and one verified Debian machine. It does not assess banking decisions, fraud, forgery, signatures, or legal authenticity. A cheque may agree with its registration and still be invalid or forged.

## Chapter 2 — Scientific background

### 2.1 OCR and Persian text processing

Optical character recognition converts pixels to text. A typical document pipeline first locates text regions, then recognizes their character sequences; a parser associates those sequences with document fields. Detection mistakes, recognition mistakes and field-assignment mistakes are distinct and can propagate. A recognizable digit sequence assigned to the wrong field is still unusable as evidence. PP-OCRv5 is an upstream multilingual OCR system; its recognition language map includes Persian in an Arabic-script checkpoint [R7, M3].

Persian rendering is right-to-left, but digit runs and mixed-script text must be processed in logical Unicode order rather than reversed. Canonical Unicode normalization and bidirectional rendering solve different problems [M4]. Persian-specific policies can map Arabic yeh/kaf variants and digit scripts while preserving meaningful differences, the original text, and field provenance. Financial interpretation additionally requires explicit currency units and calendar context.

### 2.2 Similarity, multilingual alignment and captions

CLIP learns separate visual and textual encoders through a contrastive objective that favors paired images and descriptions in a shared embedding space [R1]. Cosine similarity is the dot product of their L2-normalized embeddings. It is a scalar similarity measure and is not a calibrated probability of correctness. A digit, currency qualifier, name or date may change without moving a global embedding enough to separate correctness; resizing and center cropping can also omit field pixels. Changing aggregate similarity does not identify which field changed.

Multilingual sentence distillation can learn cross-language representations [R2]. Here the multilingual checkpoint supplies only the text encoder; the project uses the specific projected image encoder named by the published pairing [M1]. Equal vector sizes alone do not establish compatibility.

BLIP pretraining supports language–image understanding and generation tasks [R3]. The chosen Salesforce checkpoint [M2] is used strictly for image captioning, not as an image–text matching model. A plausible caption can omit fine print or describe objects that are not present. No caption is used as a transcript or as exact evidence for amounts or identities.

### 2.3 Exact comparison and interpretable decisions

Validated fields have explicit types. Amounts compare as integer rials after documented conversion; dates and party names use conservative typed or normalized equality. Provenance ties a finding to its observed region and submitted field. Missing, invalid, unreadable, ambiguous or low-confidence evidence is not treated as an equality or a difference. The system uses precedence and coverage rules rather than averaging model scores, field values and captions. This is a form of selective decision-making: abstention preserves a review option under uncertainty [R6], without inheriting the guarantees of that published method.

## Chapter 3 — Related work

Contrastive image–text pretraining provides transferable representations [R1], and multilingual distillation extends the range of admissible text inputs [R2]. Compositionality studies report that vision–language models can struggle to bind attributes or follow word order [R5]. These results motivate near-miss tests; they are not a benchmark for Iranian cheques. ChequeGuard's own same-image tests isolate changes to the registration while holding the image constant.

Document understanding systems such as LayoutLM learn from text and layout together [R4]. ChequeGuard instead uses a small deterministic label and geometry vocabulary so a field's assignment, normalized value and reason can be inspected. This gives up broad template coverage and cannot replace OCR. PP-OCRv5 addresses detection and text recognition [R7]; its published benchmarks and language mapping do not establish native compatibility on the i5-2400S or performance on historical cheques.

BLIP contributes a separate image-description channel [R3]. The project evaluates whether captions add useful visible context under a descriptive-only policy, not whether a trained caption classifier could improve performance. Selective classification motivates the distinction between abstention and incorrect acceptance [R6]. The project's policy does not supply a guaranteed risk bound or an acceptance threshold.

## Chapter 4 — System design

### 4.1 Architecture and deployment

The architecture puts the Persian RTL Streamlit UI, orchestration, deterministic checks and SQLite access in one Linux amd64 Compose service. CLIP and BLIP run as separate short-lived CPU child processes, in sequence. The application uses one analysis slot and bounded worker calls. Its ordinary inference resolves pinned model snapshots from a read-only cache and verifies files at cold load. The SQLite, runtime cache and output mounts are separate. The UI is configured for a local host port, and the verified deployment is a single-operator prototype [P4].

![Deployment diagram with browser, container components and persistent volumes](figures/final_architecture.svg)

*Figure 1. Verified local deployment. Dashed output edge denotes local logs and artifacts, not storage of browser-uploaded images.*

### 4.2 Input, evidence and output

A user supplies an image, independently recorded structured fields, and optionally a short Persian description. The image is validated and two previews are created; the original bytes and the model-specific preprocessing paths are distinct from the enhanced preview. The OCR design passes recognized regions and original-image geometry to the field extractor. This path is unavailable within the shipped app on the target CPU. CLIP consumes the uploaded image and independent description; BLIP consumes only the image. The decision engine takes typed submission values and available evidence, then emits a verdict, provenance, reasons and warnings. An SQLite snapshot backs the history view. Uploaded image bytes, filenames and the standalone description are not stored in history; entered fields and model output can remain in the database.

![Data flow showing validation, separate model channels and the unavailable OCR branch](figures/final_data_flow.svg)

*Figure 2. Analysis data flow. The dashed OCR branch is a designed component, not a working data source in the shipped configuration.*

### 4.3 Dataset design

The generator creates fictional document families and variants: correct registrations, six exact mismatch categories, a semantic purpose mismatch, missing evidence and unreadable evidence. Difficulty variants introduce visual degradation, while image and submission data are kept separate in the manifest. Some edited registrations intentionally reuse an image. Family-aware splitting therefore prevents a reused image or closely related registration from leaking across partitions [P1]. The synthetic generator covers Persian/Arabic character variants and Persian, Arabic-Indic and Western digit shapes. Rendered print and artificial degradation do not model real handwriting.

## Chapter 5 — Implementation

### 5.1 Runtime and OCR status

The released lock includes Python 3.11 in the image, CPU PyTorch 2.10.0, Transformers 5.10.2, sentence-transformers 5.6.0, OpenCV, Pillow, NumPy, Streamlit and SQLite. This is the Stage 15 runtime, not the Stage 13 experimental lock. Image input supports PNG, JPEG and single-page TIFF subject to encoded-size, pixel-count, dimensions and decoding checks. Profiles permit operations such as orientation correction, resizing, grayscale conversion, contrast enhancement, denoising and bounded deskewing. Derived images do not replace the input.

The Paddle adapter targets PP-OCRv5 mobile detection and the Arabic-script recognizer documented for Persian [M3]. Its contract preserves text, confidence, regions and geometry, including evidence below the rule threshold. The PaddlePaddle 3.3.0 qualification failed at import with SIGILL, including when oneDNN was disabled. The probe did not identify the faulting instruction. The release excludes Paddle and the default OCR capability probe reports missing. Adapter tests with simulated outputs establish the I/O contract, not recognition quality [P2, P4].

### 5.2 Parsing, comparison and model evidence

The normalizer keeps the original text and produces an NFC logical-order copy, maps common Persian/Arabic letter and numeral variants, and conservatively handles spacing and punctuation. It retains meaningful half-spaces. The extraction library supports known inline or geometry-bound labels and typed document type, numeric amount, written amount, Solar Hijri date, recipient, issuer, and bank. It does not silently infer currency or repair names. The amount grammar handles supported written numbers; one toman is converted to ten rials only with a known unit. Year-first Solar Hijri dates require calendar context and are validated within 1300–1499 [M5]. A threshold of 0.80 in the uncalibrated extraction guard is not an empirically validated probability or acceptance threshold.

The CLIP visual encoder is the ViT-B/32 projected tower of the paired checkpoint. The multilingual text pipeline uses DistilBERT, mean pooling and a learned projection to the same 512-dimensional space. Text exceeding 128 tokens is rejected rather than silently truncated. The model's crop may discard peripheral content on wide images. BLIP Base generates short unprompted captions without sampling, with one beam and a default cap of 16 new tokens. It is descriptive, not an OCR substitute. The pinned checkpoint revisions are in [References](references.md) and in the experimental JSON [P3].

### 5.3 Decision precedence and persistence

A supported exact difference, or an independently reviewed contradiction tied to the image and the submitted text, can yield **inconsistent**. A low CLIP score or caption cannot establish that contradiction. With no supported conflict, absence of critical evidence or a qualified profile yields **uncertain**. The full policy can return **consistent** only when required comparisons agree and the relevant evidence satisfies a validated profile. None is deployed. The browser can still flag a contradiction between the registration's numeric and written amounts; that is an internal registration finding, not an image-side verification.

The application binds model reports to their input identities, keeps the decision and supporting sources in versioned SQLite snapshots, and shows history in the Persian interface. The available output distinguishes comparison outcomes, missing evidence, CLIP cosine and BLIP caption. The application does not implement a human semantic annotation flow, bank authentication or an integrity claim about the physical document.

## Chapter 6 — Experiments and evaluation

### 6.1 Dataset counts and protocol

The manifest (seed 20261202) contains 500 pairs from 50 fictional source families and 175 unique JPEGs: 50 consistent, 350 inconsistent and 100 uncertain. Each of the ten design categories has 50 pairs; 250 pairs are clean and 250 degraded. The held-out 80 consist of 8 consistent, 56 inconsistent and 16 uncertain pairs [P1, P3].

| Split | Pairs | Families | Unique images | Use |
| --- | ---: | ---: | ---: | --- |
| Train/development | 350 | 35 | 122 | Unused in comparison |
| Validation | 70 | 7 | 24 | Select CLIP boundaries |
| Test | 80 | 8 | 29 | Frozen evaluation |

The runner checked family and image ownership across splits, unique IDs and encoded image hashes. CLIP scored validation and test registrations using submitted values, including the purpose, omitting labels to conserve tokens; neither ground truth nor image-side reference text entered CLIP. The qualitative BLIP audit used one caption per unique test image. In the transcript-assisted arms, only visible reference strings entered the OCR interface, using simulated regions and fixture confidence. Missing text was not restored from the generator's latent data. The diagnostic evaluates parsing and decision logic with idealized localization; it removes recognition and localization errors [P3].

The Stage 13 comparison ran offline with two CPU threads, a two-CPU quota and 4 GiB container limit on the Debian i5-2400S (AVX, no AVX2/FMA), with Python 3.11.18, PyTorch 2.10.0+cpu, Transformers 4.57.6 and sentence-transformers 5.2.0. No models were fine-tuned. Accuracy includes all three classes; macro F1 weights each class equally, with undefined class F1 contributing zero under the evaluation protocol. An inconsistent case sent to review is a false negative for the inconsistent class but not a false acceptance. Here false acceptance means predicting consistent for a reference-inconsistent pair.

### 6.2 Held-out comparative results

A is deterministic rules with reference transcripts; B is native CLIP with experimentally chosen boundaries; C adds native CLIP to the transcript/rules arm; D adds native BLIP captions; E uses both real models with the transcript/rules arm and the diagnostic fusion profile. Only B is a fully native classification arm in this comparison. Native A, C, D and E were blocked by OCR [P3].

| Arm | Evidence | Accuracy | Macro F1 | Uncertain | Inconsistency P / R |
| --- | --- | ---: | ---: | ---: | --- |
| A | Transcript + rules | 90.0% | 0.863 | 20.0% | 100.0% / 85.7% |
| B | Native CLIP only | 70.0% | 0.275 | 0.0% | 70.0% / 100.0% |
| C | A + CLIP | 80.0% | 0.530 | 40.0% | 100.0% / 85.7% |
| D | A + BLIP | 90.0% | 0.863 | 20.0% | 100.0% / 85.7% |
| E | A + CLIP + BLIP | 80.0% | 0.530 | 40.0% | 100.0% / 85.7% |

P and R are precision and recall for the inconsistent class. Its false-positive and false-negative rates were 0.0% and 14.3% in A/C/D/E, and 100.0% and 0.0% in B. CLIP-only accuracy equals the test majority-class baseline. The [CSV](../reports/comparative_metrics.csv) and [JSON](../reports/evaluation_results.json) include inconsistent-class F1, per-class results, per-category flag counts and undefined values.

### 6.3 Confusion counts and evidence quality

For each matrix below, both rows and columns are ordered consistent, inconsistent, uncertain. Rows are reference labels; columns are predictions. Counts are transcribed from the published JSON [P3].

| Arms | Reference | Predicted consistent | Predicted inconsistent | Predicted uncertain |
| --- | --- | ---: | ---: | ---: |
| A and D | Consistent | 8 | 0 | 0 |
| A and D | Inconsistent | 8 | 48 | 0 |
| A and D | Uncertain | 0 | 0 | 16 |
| B | Consistent | 0 | 8 | 0 |
| B | Inconsistent | 0 | 56 | 0 |
| B | Uncertain | 0 | 16 | 0 |
| C and E | Consistent | 0 | 0 | 8 |
| C and E | Inconsistent | 0 | 48 | 8 |
| C and E | Uncertain | 0 | 0 | 16 |

Across A/C/D/E, all 48 exact-conflict cases were correctly flagged (8/8 in each exact category), and all 16 missing/unreadable cases abstained. C and E reduced false acceptances from 8/56 to 0/56 but also reduced acceptance of true matches from 8/8 to 0/8. None of the eight purpose-only contradictions was confirmed by E. The [original confusion-matrix figure](../reports/confusion_matrix.png) provides separate panels for the five arms.

The validation sweep selected cosine boundaries 0.237659 and 0.239221 (validation macro F1 0.330). The highest test score, 0.236344, fell below both; therefore B marked every pair inconsistent and the fusion profile sent all otherwise exact matches to review. Median cosine was 0.223353 for consistent pairs and 0.225731 for inconsistent pairs; consistent-versus-inconsistent rank AUC was 0.494. The correct registration scored higher in 5/8 matched numeric edits and 4/8 purpose edits. No test score failed to compute. These results do not justify tuning a replacement threshold on the test set [P3].

![Original held-out cosine distributions and frozen validation boundaries](../reports/clip_similarity.png)

*Figure 3. Original Stage 13 score plot. A threshold fitted on validation did not separate the held-out classes.*

The lexical audit found no explicit cheque term on 11 cheque images; one cheque caption mentioned payment. Fourteen of 29 captions contained “dictionary,” and some substituted unrelated document descriptions. These are mention counts, not accuracy estimates. Captions did not vote [P3].

### 6.4 Ablation

| Removal from E | Changed verdicts | Accuracy | Macro F1 | Uncertain |
| --- | ---: | ---: | ---: | ---: |
| BLIP | 0/80 | 80.00% | 0.530 | 40.00% |
| CLIP | 16/80 | 90.00% | 0.863 | 20.00% |
| OCR input (reference transcript) | 37/80 | 33.75% | 0.235 | 86.25% |
| Exact comparisons | 48/80 | 20.00% | 0.111 | 100.00% |

Removing CLIP restored eight correct and eight incorrect acceptances. Removing the transcript left 11 detectable internal submission conflicts; keeping coverage but removing exact checks sent all 80 to review. Removing BLIP did not change results under this caption policy. These changes are conditional on this dataset and policy, not causal estimates for other deployments [P3].

### 6.5 Processing time, memory and QA

The research worker loaded CLIP in 20.10 s and used 1.22 GiB peak RSS. After excluding load, CLIP took a median of 0.572 s per test image group (0.333–3.049 s), with variable numbers of texts per image and cache reuse. BLIP took 22.68 s to load and reached 1.75 GiB peak RSS; median generation and decoding took 4.879 s per test image (4.151–7.425 s). The summary JSON records a 44.55 ms preprocessing median for 29 unique test images and a 0.596 ms median for transcript/rule fusion over 80 pairs. The prose summary gives an approximate preprocessing value of 39 ms; this report uses the explicitly named summary field in the JSON rather than combining the two values. These are separate measurements, not a summed end-to-end time. OCR CER, WER, timing, memory and end-to-end native OCR pipeline results are unavailable [P2, P3].

Stage 15 measured a different workflow: the shipped application with sequential fresh workers, updated dependencies, cached models, and no OCR. Its first Compose start took 5.84 s to HTTP health. Analysis through SQLite save took 55.643, 51.957 and 52.046 s in three synthetic runs (median 52.046 s); CLIP and BLIP stages dominated. The largest reaped child reached 1.52 GiB peak RSS. Browser transport was excluded from the profile. The 116 passing Docker tests and browser/restart checks establish tested behavior, not recognition or classification accuracy; these values must not be used as full native OCR pipeline metrics [P4].

## Chapter 7 — Discussion

The strongest evidence supports separation of tasks. Under transcript injection, exact checks detect known structured contradictions, preserve the field and source, and retain an abstention when a required value cannot be evaluated. This interpretability is useful for review, but depends on faithful field localization and transcription. One misrecognized digit can invalidate a field comparison; the study has not measured how often that happens with Persian print or handwriting. Restricted layout rules also limit generalization to diverse forms, multiline names and ambiguous date or currency conventions.

The test scores fell outside the validation gates’ useful range, so the gates generalized poorly. Near-chance ranking and the same-image comparisons give no positive evidence that CLIP can adjudicate exact amounts or semantic purpose for this corpus. The apparent false-acceptance reduction was achieved by withholding every otherwise acceptable match. BLIP's descriptions add context that can be inspected, but did not change verdicts and impose measurable CPU cost. Neither model should override structured evidence or create an authenticity claim.

The eight independent test families limit statistical inference despite 80 pairs. The imposed categories and class proportions do not estimate operational prevalence; reused images and shared generator assumptions make pairs dependent. The work includes no external corpus, no writer-level handwriting split, no human agreement study and no real-world acceptance calibration. Native OCR was unavailable on the target, and transcript confidence was a fixture value. Stage 15 demonstrates local repeatability under its tested Debian environment; Windows portability and broader deployment security remain unverified. A system that reports uncertainty honestly may still be too slow or create too much manual review for operational use.

## Chapter 8 — Conclusion and future work

ChequeGuard demonstrates a local workflow for comparing typed registration data with available document evidence. On the synthetic benchmark, deterministic checks detected every controlled exact conflict with reference transcript input. CLIP did not separate the held-out classes, and the attempted contextual gate traded away all correct acceptances. BLIP was descriptive and did not improve verdicts under the implemented policy. The shipped CPU application can produce supplementary model evidence, flag an internal submission conflict and record a reviewable result, but cannot independently verify image-side Persian fields on the target hardware.

Future work should first qualify an OCR runtime and checkpoint on the target CPU and measure literal CER/WER, localization, and field accuracy on independently transcribed print and handwriting. It should then use an authorized, de-identified sample with source-family and writer disjoint splits, measure review burden and false acceptance as functions of coverage, and predefine a validation operating point before any held-out evaluation. A task-specific field crop or layout-aware representation can be compared on the same independent data. CPU studies should separate integrity checks, weight load and generation; worker reuse or skipping supplementary models should be tested for measured latency, memory, and safety trade-offs. Validate WSL2 and deployment controls separately before any wider rollout.

## References and supporting artifacts

See the [keyed bibliography](references.md) for all R, M and P citations. The [technical documentation](technical_documentation.md) describes the implementation and reproduction boundaries. The [user manual](user_manual.md) describes what a local operator can and cannot conclude from a result.
