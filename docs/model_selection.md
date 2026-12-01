# ChequeGuard — pretrained model selection

Stage 4 runtime follow-up: [Docker validation](docker_setup.md) found import-time
SIGILL with PaddlePaddle 3.3.0 and 3.0.0. OCR is therefore unavailable in the default
image; the scientific selection below remains conditional, not a working OCR claim.

Stage 2 · 2026-12-01 · Asia/Tehran

Academic title: «طراحی و پیاده سازی روشهای تشخیص ناسازگاری معنایی میان متن و تصویر به کمک مدلهای چندوجهی (کاربرد آن در ثبت چک یا اسناد معتبر)(تحلیل و مقایسه)»

Read with [Stage 1 environment](environment_report.md), [dependency audit](dependency_compatibility.md), [scientific background](scientific_background.md), and [comparison/evaluation plan](model_comparison.md).

## Decision and evidence labels

Select **PP-OCRv5 mobile detector + Arabic-script multilingual recognizer supporting Persian**, **original CLIP ViT-B/32 image encoder + sentence-transformers multilingual CLIP text encoder**, **BLIP Base captioning**, and **deterministic extraction, comparison and rule-based evidence fusion**. Keep standard English CLIP as a controlled baseline. OpenCLIP is an optional loader/baseline implementation, not a required extra model. No fine-tuning is required.

This recommendation respects Stage 1: i5-2400S, four cores, ~31.22 GiB RAM (~21 GiB available at inspection), no AVX2/FMA/F16C, no CUDA GPU, ~59.81 GiB disk available. Use CPU FP32, batch one and sequential stages. Prefer the Stage 1 Python 3.11/glibc Linux amd64 Docker candidate; Docker does not repair missing instructions. The dependency pins remain candidates, not an installed or validated environment.

**Verified** below means checked in official cards, configuration files, documentation, repository metadata or papers. **Estimate** means a resource/planning calculation. **Proposal** means a ChequeGuard design or experiment. **Unverified locally** means no package/model execution occurred. No scientific accuracy, latency or RAM measurements on this machine are claimed.

## 1. Persian OCR: selected detector and recognizer

**Names:** `PaddlePaddle/PP-OCRv5_mobile_det` and `PaddlePaddle/arabic_PP-OCRv5_mobile_rec`, through conventional PaddleOCR/PaddlePaddle CPU inference. PaddleOCR is the toolkit; PP-OCRv5 is a model family; detection and recognition are separate checkpoints.

**Official sources:** [detector card](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det), [recognizer card](https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec), [language mapping](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html), [PaddleOCR repository](https://github.com/PaddlePaddle/PaddleOCR).

**Architecture:** detector recipe specifies PPLCNetV3 (scale 0.75), RSEFPN and a DB differentiable-binarization head. Recognition uses a lightweight visual sequence encoder and CTC decoding in the published inference configuration. The general v5 mobile recognition recipe is SVTR_LCNet with PPLCNetV3, an SVTR neck and CTC/NRTR multihead training; do not assume every training branch is retained in the exported Arabic inference graph. Exact variant layer counts/parameter count were not independently inspected from weights. [Detector recipe](https://github.com/PaddlePaddle/PaddleOCR/blob/main/configs/det/PP-OCRv5/PP-OCRv5_mobile_det.yml), [recognition family recipe](https://github.com/PaddlePaddle/PaddleOCR/blob/main/configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec.yml), [export preprocessing/CTC dictionary](https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec/blob/main/inference.yml).

**Size:** official repository tree metadata reports detector `inference.pdiparams` **4,692,937 bytes** and recognizer **7,922,839 bytes** (~4.69 MB and ~7.92 MB, decimal), excluding graphs/configs. This is serialized artifact size, not FP32 parameter count or resident RAM. [Detector metadata](https://huggingface.co/api/models/PaddlePaddle/PP-OCRv5_mobile_det/tree/main), [recognizer metadata](https://huggingface.co/api/models/PaddlePaddle/arabic_PP-OCRv5_mobile_rec/tree/main).

**Correction to Stage 1:** 22.83 in the multilingual accuracy table is the reported improvement over the previous generation, not MB. The environment report has received a narrow size correction. Reserve 0.1–0.3 GiB for these OCR artifacts and supporting files; this deliberately conservative disk allowance is not the measured sum of two weight files.

**Languages:** official mapping explicitly lists Arabic, **Persian**, Uyghur, Urdu, Pashto, Kurdish, Sindhi, Balochi and English for the Arabic-named recognizer. Use `fa` where supported by the selected release and explicitly confirm the resolved detector/recognizer. The reviewed dictionary contains پ، چ، ژ، گ، ک، ی and Persian digits ۰–۹. This is stronger evidence than assuming Arabic and Persian are interchangeable. The detector locates text regions; it does not itself supply Persian character recognition. Right-to-left order, joining forms, mixed numeric runs and cheque handwriting remain empirical questions.

**CPU/runtime:** Paddle's [Linux prerequisites](https://raw.githubusercontent.com/PaddlePaddle/docs/develop/docs/install/pip/linux-pip_en.md) list AVX and Python 3.9–3.13; this host has AVX. That establishes a documented prerequisite match, not successful execution of every wheel/kernel. Stage 1's PaddleOCR 3.3.2/PaddleX 3.3.11/Paddle 3.3.0 combination remains unverified. Retain the single `opencv-contrib-python==4.10.0.84` dependency required by that graph. After installation is separately authorized, validate engine import/self-check and plain FP32 inference before oneDNN acceleration. Disabling oneDNN is a test strategy, not an import-time ISA fix.

**Memory/cost estimates:** allow 0.5–2 GiB process RSS initially; decoded full-resolution scans, crop batches and native libraries can exceed this. Cost grows with detector pixels and the number/width of recognized lines. Use bounded scans, batch one and native-detail field crops. Disable extra document orientation/unwarping models for aligned inputs. Do not copy upstream Xeon/T4 latency figures onto this CPU.

**Advantages:** localized text boxes and line confidence support inspectable field evidence; mobile weights are small; Persian-specific vocabulary is present. **Limitations:** no turnkey amount/date/recipient schema; OCR confidence is not calibrated field correctness; handwriting, stamps, bank backgrounds and small digits can fail. The upstream 81.27% corresponding-dataset accuracy is not a Persian-cheque accuracy estimate, and no new cheque results are claimed.

**License:** Apache-2.0 is declared on both official checkpoint cards and the PaddleOCR repository. Preserve model/version and accompanying notices when later acquiring artifacts.

**Suitability:** selected, conditional on CPU runtime verification and representative Persian OCR evaluation. PP-OCRv3 Arabic models are a possible fallback experiment only after verifying their own dictionary, preprocessing and accuracy; Arabic naming alone is insufficient. Neither generic Chinese/English PP-OCRv5 recognition nor PaddleOCR-VL is substituted for the selected Persian-capable recognizer.

## 2. Standard CLIP: baseline and shared image encoder

**Name/source:** `openai/clip-vit-base-patch32`; [official checkpoint card](https://huggingface.co/openai/clip-vit-base-patch32), [configuration](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/config.json), [CLIP paper](https://arxiv.org/abs/2103.00020).

**Architecture:** contrastively pretrained dual encoder. Vision: 12-layer ViT, hidden size 768, 32-pixel patches, 224-pixel input. Text: 12-layer masked self-attention Transformer, hidden size 512, context 77 tokens. Both project to 512 dimensions. A 224×224 input has only 7×7 spatial patches before the class token; preserving a cheque's exact small characters is not its objective.

**Size:** approximately 151M total parameters and 0.60 GB FP32 parameter storage (estimate from architecture/known model scale); 1–3 GiB process RAM allowance. Do not equate parameter bytes with peak RSS or download size.

**Languages:** English-oriented; byte-level tokenization accepting a Persian string does not establish Persian semantic alignment. Use the original text encoder for English controls and captions, not the primary Persian comparison.

**CPU/cost:** eager PyTorch FP32 is a plausible CPU path, conditional on Stage 1 wheel/native-kernel checks. One image encoding plus a small cached set of text embeddings is a fixed forward-pass workload, cheaper in structure than autoregressive caption generation. No seconds-per-image estimate is verified. Crop experiments add image forward passes.

**Advantages:** modest size, well-defined baseline, reusable image embeddings. **Limitations:** global retrieval score, short text context, domain shift, coarse text detail and no exact field guarantees. Similarity is not probability of consistency.

**License:** upstream OpenAI CLIP [repository license](https://github.com/openai/CLIP/blob/main/LICENSE) is MIT; do not invent a license tag when the mirrored card omits one. Record original provenance and actual artifact notices.

**Suitability:** selected image tower and English baseline; insufficient alone for Persian exact inconsistencies.

## 3. Persian semantic alignment: selected multilingual text encoder

**Name/source:** `sentence-transformers/clip-ViT-B-32-multilingual-v1`; [official card](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1), [config](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/blob/main/config.json), [module layout](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/blob/main/modules.json).

**Architecture:** six-layer multilingual DistilBERT, hidden size 768, 119,547-token vocabulary; mean pooling followed by a bias-free 768→512 projection. The sentence wrapper limits sequences to **128 tokens**, despite the backbone's 512 positions. Approximately 135M parameters including projection (architecture estimate), ~0.54 GB FP32. Repository metadata lists the main safetensors file at 538,947,416 bytes; projection is in its separate Dense module. [Pooling](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/blob/main/1_Pooling/config.json), [projection](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/blob/main/2_Dense/config.json), [length limit](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/blob/main/sentence_bert_config.json).

**Critical distinction:** this checkpoint contains the multilingual **text** path, not an image tower. Its card pairs it with `sentence-transformers/clip-ViT-B-32` for images, aligned with original CLIP ViT-B/32 space. Reuse the same underlying original image tower after equivalence checks for preprocessing, normalization, activation and weights. Loading two towers is unnecessary. A different OpenCLIP/LAION image tower is not interchangeable merely because it also outputs 512 dimensions.

**Languages:** 50+ languages with `fa` explicitly listed. This is documented language coverage, not Persian financial-domain validation. No translation model/service is needed for Persian user text.

**CPU/memory/cost:** plausible eager PyTorch CPU execution, unverified locally. Allow 2–4 GiB RSS for image tower plus multilingual text path, and more if retaining the English text tower too. Short field/context prompts and cached candidates reduce repeated cost. Long OCR transcripts should not be silently truncated into a single score.

**Advantages:** explicit Persian support, relatively small text model, alignment to a reusable image encoder. **Limitations:** distilled generic semantics; weak assurance of digits, named entities and relationships; field-level correctness still needs OCR. **License:** Apache-2.0 for the multilingual checkpoint; original CLIP image tower retains its own provenance/license. **Suitability:** primary Persian semantic scorer, supplementary to field rules.

“Multilingual CLIP” can also refer to the distinct [M-CLIP project](https://github.com/FreddeFrallan/Multilingual-CLIP). Its [XLM-Roberta-Large-Vit-B-32 card](https://huggingface.co/M-CLIP/XLM-Roberta-Large-Vit-B-32) likewise provides a text encoder, paired with a specific image encoder. The XLM-R Large backbone is much heavier (~560M parameters, ~2.2 GB FP32 text weights, architecture estimate); its card does not provide Persian cheque evidence. It is not selected when the smaller explicitly Persian-listed encoder meets the requirement. Do not merge the two projects' checkpoints, language lists or evaluation claims.

## 4. OpenCLIP: investigated implementation and optional alternative

[OpenCLIP](https://github.com/mlfoundations/open_clip) is an implementation/model collection, not one architecture or one multilingual checkpoint. The code is [MIT licensed](https://github.com/mlfoundations/open_clip/blob/main/LICENSE); each checkpoint requires its own license and training-data/language review.

For an optional reproducibility control, load **original OpenAI ViT-B/32 weights**, keeping the original QuickGELU activation and matching preprocessing/tokenizer. Verify APIs against the pinned OpenCLIP version; current README behavior need not match Stage 1's candidate release. This has the same ~151M scale, English language limitation and estimated 1–3 GiB CPU RAM as the original model, not an independent extra source of evidence.

A genuine alternative is [LAION ViT-B/32, laion2B_s34b_b79k](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K): similar dual-encoder architecture/size, English training subset and MIT card declaration. CPU feasibility is conditional, with comparable expected cost. Advantage: a controlled alternative pretrained source; disadvantages: extra acquisition/storage and no documented Persian-specific benefit. It must not be paired with the selected distilled text encoder without proving alignment. Do not include it in the default deployment or treat OpenCLIP as automatically multilingual.

## 5. Captioning: selected BLIP Base

**Name/source:** `Salesforce/blip-image-captioning-base`; [official card](https://huggingface.co/Salesforce/blip-image-captioning-base), [configuration](https://huggingface.co/Salesforce/blip-image-captioning-base/blob/main/config.json), [paper](https://arxiv.org/abs/2201.12086).

**Architecture/task:** ViT-Base image encoder plus image-conditioned autoregressive text decoder; `BlipForConditionalGeneration`. Config has 12-layer, width-768 vision/text stacks, vision patch size 16 and 384-pixel image input. Approximately 247M parameters; ~990 MB published PyTorch weights. This is an **image-captioning checkpoint**, not an Image-Text Matching model or a binary inconsistency classifier. The BLIP research framework also studies other objectives, which does not confer their task heads on this checkpoint.

**Language:** card declares English. Do not claim Persian OCR, Persian captions, or reliable multilingual field extraction. **License:** BSD-3-Clause declared on the checkpoint card.

**CPU/memory/cost:** the official card includes CPU usage. Exact execution on this AVX-only host remains unverified. Allow 2–5 GiB RSS with batch one/FP32 and short greedy decoding. Each generated token adds decoder work; cost depends on output length and beams. Use no sampling, one beam and a proposed maximum of 32 new tokens; measure later. CPU model fit does not establish interactive latency.

**Advantages:** a human-readable coarse description can reveal an unrelated photograph/document category and document model failure. **Limitations:** natural-image/COCO domain differs from Iranian cheques; may omit all fields, misclassify a cheque or hallucinate names/numbers. Conditional prompts can bias outputs. Caption likelihood is not probability that external text agrees with the image.

**Suitability:** include as a bounded supporting-evidence stage, with a cached caption and explicit failure/uncertainty state. Never use a caption to fill an OCR amount/date/recipient or override an exact mismatch. An English caption may be compared with original English CLIP text embeddings or the aligned multilingual space in a separate exploratory channel; that is derived correlated evidence, not an independent vote.

## 6. Final combination and acceptance gates

Recommended combination: **mobile Persian-capable PP-OCRv5 → deterministic field extraction/comparison → shared original ViT-B/32 image tower with multilingual Persian text alignment → BLIP Base supporting caption → explicit rule-based fusion**. Standard English CLIP is retained for comparison, not relied on for Persian conclusions.

Keep one worker, CPU FP32, small bounded inputs and sequential stages. Reserve 3–4 GiB model-cache space, an 8–12 GiB initial aggregate process target, and Stage 1's 20–30 GiB total working budget. These are allowances, not measurements; cumulative process retention can exceed individual-stage estimates. Cache once by pinned revision and use local/offline paths afterward. No new quantization, compiler backend, OCR-VL, cloud API or generative reasoning engine is introduced.

Acceptance gates after this review: resolve dependencies; import/primitive CPU checks; tiny representative local OCR/CLIP/BLIP smoke tests using deliberately acquired artifacts; measure latency/RSS; then evaluate the predeclared comparison protocol. If Paddle fails or handwritten OCR is inadequate, report the unmet requirement rather than quietly replacing the method. No runtime guarantee is possible under the present no-install/no-model-download constraint.

### Research snapshot revisions

Observed Hugging Face repository revisions from metadata only; no weights were downloaded. Future acquisition should pin an audited revision and file hashes, not float on `main`.

- Mobile detector: `0d63e78e2b680928f6b1747d76a08db6e645efb7`.
- Arabic/Persian recognizer: `33d91636a65dca87f5562cc48860332ae367ee1b`.
- Original CLIP: `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`.
- Sentence-Transformers original CLIP wrapper: `327ab6726d33c0e22f920c83f2ff9e4bd38ca37f`.
- Multilingual text encoder: `58edf8cada9e398793dca955574a48cbb7f18be2`.
- BLIP Base: `82a37760796d32b1411fe092ab5d4e227313294b`.

Stage 2 produced documentation only; model selection is conditional on the explicit gates above.
