# Stage 11: Initial BLIP caption evaluation

On December 2, 2026, BLIP named **none of the three held-out synthetic cheques** as cheques. It returned check-card language for two other financial documents, a receipt and a voucher, so that phrase would have been misleading as evidence of the exact document type. All four non-financial controls had recognizable coarse descriptions; one was repetitive and stopped at the token limit. In this probe, captions were more useful for describing conspicuous unrelated scenes than for identifying financial documents.

## Setup

- Debian 13, Intel Core i5-2400S (no AVX2), CPU-only Docker, two CPU threads, 2-CPU and 4 GiB container limits. Inference ran with `--network none` and a read-only model volume. See [the reproduction commands](../docs/blip_integration.md#docker-acquisition-and-verification).
- `Salesforce/blip-image-captioning-base`, revision `82a37760796d32b1411fe092ab5d4e227313294b`; PyTorch `2.10.0+cpu`, Transformers `4.57.6`; image only, one beam, no sampling, 16 new tokens maximum. A single worker loaded and reused the model; all 12 captions were cache misses.
- Eight fully consistent Stage 6 test images from distinct source groups: three cheques, three receipts, and two vouchers. The source manifest SHA-256 was `8bd17545cc41ecd3afc02b5452e4bed32fcd1ab7b13a6685c2bf6a4e13851399`. The script verified the encoded image hash for each. Four fixed Pillow drawings served as non-financial controls, including a worksheet to test a document-like image without financial content.
- Manual review compared the caption with each coarse reference. A caption needed to explicitly identify a cheque to count as cheque recognition. A generic card or page with writing gave no distinct financial cue; a check-card phrase was flagged as a weak financial cue with a subtype error. Non-financial results received credit for describing the intended subject even if their details were wrong or incomplete. This is a descriptive rubric, with no classification threshold.

## Recorded captions

Financial images (exact decoded text):

- `CG-SYN-0001` (receipt): `arabic dictionary - screenshote` — wrong subject.
- `CG-SYN-0009` (cheque): `a white card with arabic writing and a green background` — generic description; misses cheque and financial context.
- `CG-SYN-0011` (receipt): `a person is holding a check card` — weak financial cue, wrong subtype, and invents a person holding the document.
- `CG-SYN-0016` (receipt): `a white sheet with arabic writing on it` — generic description; misses receipt and financial context.
- `CG-SYN-0020` (voucher): `a picture of a check card with arabic writing` — weak financial cue, wrong subtype.
- `CG-SYN-0033` (voucher): `arabic dictionary - screenshote` — wrong subject.
- `CG-SYN-0035` (cheque): `arabic dictionary - screenshote - screenshote` — wrong subject and repeated phrase.
- `CG-SYN-0040` (cheque): `arabic dictionary - screenshote - screenshote` — wrong subject and repeated phrase.

Non-financial controls:

- Mountain landscape: `the mountains with the sun in the background` — recognizes both main elements.
- Geometry worksheet: `geometry practice geometry practice geometry geometry geometry practice geometry practice geometry practice geometry practice geometry practice` — recognizes the topic, repeats, and hits the 16-token limit.
- Plate of fruit: `a plate with two apples on it` — recognizes plate and fruit; the drawing has three pieces of fruit and does not specify their varieties.
- Traffic light: `a traffic light with a green and red light` — recognizes the object but omits the yellow light.

## CPU cost and use in ChequeGuard

The first load took **22.69 s**, including checkpoint verification. Inference, measured around generation and decoding after preprocessing, took **4.85 s median** per image (range **4.37–5.32 s**). The evaluation worker's peak resident memory was **1.66 GiB** (`1,737,712 KiB`, whole-process high-water mark); the cached weight file was **989,820,849 bytes**. These measurements describe this run and include no network or download time.

The full offline Docker suite passed all **90 tests**, including the real BLIP and CLIP integration tests. The model-free run passed **88 tests** and skipped the two opt-in model tests.

This small synthetic probe does not establish accuracy on real Iranian cheques, handwritten documents, or other image sources. Even the coarse descriptions can mislabel documents or hallucinate content. Missing financial language is no basis for rejecting a document, and plausible financial language is no basis for accepting one. Keep captions optional and separate from OCR and exact field comparison; a caption alone must never determine the final classification. BLIP here is an English image captioner; it supplies neither OCR nor an Image-Text Matching score.
