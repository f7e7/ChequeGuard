# References

Keys distinguish published research (**R**), upstream implementation material
(**M**), and ChequeGuard's own evidence (**P**). Upstream benchmarks are not
ChequeGuard results. Model cards establish identity and intended use, not
accuracy on Iranian financial documents.

## Research literature

- **R1.** Radford, Alec, et al. “Learning Transferable Visual Models From Natural Language Supervision.” *ICML*, PMLR 139 (2021): 8748–8763. [Proceedings](https://proceedings.mlr.press/v139/radford21a.html).
- **R2.** Reimers, Nils, and Iryna Gurevych. “Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation.” *EMNLP* (2020): 4512–4525. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.365/). M1 documents the particular CLIP pairing.
- **R3.** Li, Junnan, Dongxu Li, Caiming Xiong, and Steven Hoi. “BLIP: Bootstrapping Language-Image Pre-training for Unified Vision-Language Understanding and Generation.” *ICML*, PMLR 162 (2022): 12888–12900. [Proceedings](https://proceedings.mlr.press/v162/li22n.html).
- **R4.** Xu, Yiheng, et al. “LayoutLM: Pre-training of Text and Layout for Document Image Understanding.” *KDD* (2020): 1192–1200. [DOI](https://doi.org/10.1145/3394486.3403172); [author preprint](https://arxiv.org/abs/1912.13318).
- **R5.** Yuksekgonul, Mert, Federico Bianchi, Pratyusha Kalluri, Dan Jurafsky, and James Zou. “When and Why Vision-Language Models Behave like Bags-of-Words, and What to Do About It?” *ICLR* (2023). [Author preprint](https://arxiv.org/abs/2210.01936).
- **R6.** Geifman, Yonatan, and Ran El-Yaniv. “Selective Classification for Deep Neural Networks.” *NeurIPS* 30 (2017). [Proceedings](https://papers.nips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html).
- **R7.** PaddlePaddle OCR team. “PaddleOCR 3.0 Technical Report.” Technical report (2025), arXiv:2507.05595. [Preprint](https://arxiv.org/abs/2507.05595).

## Model cards and standards

- **M1.** Sentence Transformers. [Multilingual CLIP text model card](https://huggingface.co/sentence-transformers/clip-ViT-B-32-multilingual-v1/tree/58edf8cada9e398793dca955574a48cbb7f18be2) and [paired CLIP image model repository](https://huggingface.co/sentence-transformers/clip-ViT-B-32/tree/327ab6726d33c0e22f920c83f2ff9e4bd38ca37f). Pinned snapshots.
- **M2.** Salesforce. [BLIP Base image-captioning checkpoint](https://huggingface.co/Salesforce/blip-image-captioning-base/tree/82a37760796d32b1411fe092ab5d4e227313294b). Pinned snapshot.
- **M3.** PaddleOCR. [PP-OCRv5 multilingual recognition and language mapping](https://www.paddleocr.ai/main/en/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html). Upstream documentation for the Arabic-script model and Persian.
- **M4.** Unicode Consortium. [Unicode Standard Annex #15: Unicode Normalization Forms](https://www.unicode.org/reports/tr15/) and [Annex #9: Unicode Bidirectional Algorithm](https://www.unicode.org/reports/tr9/). Normalization and display ordering, respectively.
- **M5.** Unicode ICU. [Persian calendar implementation](https://github.com/unicode-org/icu/blob/99c7453f43489c2959f808746655a9b820fbb6ea/icu4c/source/i18n/persncal.cpp#L153-L163). Pinned source for the supported arithmetic date range.

## Project evidence

- **P1.** ChequeGuard, Stage 6. [Synthetic dataset design](dataset_design.md) and [measured dataset statistics](dataset_statistics.md).
- **P2.** ChequeGuard, Stage 8. [Native OCR compatibility probe](../reports/ocr_initial_evaluation.md).
- **P3.** ChequeGuard, Stage 13. [Evaluation protocol](evaluation_methodology.md), [results JSON](../reports/evaluation_results.json), [summary CSV](../reports/comparative_metrics.csv), and [research interpretation](../reports/evaluation_report.md).
- **P4.** ChequeGuard, Stage 15. [Final QA](../reports/final_qa_report.md), [performance measurements](../reports/performance_report.md), and [security review](../reports/security_review.md).
