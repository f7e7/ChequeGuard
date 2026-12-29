# Stage 13: Evaluation protocol

This experiment measures behavior on a **synthetic** corpus. The corpus is not a representative real-world banking dataset. It uses fictional identities, a small set of layouts, controlled contradictions, and rendered print. No result validates handwritten recognition, operational error rates, authenticity, or forgery detection.

## Data, split, and leakage controls

Use the existing Stage 6 manifest (schema v1, seed `20261202`). No files or labels are changed. Keep the 350 train/development pairs unused; fit the CLIP decision boundaries using the 70 validation pairs and report final outcomes on the 80 test pairs. The 35/7/8 source families are disjoint across the three splits. The runner checks unique pair IDs, family and image ownership, and encoded image hashes. Score all validation and test registrations with CLIP, reusing image embeddings and exact-text embeddings where possible. Caption each of the 29 unique test images once, with only the image as input.

The CLIP text concatenates the submitted values, including the transaction purpose, in a fixed order, omitting labels to keep the input short. Candidate text comes from the submission only. Image-side transcription, labels, and filenames never enter model inputs. The transcript diagnostic uses only visible image-side reference strings; unavailable strings become missing OCR regions. Inline labels and simple bounding boxes simulate perfect segmentation for readable fields. The proxy uses `1.0` as a fixture value for those regions. It does not retrieve the pre-occlusion text, reference classification, or ground-truth canonical field values. This isolates parser and decision behavior and does not estimate full OCR performance.

## Approaches and ablations

- **A — OCR and deterministic rules.** Check seven image/submission fields and both internal amount agreements. Report a supported conflict, else abstain on unresolved evidence, else return consistent within the exact scope. Native A requires OCR. The diagnostic uses reference transcripts.
- **B — CLIP only.** Use real multilingual CLIP cosine and the frozen validation boundaries below. This is the only complete native classification arm on this host. It cannot provide exact conflict categories. A low score mapped to `inconsistent` here is an experimental baseline, not a production policy.
- **C — OCR + CLIP.** Apply exact checks as in A; a low or indecisive CLIP score can turn an otherwise consistent result into uncertain. The diagnostic uses real CLIP and reference transcripts.
- **D — OCR + BLIP.** Apply A with real captions available as supplementary qualitative evidence. Caption language does not alter a verdict. The lexical audit is separate and does not vote. The diagnostic uses real BLIP and reference transcripts.
- **E — Full ChequeGuard.** Run the Stage 12 engine on the transcripts and both real model outputs, with a named diagnostic profile tied to those sources. No independent review is supplied; neither the semantic reference label nor a generator-provided explanation becomes input evidence. Native E remains blocked. Never deploy this transcript profile for acceptance.

For matched ablations of E, remove BLIP or CLIP and relax only the corresponding stage requirement (C and D). Without OCR, keep the full coverage requirements and run the real decision engine with no OCR artifact; it may still flag an internal contradiction in independently supplied registration values. Without exact comparisons, keep parse coverage and the CLIP contextual support gate, but discard all exact comparisons. A is the two-model removal. Compare on the same pairs and report the number of verdicts changed. Do not interpret equal results for D and A as a test of every possible caption-based feature: this version treats captions as descriptive only.

## Thresholds and metrics

CLIP thresholds are **experimental, not probabilities**. Candidate boundaries are the midpoints of adjacent unique validation cosine scores plus −1 and 1. Sweep ordered boundary pairs on validation only. Choose the highest three-class macro F1; break ties by fewer inconsistent pairs accepted as consistent, fewer consistent pairs flagged as inconsistent, fewer uncertain outputs, and then ascending numerical boundaries. Freeze the pair before examining test labels. Low means score strictly below the lower boundary; high means score at or above the upper boundary; otherwise abstain. A missing score abstains. In C and E low scores never create a confirmed conflict. This threshold sweep is a benchmark convention without a population guarantee or a qualified production profile.

All metrics use the same test pairs and class order `consistent`, `inconsistent`, `uncertain`. Confusion rows are expected labels, columns are predictions. Accuracy and macro F1 include all three classes. Precision, recall, and F1 use one-versus-rest counts; report null for undefined ratios. Macro F1 averages the three class F1 scores (an undefined class F1 contributes zero to the sum and the denominator remains three). An uncertain prediction on an inconsistent case is a false negative for the inconsistent class, and is also distinguished from a false acceptance (a prediction of consistent). False-positive rate is FP/(FP+TN) and false-negative rate is FN/(FN+TP), for each class. Report per-category correct counts, predicted labels and expected structured-flag hits where the method emits flags. Categories and class labels are used only for evaluation and validation threshold selection. No p-values are reported: several registrations share images, and only eight independent test families are available.

For CLIP, report cosine min/median/max by expected class and category, plus rank AUC for consistent versus inconsistent cases (half credit for ties; excludes expected uncertain). Compare each matched pair with edited registrations sharing the exact same source image. For BLIP, report a fixed lexical audit of cheque, generic financial, ambiguous `check card`, dictionary, and token-limit counts by reference type. It measures word mentions, not financial-document recognition. Review generated captions separately for wrong or incomplete descriptions.

## Reproduction on CPU Docker

Use fresh intermediate files for each run. Current CLIP results include the image
hash on each score. The evaluator checks the image and normalized submission
digests, cosine bounds, pinned model identities, caption coverage and token
counts, and agreement between worker library versions. Older CLIP intermediate
files must be regenerated. These checks detect accidental mix-ups. Evidence of
inference still requires running trusted workers with the actual checkpoints.
The [defense audit](../reports/defense_audit.md) compares a current-lock run
with the archived Stage 13 experiment.

Set `BENCH` to an output directory outside the image. Use the existing [CLIP](clip_integration.md) and [BLIP](blip_integration.md) model cache. Mount it read-only and preserve the original [synthetic data](dataset_design.md). Run each model in a separate container to measure process high-water RSS without keeping both models in memory. This uses no network, remote inference, or GPU. Keep CPUs and other machine load comparable for timing comparisons.

```bash
docker build --target dataset-tools -t chequeguard:stage13-validation .
BENCH=$(mktemp -d)
for stage in clip blip; do
  docker run --rm --cpus=2 --memory=4g --network none \
    -v "$PWD/data/generated:/data/datasets/generated:ro" \
    -v chequeguard_model-cache:/var/lib/chequeguard/models:ro \
    --entrypoint python chequeguard:stage13-validation \
    -m scripts.evaluation_inference "$stage" /data/datasets/generated > "$BENCH/$stage.json"
done
HOST_OS=$(sed -n 's/^PRETTY_NAME="\(.*\)"$/\1/p' /etc/os-release)
DOCKER_SERVER=$(docker version --format '{{.Server.Version}}')
docker run --rm --cpus=2 --memory=4g --network none \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/data/generated:/data/datasets/generated:ro" -v "$BENCH:/bench" \
  --entrypoint python chequeguard:stage13-validation \
  -m scripts.evaluate /data/datasets/generated /bench/clip.json /bench/blip.json /bench/results \
  --host-os "$HOST_OS" --docker-server "$DOCKER_SERVER"
```

`clip.json` and `blip.json` are intermediate artifacts, not comparison results or repository inputs. The results directory contains machine-readable metrics, a count heatmap and a held-out cosine plot. CLIP image-group latency excludes model load but includes scoring all distinct registration texts attached to that test image, including cache effects. BLIP warm latency covers generation and decoding for one image. Measure [Stage 7 preprocessing](image_preprocessing.md) separately, and time the diagnostic transcript assembly and rules. Peak RSS is measured per worker with Linux `getrusage`; it is not a container-wide or combined memory measurement. Do not sum separate timings to fabricate an end-to-end measurement. Native OCR CER, WER, timing and full-pipeline resource results remain unavailable until the selected OCR runtime is operational. A future native evaluation should score aligned ground truth as specified in the [OCR evaluation plan](../reports/ocr_initial_evaluation.md#evaluation-when-a-backend-qualifies).
