# Stage 6 synthetic dataset design

ChequeGuard pairs fictional Iranian financial document images with separate Persian registration text and structured fields. The corpus supports development and controlled evaluation of normalization, extraction, exact comparisons, contextual disagreement, and abstention. It contains cheque-like documents, receipts, and vouchers. Every image displays a Persian synthetic notice and an English “NO FINANCIAL VALUE” footer. The generator creates no signatures, account numbers, routing codes, bank logos, or source scans. Its names are invented labels such as the fictional bank «بانک خیالی ابرکاغذ» and its identifiers begin with `CG-SYN-`.

The unit of evaluation is an **image–registration pair**. Each of 50 fictional source families has one pair per category. External mismatches reuse the control image and change one submitted field after canonical normalization. The written amount also has an internal subset with a newly rendered contradictory amount. Missing and unreadable variants each have their own image. This design holds pixels fixed where the scientific question is about the registration rather than an image edit. See [evaluation protocol](model_comparison.md) and [scientific background](scientific_background.md).

- **Consistent** covers agreement after numeral and kaf/yeh normalization, including explicit rial/toman equivalents in some pairs.
- **Field disagreements** cover numeric amount, written amount, Solar Hijri date, recipient, bank or issuer, and document type. An internal written-amount case also disagrees with the separate registration.
- **Semantic inconsistency** changes the stated transaction purpose while the exact financial and identity fields still agree. The reference label is based on the known contradictory text pair. A model's low similarity would still be contextual evidence under the [decision architecture](architecture.md).
- **Missing information** leaves a required image field blank. **Unreadable or ambiguous text** uses an opaque obstruction over a required value. Both expect `uncertain`. Mild global degradation alone does not change the expected classification.

Three layouts relocate the date, identity, and bank fields. The rendering uses Persian, Arabic-Indic, and Western digits and Persian and Arabic forms of kaf/yeh. Image and registration renderings use different numeral scripts and letter styles. Dates explicitly use Solar Hijri and stay within days 1–28, keeping all generated month/day combinations valid without a leap-year assumption. Amounts are positive integers with an explicit rial or toman unit. The reference amount in rials is stored as an integer using the 10-to-1 conversion. A dedicated Persian number-word formatter writes amount words.

## Manifest contract

`data/generated/manifest.json` is UTF-8 JSON with schema version 1. The top-level object contains the seed, a synthetic flag, a summary, the generator hash and rendering provenance. Every entry in `samples` contains:

- `id`, `group_id`, `split`, relative `image_path`, and the image SHA-256.
- `document_fields`, `image_transcription`, and `field_visibility`. Canonical fields retain typed values, while transcription retains the logical Unicode text used in the relevant image fields. The numeric and written amount fields each carry their own value, unit, and normalized integer rials.
- `submitted_fields` and `submitted_text` for the separate registration evidence.
- `category`, `expected_classification`, `conflict_categories`, `conflict_scope`, `affected_field`, `explanation`, and `difficulty`. Control pairs have an empty conflicts array.
- Template, quality, rotation, blur, numeral-script and letter-style metadata.

A missing or occluded image value is null in the image fields and transcription. `latent_fields` records only the known pre-occlusion value for an unreadable variant for generator audit. Exclude that value from OCR and decision inputs. Use only `image_path` and the submitted fields or text as model inputs. Reference labels, paths that encode variants, and generator metadata must stay out of any scoring or feature extraction logic.

## Split and reproducibility

The seed is **20261202**. It shuffles source-family indices before assigning 35 to train/development, 7 to validation, and 8 to test. Templates, document types, and digit styles repeat across splits by design. The split holds out fictional recipients, issuers, and source documents, so it measures generalization to new records under familiar layouts. A template-held-out study needs a separately designed split. Each family shares a known layout and mild degradation parameters across variants. Clean images use higher JPEG quality, while degraded images combine small rotation, Gaussian blur, and lower JPEG quality. Difficulty denotes the generation condition, independently of any OCR benchmark.

Images are 1120 × 480 RGB JPEGs. A dedicated Docker target supplies DejaVu Sans and FriBidi for Pillow's RAQM shaping, including contextual ligatures and bidirectional layout. The container retains the font notice at `/usr/share/doc/fonts-dejavu-core/copyright`. The app runtime target stays separate from these tooling packages. [Pillow text layout documentation](https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html)

## Generate and validate in Docker

From the repository root in Debian or WSL2 Bash:

```bash
mkdir -p data
docker build --target dataset-tools -t chequeguard:dataset-tools .
docker run --rm --network none --cpus 2 --memory 1g \
  --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$PWD/data,target=/dataset" \
  chequeguard:dataset-tools python scripts/generate_dataset.py \
  --output /dataset/generated --seed 20261202

docker run --rm --network none \
  --mount "type=bind,source=$PWD/data/generated,target=/fixture,readonly" \
  -e CHEQUEGUARD_TEST_DATASET=/fixture \
  chequeguard:dataset-tools python -m unittest discover -s tests -v
```

The generator requires a new output directory and publishes the manifest and images together after rendering. For a second run use `--output /dataset/generated-repeat`. The same image build and seed should reproduce the manifest and every image digest. Font and renderer versions can change the pixels across builds. Both Git and the Docker build context exclude generated artifacts. A future Compose reader can set `DATASET_DIR=./data/generated` to mount the corpus read-only.

The generator covers a small set of printed fonts, layouts, language patterns, and simulated degradation. It cannot establish performance on authentic Iranian documents, handwriting, real bank layouts, or real capture conditions. Report evaluation by family and by case type. The label counts reflect the deliberate benchmark construction and convey no real-world prevalence.
