# Stage 15 final QA — 2026-12-02

**Release scope: local academic prototype.** Real Persian OCR, a calibrated
acceptance profile, and Windows execution remain release gaps. Only synthetic
documents were used. The tests do not establish production readiness.

## Final run

- Docker with networking disabled, fixture dataset, and both cached models:
  **116 total, 116 passed, 0 failed, 0 skipped** in 63.381 seconds. The
  separate OCR capability probe exits 1 because the selected runtime is
  absent; it is not counted as a passing OCR inference or a unit-test failure.
- Debian 13.7 amd64 with Docker Engine 26.1.5 and Compose 2.26.1: complete
  no-cache build through the dataset-tools target, Compose validation and
  liveness, manual restart, and container recreation passed. Verified CPU-only
  PyTorch and configured 1- and 2-thread execution; OpenCV's smoke test
  intentionally uses one thread. The existing model cache was reused.
- In an isolated Compose project, a Chromium browser loaded the RTL UI, saw
  empty history, rejected an 11 MiB upload and a non-image PNG, displayed both
  previews and progress for a synthetic JPEG, and displayed an uncertain
  result with real CLIP and BLIP output. The result reopened after a full
  browser reload, and the 390 px viewport fit the page without overflow.
- The same SQLite evidence ID, readable cached model and synthetic output
  sentinel survived both restart and recreation. The restart policy is set
  to three retries on failure; repeated failure and daemon restart behavior
  were not exercised. No Windows host was available for startup, inference,
  or persistence tests.

## Functional and classification coverage

- Browser checks exercise Persian RTL navigation, empty and populated history,
  file upload, invalid input, original/processed previews, progress, and
  results. Image tests additionally exercise formats, EXIF orientation, cleanup,
  resizing, contrast, noise, skew, geometry, byte/dimension caps, and corrupt
  or multipage inputs.
- Normalization and extraction cover Persian/Arabic character and digit
  handling, numeric and written amounts, explicit Rial/Toman conversion,
  Solar Hijri dates, field provenance, ambiguous values, and missing evidence.
  OCR tests exercise the adapter contract with simulated detections and mixed
  text on synthetic images. The default image's real runtime probe reports
  `missing`; the previous wheel qualification on this host returned SIGILL.
- Both cached pretrained models are exercised in the opt-in CPU suite. The
  service returns raw CLIP context and a BLIP caption without treating either
  as OCR or allowing them to override an exact conflict.
- The decision suite exercises `consistent`, `inconsistent`, and `uncertain`
  with controlled evidence. It verifies all eight categories:
  `document_type_mismatch`, `amount_mismatch`,
  `amount_in_words_mismatch`, `date_mismatch`, `recipient_mismatch`,
  `issuer_or_bank_mismatch`, `semantic_mismatch`, and
  `missing_or_unreadable_evidence`. The semantic conflict case uses an
  explicit reviewed observation. Tests check that unreadable, missing, weak,
  or contradictory observations cannot be used to approve a document.
  Default browser analysis can return `uncertain` or `inconsistent`
  (e.g. contradictory submitted amounts); it has no path to a verified
  `consistent` result without real OCR and calibration.
- SQLite tests cover migration, atomic saves, lookup and empty history. The
  local output volume and read-only model cache are separate from SQLite.
  Privacy safeguards and residual findings are in the [security review](security_review.md).

## Repeat the automated test and OCR check

From the repository root in Debian or WSL2 Bash, with the synthetic dataset
and cached weights prepared using the [user guide](../docs/user_guide.md):

```bash
docker build --target dataset-tools -t chequeguard:qa .
docker run --rm --cpus=2 --memory=4g --network none \
  -e CHEQUEGUARD_TEST_BLIP=1 -e CHEQUEGUARD_TEST_CLIP=1 \
  -e CHEQUEGUARD_TEST_DATASET=/data/datasets/generated \
  -v "$PWD/data/generated:/data/datasets/generated:ro" \
  -v chequeguard_model-cache:/var/lib/chequeguard/models:ro \
  --entrypoint python chequeguard:qa -m unittest discover -s tests -v
docker run --rm --network none --entrypoint python chequeguard:qa -m chequeguard.ocr
```

On this machine the last command intentionally exits 1 with `status: missing`;
it is a separate capability probe. See the [original OCR report](ocr_initial_evaluation.md)
for the previous runtime failure and how it was observed. To verify the
uncalibrated UI behavior, use the Analysis page with a synthetic image and
an independent short description, leave the structured fields blank, and
check that the result requests review even when model evidence is present.

For the Compose check, follow the [installation commands](../docs/installation.md)
and use `docker compose build --no-cache app` for a cold rebuild. Verify the
HTTP health endpoint and run `docker compose exec app python -m chequeguard status`.
Save a synthetic result, run `docker compose restart app`, wait for health,
and reopen the same history entry. Repeat with
`docker compose up -d --force-recreate app` without deleting volumes.

## Remaining work by severity

- **High for full functionality:** replace or rebuild OCR only after choosing
  a compatibility candidate and designing a held-out handwritten/printed
  evaluation. Then qualify an acceptance profile independently; do not lower
  thresholds to produce more `consistent` results.
- **High for deployment:** resolve the host networking
  finding in the [security review](security_review.md) before wider access.
- **Medium:** qualify Windows separately with build, UI upload, cache, database,
  restart, and resource-limit tests. No Windows host was available here.
- **Medium:** CPU latency is noticeable; see the [performance report](performance_report.md).
  Evaluate model reuse or an option to skip supplementary work before
  changing deployment defaults.
