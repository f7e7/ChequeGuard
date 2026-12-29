# Known limitations

- **Persian OCR is unavailable on the target Debian CPU.** The default image
  intentionally omits Paddle. Stage 8 observed illegal-instruction failures
  with candidate wheels. The OCR integration tests substitute detector and
  recognizer outputs; they check geometry and mixed-script handling only.
  No printed accuracy, handwriting support, real OCR latency, CER, or WER
  is established for this deployment. A new OCR backend requires explicit
  selection, native CPU tests, and an independent transcribed benchmark.
- **No acceptance profile is deployed.** A verified contradiction within the
  submitted data can still be `inconsistent`. With missing critical image
  evidence the default app cannot certify a match. `consistent` is exercised
  with controlled evidence and a test calibration only. CLIP cosine is an
  uncalibrated similarity score and BLIP captions can omit or invent details.
- **Synthetic evaluation only.** The held-out images come from a synthetic
  generator, and the OCR-dependent scientific comparison used transcripts
  as a diagnostic. Results are not bank or handwriting accuracy estimates.
  The app does not verify authenticity, detect forgery, or authorize payments.
- **One trusted local operator.** Keep the loopback binding and use fictitious
  data. All sessions share SQLite history, which retains submitted structured
  text and model evidence. The app supplies no authentication, user isolation,
  data encryption, retention policy, or automated history deletion.
- **CPU latency and memory.** Each requested model starts in a fresh worker
  and verifies its cached artifacts again. Concurrent analyses are rejected
  while the slot is busy. Restart preserves finished snapshots; it does not
  resume a job in progress. See [measurements](../reports/performance_report.md).
- **Platform scope.** Tested on Debian amd64 with Docker Engine. Windows
  Docker Desktop/WSL2, native Windows, and Windows ARM emulation were not
  tested. The Linux-container setup is documented in [installation](installation.md).
- **Residual security risk.** The app still handles uploaded images in its
  server process. Use trusted synthetic inputs, keep the host and image
  updated, and never mount a third-party model cache. The
  [security review](../reports/security_review.md) explains pending
  dependency upgrades and limits of this audit.
