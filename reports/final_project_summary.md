# ChequeGuard final project summary

ChequeGuard is a Persian RTL, CPU-only academic prototype for comparing a
financial document image with independently registered information. It
provides non-destructive previews, typed parsing and deterministic checks,
optional native CLIP and BLIP evidence, and local SQLite history. It runs in
Docker Compose on the verified Debian host.

## What the evidence supports

- **Synthetic study:** 500 pairs from 50 families; 80 held-out pairs from
  eight families. Only the CLIP-only classification arm was native in the
  scientific comparison. The OCR-dependent arms substituted visible
  reference transcripts after the native Paddle runtime failed.
- **Exact evidence:** rules flagged 48/48 structured conflicts under
  transcript injection, but accepted 8/8 purpose-only contradictions.
  Adding the CLIP gate sent those eight contradictions and all eight genuine
  matches to review. The CLIP-only arm marked all 80 pairs inconsistent,
  matching the majority baseline. BLIP changed 0/80 verdicts under the
  descriptive-only policy.
- **Application QA:** 116/116 tests passed on Debian, and a real-browser
  synthetic upload produced model evidence and persisted an uncertain result.
  Three partial service runs took 51.957–55.643 s, with 1.52 GiB peak RSS in
  the largest child. These runs did not include OCR.

## Boundaries and next step

No native Persian OCR accuracy, real-document performance, operational
acceptance profile, or Windows execution was established. The application
cannot identify forgery or certify authenticity. The next research milestone
is a qualified OCR backend and an independently transcribed and grouped
evaluation corpus. Prospective coverage and error targets should be set before
fitting a new decision policy.

[Academic report](../docs/final_academic_report.md) ·
[Technical documentation](../docs/technical_documentation.md) ·
[Persian user manual](../docs/user_manual.md) ·
[Research results](evaluation_results.json) ·
[Final QA](final_qa_report.md)
