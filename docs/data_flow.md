# ChequeGuard — data flow and decision lifecycle

Stage 3 · Design only. This filename is `data_flow.md`; the backslash in the request is treated as an escaped period, not a literal filename character. See [architecture](architecture.md), [project structure](project_structure.md) and [Docker lifecycle](docker_design.md).

## 1. End-to-end flow

```mermaid
flowchart TD
  U[Persian RTL UI or local CLI] --> V[Validate image and independent supplied fields]
  V --> J[Create document and pending analysis record]
  J --> G[Acquire global single-job lock and readiness checks]
  G --> P[Preprocess image and retain coordinate mapping]
  P --> O[Verified local Persian OCR stage process]
  O --> X[Normalize and extract structured fields]
  X --> C[Deterministic external and internal comparisons]
  C --> E[Original CLIP image tower and multilingual text stage]
  E --> B[BLIP Base caption stage]
  B --> F[Versioned rule-based evidence fusion]
  F --> R[consistent / inconsistent / uncertain]
  R --> S[Atomic final SQLite metadata and artifact references]
  S --> U
  G -->|blocked or stage failure| Q[Persist unavailable evidence and partial findings]
  O -->|failure| Q
  E -->|failure| Q
  B -->|failure| Q
  Q --> F
```

This is control flow, not a requirement to recalculate cached stages. Readiness failures block required model execution; fields already supported by completed stages can still show contradictions. A failure during a job marks downstream-dependent stages blocked. Independent diagnostic stages may continue only if resources and the explicit profile permit. No status is fabricated to make a run appear complete.

## 2. Intake and validation

Accept one JPEG/PNG upload or a selection from the mounted dataset plus independent Persian registration text/fields. Dataset selections resolve under `/data/datasets`; enforce containment after symlink resolution. Never accept a browser-supplied host path, arbitrary URL or pickle/model upload. File extension and MIME alone are insufficient: verify image headers and actual decode.

Proposed initial limits: 10 MiB encoded bytes, 20 megapixels decoded, one frame and 32 MiB/other explicit bounds for intermediate IPC payloads. Validate dimensions before full conversion where possible and enforce decoder decompression-bomb handling. These are adjustable application limits, not performance measurements. Streamlit upload limit must agree with intake's encoded limit. Reject oversize/unsupported inputs with a validation message, no final scientific label.

Hash immutable original bytes; store a sanitized display filename separately from a generated artifact ID. Persist uploads under outputs so browser-session loss does not destroy evidence. Dataset originals remain read-only; record content hash and logical relative reference, optionally snapshot only if the retention profile requires reproducibility against later host edits. Recheck hash at analysis start to detect changed source files.

Submitted structured values are authoritative comparison inputs, not assumed truth. Preserve free text and parser status; unsupported free-text constructs remain ambiguous. Do not have a caption or OCR transcript rewrite the independent submission.

## 3. Preprocessing and spatial evidence

Apply EXIF orientation once, convert to canonical RGB, and record an affine/homography mapping to original coordinates. Assess blur/clipping/rotation; do not silently enhance a character into a different one. Keep original plus bounded deterministic OCR input. Use a proposed maximum OCR long side of 1600 pixels initially, retaining native-resolution bounded crops for fields when necessary; measure recognition/cost tradeoffs before adopting this setting. All crop limits and transforms are recorded.

The image encoders use their own pinned processors: original CLIP 224 input and BLIP 384 input. Do not feed a thresholded OCR image to both models as an undocumented substitute. Record any centre-crop/letterbox choice; changing pretrained preprocessing requires a named experiment, not silent resizing. Coordinates emitted by OCR must map back to the original for evidence overlays.

Limit recognized line count/crop widths (proposed maximum 128 lines) and bound the count of retry crops. Reaching a bound marks incomplete coverage, never “all fields matched.” No automatic unconstrained retries or large crop batches.

## 4. OCR and field extraction

OCR receives validated image references and local model manifests, never a download URL. Before importing Paddle in its child, check matching runtime verification. Return polygon, raw text, score and OCR configuration/model provenance for each line. Explicit Persian recognizer selection avoids assuming a generic Arabic label proves compatibility.

The extraction layer orders boxes with template/anchor rules aware of RTL text and LTR digit runs. It assigns numeric amount, written amount, date, recipient and bank with supporting spans, or a structured unknown state. Keep different candidate values when segmentation/field assignment is ambiguous; do not select whichever candidate happens to match the submission.

Normalize with reversible evidence links: digit glyphs, contextual letter variants and whitespace; preserve raw forms and ID leading zeros. Amounts use integers, explicit units and documented 10× toman/rial conversion. Amount-word parsing rejects unsupported grammar. Dates carry `solar_hijri` calendar and validation state; century/calendar ambiguity is unresolved. Banks use reviewed aliases, names use conservative normalization, not semantic identity guesses.

Internal numeric-versus-written-amount checks and image-versus-submission checks have different rule IDs and findings. An internal mismatch must not be obscured because one submitted amount happens to agree.

## 5. Semantic and caption branches

The embedding child encodes the image once using original ViT-B/32 and Persian supplied descriptions with the selected aligned multilingual text encoder. Optional original English CLIP is a profile-tagged baseline. Validate normalization, output dimensions and finiteness; equal dimensionality is not proof of cross-checkpoint alignment. Token-length overflow must be reported or split by a declared strategy, not silently lose important fields.

Cache image embeddings by input/preprocessing/model hashes; cache text embeddings by normalized submitted text, tokenizer/model and prompt version. Cosine scores belong to a named channel and candidate set; they do not carry a “correct cheque probability.” Avoid computing consistency by comparing the image only to its own OCR output.

BLIP consumes image-only neutral input; do not inject expected names/amounts. Decode without sampling, one beam, proposed maximum 32 new tokens and record settings. A generated caption is marked as synthetic supporting text. Caption-image or caption-submission similarities are exploratory correlated channels; no ITM field exists for this checkpoint. Caption failure/irrelevance never supplies an OCR value.

## 6. Caching, staged persistence and recovery

Job lifecycle: `pending → running → completed`, with alternative terminal `blocked`, `failed`, `cancelled`, `interrupted`. `completed` may have classification `uncertain`; operational lifecycle and scientific label are separate. No final label is stored for rejected intake; blocked/failed jobs without evaluable evidence may expose `uncertain` as a provisional summary, explicitly `is_final=false`.

Create document/submission/run rows in a short transaction. Publish immutable artifacts by temporary write then atomic rename **on the same filesystem**; never rename directly from `/tmp` onto a separate mounted output filesystem. Commit references only after successful publication. Final findings/result rows and final state commit together. Filesystem and SQLite cannot share a true atomic transaction: a crash can leave an orphan artifact, recovered by a documented reconciliation step; never keep a DB reference to a file that has not been published.

Each successful stage persists its manifest and evidence, allowing UI progress and later reuse. Disk cache contains data, not Python objects or pickled model instances. Cache keys include input hash, model revision/file hashes, parser/preprocessing/adapter versions and settings. Exact comparison/result keys also include independent submitted fields and profile/calibration version. Never reuse a previous verdict merely because the same image was uploaded.

On restart, acquire the single-job lock and mark stale running stage/run records interrupted. A surviving stage child cannot continue untracked: container init and process-group termination must reap/stop it. A user-requested retry creates a new run linked to the previous run and reuses only complete compatible stage artifacts. Database backup and output manifests are coordinated; exports are derived, not canonical replacements for DB evidence.

## 7. Fusion and explanation examples

| Supported evidence | Final classification | Required explanation |
| --- | --- | --- |
| Image amount 5,000,000 rials vs submission 50,000,000 rials, reliable parsed field | `inconsistent` | Both values, units, amount crop, parser/rule/version; unresolved other fields listed |
| All required fields equal, required verified stages complete, validated policy passes context | `consistent` | Evaluated scope/coverage and “no inconsistency detected within these fields”; no authenticity claim |
| Required date unreadable, amount equal, no supported contradiction | `uncertain` | Missing date evidence and review reason |
| All exact fields equal but contextual model disagreement under validated policy | `uncertain` | Context concern distinct from exact mismatch |
| Paddle not runtime verified or mandatory model cache absent | `uncertain` provisional/blocked | Capability missing; full analysis not completed |
| BLIP fails after a supported exact amount contradiction | `inconsistent`, review required | Known contradiction preserved plus incomplete caption stage |

Thresholds for reliable OCR/context and required field sets come from versioned validation profiles. Without calibration, raw evidence can be viewed but automatic `consistent` is unavailable. Human review comments/corrections are new attributed records; never silently overwrite raw model output or original labels.

Explanations are deterministic Persian templates with structured reason codes. Display raw and normalized values, image region, model provenance and limitations. Avoid generating prose with an LLM or combining correlated model scores as independent votes.

## 8. Data leaving the container

Inference reads only local dataset/uploads and model artifacts, writes SQLite/output/cache entries, and sends the local browser requested views/downloads. No financial document or OCR text is sent to model hubs. Only explicit acquisition mode may access model hosts, with no user document as input. Offline flags and local adapters prevent acquisition during inference; actual outbound network isolation is a separate deployment property, documented in [Docker design](docker_design.md).

JSON exports retain logical Unicode order, source hashes and schema/profile versions; CSV exports must preserve identifier/amount strings and mitigate spreadsheet formula interpretation for user-controlled cells. UI/export ordering must not change canonical stored strings. Dataset/output permissions and available space are readiness checks. Retention/cleanup is explicit and reference-aware; never automatically remove source documents, DB data or unreferenced-looking files while a job is active.
