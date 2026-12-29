# Stage 14: Persian RTL interface

The Streamlit runtime exposes five Persian views: home, document analysis, current result, SQLite history, and about. The views call the local analysis service and present the existing decision engine’s result. No view imports or implements a model backend. The app starts without loading model weights and does not infer a production acceptance threshold.

## Boundaries and execution

- `ui/app.py` selects a view and initializes application metadata; `views.py` uses native Streamlit widgets and shows stage progress; `labels.py` translates domain values and deterministic reason codes. `styles.py` contains local CSS and static markup. The app imports no external fonts or scripts. Browser font fallback uses Tahoma, locally available Arabic/Persian fonts, or a system sans serif. The pinned Streamlit uploader still owns native accessibility/error strings; the drop-zone instructions and app-level handling are presented in Persian.
- The analysis service uses Stage 7 intake and preprocessing. Both previews are bounded; the original preview is upright and re-encoded for display. The enhanced preview is a separate document image and does not replace the input. The embedding and caption processors each consume original bytes and apply their own checkpoint preprocessing. No browser path or file name is passed to the backend or stored in SQLite. The Stage 7 byte, dimension, format, and frame checks still apply to uploaded content.
- One advisory lock on the Linux SQLite volume prevents concurrent local inference across browser sessions. A job executes CLIP and BLIP in sequential short-lived Python processes, with separate 180-second stage timeouts and one-use CPU settings from the container. Each child receives input over a private pipe; uploaded bytes and the free-text description are not written to a worker file or command line. Missing weights, excessive text length, timeout, or model failure affect only that stage. Browser progress shows stage changes; it is not an ETA or a resumable background queue.
- Stage 8’s OCR adapter remains disabled by the validated default configuration. The history schema has room for OCR region evidence and extraction details, but no real OCR text is generated today. Classification calls `decide` without a calibrated profile. Missing OCR usually yields `uncertain`; a contradiction within independent submitted amounts can still yield `inconsistent`. CLIP is raw context and BLIP is descriptive. Review-required evidence stays visually separate from confirmed conflict categories.

The two previews share one decode. During analysis the parent validates the
image again without generating unused OCR variants. Compose passes CPU_THREADS
to OpenCV as well as the math libraries. Only CLIP receives the description.
The caption checkbox defaults to enabled. Disabling it avoids launching BLIP
and records `skipped` in history. If the description is also empty, neither
model runs. The decision still records missing evidence. These controls do
not change the separate evaluation scripts.

## Result views and persistence

The UI uses RTL reading order, local Persian-friendly typography, textual status labels with distinct colors, and responsive native columns. A scrollable semantic HTML table presents field, submission, image, parse status and comparison. Dynamic table cells are HTML-escaped. Other user/model strings are rendered as text; images pass through bounded intake before rendering. Previews exist only in the active browser session. The result view separates normalized values, original submitted values, OCR confidence when present, model evidence, missing items, and warnings.

The additive SQLite v2 migration preserves v1 metadata and creates `analysis_results`. Completed snapshots are inserted in one transaction. Each row has a random result ID, UTC timestamp, classification, and versioned JSON evidence; the app reads history in pages of 20. This stage stores no raw image files, original filename, or standalone description in history, but normalized and original structured fields, OCR evidence if available, hashes, and model output are retained locally. History shares the same SQLite volume across sessions. Keep the loopback binding; this prototype does not implement authentication, encryption at rest, per-user history, retention policies, or interrupted-job replay.

## Validation

The Docker suite covers migration of an existing v1 database, startup without model weights, empty history, invalid input, both previews, analysis progress, distinction between a supported conflict and missing OCR, and retrieval in a separate view. The browser check used an isolated Compose project and a synthetic image with the actual cached CLIP and BLIP. It checked RTL at desktop and mobile widths, invalid uploads, both previews, progress, an uncertain result with real model evidence, and reopening it from SQLite after a browser reload. No real OCR, real banking data, or Windows execution was tested. See the [user guide](user_guide.md) for running the same Compose application.
