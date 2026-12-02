# Stage 7 document image preprocessing

ChequeGuard preprocesses one local document image at a time. This stage provides a Python API and lossless artifacts for later OCR experiments. It follows the intake and geometry rules in the [data flow design](data_flow.md) and uses the [Stage 6 corpus](dataset_design.md) for timing.

## Input and geometry

`preprocess_document` accepts immutable bytes or a trusted local `pathlib.Path`. For paths, the case-insensitive extension must agree with the decoded format. PNG, JPEG (`.jpeg` and `.jpg`) and single-page TIFF (`.tif` and `.tiff`) are supported by the locked Docker image. TIFF can be disabled through `ImageLimits(allow_tiff=False)`. The TIFF tests cover uncompressed and LZW examples. The calling layer must resolve any user-selected path within its authorized dataset or upload root before passing it to the API.

The defaults are 10 MiB encoded, 20 million decoded pixels, and 32 to 10,000 pixels per input side. The loader checks dimensions at the header stage, rejects animated or multipage inputs, and runs Pillow's integrity check and full decode. Pillow's decompression bomb protection remains enabled. Unsupported and corrupt input raises `ImageValidationError`. [Pillow image format reference](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html)

EXIF orientation is applied once, including the mirrored orientations. The pinned TIFF decoder handles TIFF orientation during loading. Transparent pixels are composited onto white, and the working image uses 8-bit RGB. Shrinking uses area interpolation and preserves aspect ratio within pixel rounding. Default output is capped at 1,600 pixels on the long side, including padding. Small originals retain their pixel scale.

Optional deskew estimates the angle of nearly horizontal lines on a preview with a long side of at most 800 pixels. The fit requires agreeing lines at separated page heights. The default profile applies corrections from 0.35° through 8° and reports unresolved or out-of-range estimates. Rotation expands the canvas to retain source edges, then reduces it to the size limit if needed. Padding and rotation fill use a bright perimeter color when available, with a white fallback. Existing margins and borders stay in the image. [OpenCV Hough line documentation](https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html)

Each result includes a 3 × 3 affine matrix from encoded pixel centers to processed pixel centers. It combines EXIF orientation, scaling, deskew, and padding with a consistent `(x, y)` convention. `result.to_original(points)` maps points from any variant back to the encoded image. A point on synthetic padding can map outside the source.

## Profiles and quality

All profiles retain the exact encoded original, its SHA-256, format and dimensions, plus a color working image. Every variant shares the working geometry.

- `minimal` applies EXIF correction and bounded resizing. It returns color only.
- `balanced` adds conservative deskew and eight pixels of padding, plus separate straight grayscale and enhanced grayscale variants. The enhanced variant uses a 3 × 3 median filter followed by contrast-limited adaptive histogram equalization (CLAHE).
- `threshold` adds an adaptive Gaussian binary image to the balanced outputs. Its neighborhood is 31 pixels and its offset is 8.
- A `PreprocessingProfile` can set the long-side limit, deskew, skew limit, padding, grayscale output, median filtering, CLAHE, and thresholding independently.

Each output has a size, contrast span (98th minus 2nd luminance percentiles), Laplacian variance, and advisory flags for low resolution, low contrast, low edge detail, or near-uniform pixels. Metrics are sampled on a preview of at most 512 pixels on the long side. Low edge detail can reflect blur or sparse content. These flags describe images and do not determine document labels or predict OCR accuracy.

Small Persian dots, marks, and faint strokes can disappear under filtering or thresholding. Compare grayscale and color with the enhanced and binary variants during later OCR evaluation. Deskew is suited to mild in-plane rotation with line evidence. Sparse, perspective-distorted, upside-down, or already cropped inputs can require additional evidence or manual review.

## Use from Python inside Docker

```python
from pathlib import Path
from chequeguard.preprocessing import preprocess_document, save_preprocessing

source = Path("/data/datasets/images/CG-SYN-0001-v0.jpg")
result = preprocess_document(source, "threshold")
metadata_path = save_preprocessing(result, Path("/data/outputs/preprocessing/example"))
```

Set `DATASET_DIR=./data/generated` for the example dataset path with Compose. The API has no implicit writes. An explicit save publishes a new directory containing the original bytes, lossless PNG variants with no copied source metadata, and relative paths, settings, timing, quality, and geometry in `metadata.json`. An existing destination is rejected, and the input file remains intact. Originals can contain sensitive pixels or EXIF metadata. Store them in the private output volume.

Run validation from the checkout root with the Stage 6 dataset mounted read-only:

```bash
docker build --target validation -t chequeguard:stage7-validation .
docker run --rm --network none --cpus 2 -e OPENCV_FOR_THREADS_NUM=1 \
  --mount "type=bind,source=$PWD/data/generated,target=/fixture,readonly" \
  -e CHEQUEGUARD_TEST_DATASET=/fixture \
  chequeguard:stage7-validation python -m unittest discover -s tests -v
```

The preprocessing tests also run on their own without the dataset mount by replacing the command after the image name with `python -m unittest tests.unit.test_preprocessing -v`.

## Debian timing measurements

All **47 tests passed** in Docker on the Debian i5-2400S, including 11 preprocessing
tests. The fixtures cover clean, low-contrast, noisy and rotated input, different
resolutions, format mismatches, corruption and multipage rejection. They also
check coordinate mapping, optional variants and lossless artifact saving.

The timing run used all **175 distinct** Stage 6 JPEGs at 1120 × 480, with one
OpenCV thread, two container CPUs and a 1 GiB memory limit. Each profile was
warmed up once. Times include reading, validation, decoding, processing, and
quality checks. Artifact writing and container startup were outside the timing.

- `minimal` measured **11.0 ms median** and **12.5 ms p95** per image.
- `balanced` measured **51.8 ms median** and **61.8 ms p95** per image.
- `threshold` measured **65.3 ms median** and **78.3 ms p95** per image.

Both deskew profiles applied a correction to all 86 rotated images and left all
89 clean images unrotated. The median absolute difference between the applied
correction and the inverse of the generator's recorded angle was **0.088°** on
the rotated images. This measures synthetic rotation recovery under familiar
layouts. Real scan behavior and OCR accuracy remain unmeasured.

To reproduce the latency measurement, run this from the same checkout:

```bash
docker run --rm --network none --cpus 2 --memory 1g -i \
  --mount "type=bind,source=$PWD/data/generated,target=/fixture,readonly" \
  chequeguard:stage7-validation python - <<'PY'
from pathlib import Path
from statistics import median
import cv2
from chequeguard.preprocessing import preprocess_document

cv2.setNumThreads(1)
paths = sorted(Path("/fixture/images").glob("*.jpg"))
for profile in ("minimal", "balanced", "threshold"):
    preprocess_document(paths[0], profile)
    times = sorted(preprocess_document(path, profile).timing.total_ms for path in paths)
    print(profile, "n", len(times), "median ms", round(median(times), 2),
          "p95 ms", round(times[(95 * len(times) + 99) // 100 - 1], 2))
PY
```
