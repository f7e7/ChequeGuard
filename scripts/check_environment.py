#!/usr/bin/env python3
"""Model-free, isolated native-runtime checks; never acquire checkpoints.

Exit 0 means these environment checks passed, not that pretrained OCR or
semantic inference has been validated. Each native check runs in a child so
an illegal instruction is reported rather than killing the entire audit.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request


CHECKS = {
    "numpy": """
import numpy as np
a = np.arange(64, dtype=np.float32).reshape(8, 8)
assert np.isfinite(a @ a.T).all()
assert np.linalg.solve(np.eye(3), np.ones(3)).tolist() == [1., 1., 1.]
detail = {'version': np.__version__, 'matrix_multiply': True, 'linear_solve': True}
""",
    "pillow": """
import io
from PIL import Image, __version__
buffer = io.BytesIO()
Image.new('RGB', (32, 16), 'white').save(buffer, format='PNG')
buffer.seek(0)
assert Image.open(buffer).convert('RGB').size == (32, 16)
detail = {'version': __version__, 'png_roundtrip': True}
""",
    "opencv": """
import cv2
import numpy as np
cv2.setNumThreads(1)
a = np.zeros((32, 32, 3), dtype=np.uint8)
b = cv2.cvtColor(cv2.resize(a, (16, 16)), cv2.COLOR_BGR2GRAY)
_, mask = cv2.threshold(b, 127, 255, cv2.THRESH_BINARY)
cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
detail = {'version': cv2.__version__, 'threads': cv2.getNumThreads(),
          'resize_color_threshold_contours': True}
""",
    "torch": """
import torch
import torch.nn.functional as F
torch.set_num_threads(int(os.environ['CPU_THREADS']))
torch.set_num_interop_threads(1)
assert '+cpu' in torch.__version__, 'Expected official CPU wheel'
assert torch.version.cuda is None and not torch.cuda.is_available()
a = torch.arange(64, dtype=torch.float32).reshape(8, 8)
assert torch.isfinite(a @ a.T).all()
b = F.conv2d(torch.ones(1, 3, 16, 16), torch.ones(4, 3, 3, 3))
assert torch.isfinite(F.layer_norm(b, b.shape[1:])).all()
q = torch.ones(1, 2, 4, 8)
assert torch.isfinite(F.scaled_dot_product_attention(q, q, q)).all()
detail = {'version': torch.__version__, 'cuda_available': False,
          'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
          'cpu_capability': torch.backends.cpu.get_cpu_capability(),
          'matmul_conv_layernorm_attention': True}
""",
    "torchvision": """
import torch
import torchvision
from torchvision.ops import nms
from torchvision.transforms import functional as TF
from PIL import Image
boxes = torch.tensor([[0., 0., 10., 10.], [1., 1., 9., 9.]])
assert nms(boxes, torch.tensor([.9, .8]), .5).tolist() == [0]
assert TF.to_tensor(Image.new('RGB', (8, 8))).shape == (3, 8, 8)
detail = {'version': torchvision.__version__, 'native_nms': True, 'image_transform': True}
""",
    "transformers": """
from transformers import (CLIPModel, CLIPProcessor, BlipForConditionalGeneration,
                          BlipProcessor, __version__)
detail = {'version': __version__, 'clip_classes': True, 'blip_caption_classes': True,
          'checkpoints_loaded': False}
""",
    "sentence_transformers": """
from sentence_transformers import SentenceTransformer, __version__
detail = {'version': __version__, 'checkpoints_loaded': False}
""",
    "pandas_arrow": """
import pandas as pd
import pyarrow as pa
frame = pd.DataFrame({'recipient': ['نمونه'], 'amount_rial': [5000000]})
assert pa.Table.from_pandas(frame).to_pandas().equals(frame)
detail = {'pandas': pd.__version__, 'pyarrow': pa.__version__, 'persian_integer_roundtrip': True}
""",
    "scipy_sklearn": """
import numpy as np
import scipy
import sklearn
from scipy.linalg import solve
from sklearn.metrics.pairwise import cosine_similarity
assert np.allclose(solve(np.eye(2), [1, 2]), [1, 2])
assert np.allclose(cosine_similarity([[1., 0.]], [[1., 0.]]), [[1.]])
detail = {'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__, 'native_ops': True}
""",
    "hub_tokenizers_safetensors": """
import huggingface_hub
import tokenizers
import safetensors
import hf_xet
import numpy as np
from safetensors.numpy import save, load
assert load(save({'a': np.ones(2, dtype=np.float32)}))['a'].tolist() == [1., 1.]
from tokenizers import Tokenizer, models
assert Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]')).encode('test').ids == [0]
detail = {'hub': huggingface_hub.__version__, 'tokenizers': tokenizers.__version__,
          'safetensors': safetensors.__version__, 'no_downloads': True}
""",
    "streamlit": """
import streamlit
detail = {'version': streamlit.__version__, 'import': True}
""",
    "paddle": """
import paddle
paddle.set_device('cpu')
paddle.set_num_threads(int(os.environ['CPU_THREADS'])) if hasattr(paddle, 'set_num_threads') else None
assert not paddle.is_compiled_with_cuda()
paddle.utils.run_check()
a = paddle.arange(64, dtype='float32').reshape([8, 8])
assert bool(paddle.isfinite(paddle.matmul(a, a, transpose_y=True)).all())
b = paddle.nn.functional.conv2d(paddle.ones([1, 3, 16, 16]), paddle.ones([4, 3, 3, 3]))
assert bool(paddle.isfinite(b).all())
detail = {'version': paddle.__version__, 'cuda_build': False,
          'runtime_self_check': True, 'matmul_conv': True,
          'pretrained_persian_ocr_verified': False}
""",
    "paddleocr": """
from paddleocr import PaddleOCR
import paddleocr
import paddlex
detail = {'paddleocr': paddleocr.__version__, 'paddlex': paddlex.__version__,
          'import': True, 'pipeline_constructed': False, 'checkpoints_loaded': False}
""",
    "ocr_native_dependencies": """
import pyclipper
import pypdfium2 as pdfium
from shapely.geometry import Point
from cryptography.hazmat.primitives import hashes
import pydantic_core
assert pyclipper.Area([[0, 0], [10, 0], [10, 10], [0, 10]]) == 100
assert Point(0, 0).buffer(1).area > 3
document = pdfium.PdfDocument.new()
page = document.new_page(32, 32)
bitmap = page.render(scale=1)
bitmap.close()
page.close()
document.close()
digest = hashes.Hash(hashes.SHA256())
digest.update(b'probe')
assert len(digest.finalize()) == 32
detail = {'pyclipper_shapely_pdfium_cryptography_pydantic': True}
""",
    "sqlite": """
import sqlite3
with sqlite3.connect(':memory:') as db:
    db.execute('create table example (text_value text, amount integer)')
    db.execute('insert into example values (?, ?)', ('نمونه', 5000000))
    assert db.execute('select * from example').fetchone() == ('نمونه', 5000000)
detail = {'version': sqlite3.sqlite_version, 'persian_integer_roundtrip': True}
""",
}


def configure_environment() -> None:
    threads = int(os.environ.get("CPU_THREADS", "2"))
    if not 1 <= threads <= 64:
        raise ValueError("CPU_THREADS must be between 1 and 64")
    os.environ["CPU_THREADS"] = str(threads)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(threads)
    # This diagnostic has no online mode, regardless of inherited settings.
    os.environ.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
        "FLAGS_use_mkldnn": "0",
    })


def cpu_info() -> dict:
    text = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    values = {}
    for line in text.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            values.setdefault(key.strip(), value.strip())
    flags = set(values.get("flags", "").split())
    return {
        "model": values.get("model name", platform.processor()),
        "logical_cpus": os.cpu_count(),
        "affinity_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "instructions": {key: key in flags for key in ("sse4_2", "avx", "avx2", "fma", "f16c", "avx512f")},
        "fingerprint": hashlib.sha256((values.get("model name", "") + " ".join(sorted(flags))).encode()).hexdigest(),
    }


def run_check(name: str, timeout: int) -> dict:
    code = "import json, os\n" + CHECKS[name] + "\nprint('CHECK_RESULT=' + json.dumps(detail))\n"
    started = time.monotonic()
    try:
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"name": name, "passed": False, "error": "timeout", "timeout_seconds": timeout}
    payload = next((line.removeprefix("CHECK_RESULT=") for line in reversed(result.stdout.splitlines())
                    if line.startswith("CHECK_RESULT=")), None)
    record = {"name": name, "passed": result.returncode == 0 and payload is not None,
              "seconds": round(time.monotonic() - started, 3), "returncode": result.returncode}
    if payload is not None:
        record["details"] = json.loads(payload)
    if not record["passed"]:
        record["error"] = "illegal_instruction" if result.returncode == -signal.SIGILL else "runtime_failure"
        record["diagnostic"] = (result.stdout + result.stderr)[-6000:]
    elif result.stderr:
        record["warnings"] = result.stderr[-2000:]
    return record


def check_storage() -> dict:
    defaults = {
        "models": ("MODEL_CACHE_ROOT", "/var/lib/chequeguard/models"),
        "cache": ("CACHE_ROOT", "/var/cache/chequeguard"),
        "database": ("DB_ROOT", "/var/lib/chequeguard/db"),
        "outputs": ("OUTPUT_ROOT", "/data/outputs"),
    }
    for _, (env, default) in defaults.items():
        root = Path(os.environ.get(env, default))
        with tempfile.TemporaryFile(dir=root) as handle:
            handle.write(b"environment probe")
    data = Path(os.environ.get("DATASET_ROOT", "/data/datasets"))
    if not data.is_dir():
        raise ValueError("Dataset directory is missing")
    import sqlite3
    dbroot = Path(os.environ.get("DB_ROOT", "/var/lib/chequeguard/db"))
    with tempfile.TemporaryDirectory(dir=dbroot) as scratch:
        with sqlite3.connect(str(Path(scratch) / "probe.sqlite3")) as db:
            assert db.execute("pragma journal_mode=WAL").fetchone()[0] == "wal"
            db.execute("create table probe (amount integer)")
    return {"name": "storage", "passed": True, "writable_roots": list(defaults),
            "dataset_present": True, "sqlite_wal": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", choices=sorted(CHECKS), action="append", help="Run only the selected check(s)")
    parser.add_argument("--timeout", type=int, default=120, help="Per-child timeout in seconds")
    parser.add_argument("--skip-storage", action="store_true", help="For image-only native checks without mounted volumes")
    parser.add_argument("--output", type=Path, help="Write JSON report to an existing writable directory")
    parser.add_argument("--health", action="store_true", help="Only query the environment UI's liveness endpoint")
    args = parser.parse_args()
    if args.health:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8501/_stcore/health", timeout=3) as response:
                return 0 if response.status == 200 else 1
        except (OSError, ValueError):
            return 1
    configure_environment()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    packages = sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions())
    report = {
        "schema_version": 1, "python": platform.python_version(), "platform": platform.machine(),
        "libc": platform.libc_ver(), "uid": os.getuid() if hasattr(os, "getuid") else None,
        "cpu": cpu_info(), "packages": dict(packages),
        "lock_sha256": hashlib.sha256(Path(__file__).resolve().parents[1].joinpath("requirements.txt").read_bytes()).hexdigest()
        if Path(__file__).resolve().parents[1].joinpath("requirements.txt").exists() else None,
        "checkpoints_downloaded": False, "pretrained_inference_verified": False,
        "checks": [],
    }
    if any(name.lower().startswith(("nvidia-", "cuda-")) for name, _ in packages):
        report["checks"].append({"name": "cpu_only_packages", "passed": False, "error": "CUDA dependencies installed"})
    paddle_checks = {"paddle", "paddleocr", "ocr_native_dependencies"}
    paddle_installed = "paddlepaddle" in dict(packages)
    report["ocr"] = {
        "paddle_packages_installed": paddle_installed,
        "status": "runtime_checks_only" if paddle_installed else "not_installed",
        "pretrained_persian_ocr_verified": False,
    }
    selected = args.check or [name for name in CHECKS if paddle_installed or name not in paddle_checks]
    for name in selected:
        record = run_check(name, args.timeout)
        report["checks"].append(record)
        print(f"{name}: {'PASS' if record['passed'] else 'FAIL'}", file=sys.stderr, flush=True)
    if not args.skip_storage:
        try:
            report["checks"].append(check_storage())
        except (OSError, ValueError, AssertionError) as error:
            report["checks"].append({"name": "storage", "passed": False, "error": str(error)})
    report["passed"] = all(check["passed"] for check in report["checks"])
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        # Named reports are diagnostics only, never model-readiness certificates.
        args.output.write_text(text)
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
