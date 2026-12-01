#!/usr/bin/env python3
"""Convert a pip --dry-run --ignore-installed --report into a hashed wheel lock.

Run the resolver in the pinned Linux amd64/Python 3.11 container first. This
script only reads its metadata report; it never installs packages or downloads.
"""

import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlparse


def render(report: dict) -> str:
    lines = [
        "# Generated from requirements.in in pinned CPython 3.11 / Linux amd64.",
        "# Exact wheel hashes; CPU PyTorch URLs prevent accidental CUDA resolution.",
        "# Paddle/PaddleOCR excluded: tested wheels raised SIGILL on target CPU.",
        "--index-url https://pypi.org/simple",
        "--only-binary=:all:",
        "",
    ]
    seen = set()
    for item in sorted(report["install"], key=lambda entry: entry["metadata"]["name"].lower()):
        name, version = item["metadata"]["name"], item["metadata"]["version"]
        normalized = re.sub(r"[-_.]+", "-", name).lower()
        if normalized in seen:
            raise ValueError(f"Duplicate distribution: {name}")
        seen.add(normalized)
        url = item["download_info"]["url"]
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.username or parsed.password or parsed.query:
            raise ValueError(f"Unsafe wheel URL for {name}")
        if not parsed.path.endswith(".whl"):
            raise ValueError(f"Not a binary wheel: {name}")
        digest = item["download_info"]["archive_info"]["hashes"]["sha256"]
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise ValueError(f"Invalid SHA256 for {name}")
        if normalized.startswith(("nvidia-", "cuda-")) or normalized in {"paddlepaddle", "paddleocr", "paddlex"}:
            raise ValueError(f"Excluded runtime package: {name}")
        if normalized in {"torch", "torchvision"}:
            if not version.endswith("+cpu") or parsed.hostname not in {"download.pytorch.org", "download-r2.pytorch.org"}:
                raise ValueError(f"Not an official CPU wheel: {name}")
            requirement = f"{name} @ {url}"
        else:
            if parsed.hostname != "files.pythonhosted.org":
                raise ValueError(f"Unexpected package host: {name}")
            requirement = f"{name}=={version}"
        lines.append(f"{requirement} --hash=sha256:{digest}")
    if not {"torch", "torchvision", "streamlit", "opencv-python-headless"} <= seen:
        raise ValueError("Core dependencies missing from resolver report")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(json.loads(args.report.read_text())))


if __name__ == "__main__":
    main()
