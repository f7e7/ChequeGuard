"""Run the fixed Stage 10 four-condition synthetic CLIP evaluation offline."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median, quantiles

from chequeguard.multimodal.clip_analyzer import ClipAnalyzer

CONDITIONS = ("matched", "clear_context_mismatch", "factual_near_miss", "unrelated")
_LABELS = ("نوع سند:", "مبلغ عددی:", "تاریخ شمسی:", "گیرنده:", "بانک:")


def _short_description(submitted_text: str) -> str:
    lines = [line for line in submitted_text.splitlines() if line.startswith(_LABELS)]
    if len(lines) != len(_LABELS):
        raise ValueError("Missing a required description line in the Stage 6 fixture")
    return "\n".join(lines)


def _stats(values: list[float]) -> dict[str, float | int]:
    return {
        "n": len(values), "min": min(values), "median": median(values), "max": max(values),
        "p25": quantiles(values, n=4, method="inclusive")[0],
        "p75": quantiles(values, n=4, method="inclusive")[2],
    }


def evaluate(dataset: Path, analyzer: ClipAnalyzer) -> dict:
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    groups = defaultdict(dict)
    for row in manifest["samples"]:
        if row["split"] == "test" and row["category"] in {"fully_consistent", "amount_mismatch"}:
            groups[row["group_id"]][row["category"]] = row
    if len(groups) < 2:
        raise ValueError("Expected at least two held-out source families")
    observations = []
    seen_hashes = set()
    for group, rows in sorted(groups.items()):
        matched, near = rows["fully_consistent"], rows["amount_mismatch"]
        if matched["image_sha256"] != near["image_sha256"] or matched["image_sha256"] in seen_hashes:
            raise ValueError("Expected one distinct image per source family, shared by its matched and near-miss pairs")
        seen_hashes.add(matched["image_sha256"])
        candidates = (
            _short_description(matched["submitted_text"]),
            "یک برگه تمرین هندسه با شکل‌ها و فرمول‌ها برای دانش‌آموزان",
            _short_description(near["submitted_text"]),
            "گوزنی در جنگل انبوه کنار رودخانه‌ای در کوهستان ایستاده است",
        )
        if candidates[0] == candidates[2]:
            raise ValueError("Near-miss amount must change its description")
        image = dataset / matched["image_path"]
        scored = analyzer.score(image.read_bytes(), candidates)
        if scored.image_sha256 != matched["image_sha256"]:
            raise ValueError("Image bytes do not match the manifest")
        observations.append({
            "group": group, "scores": {label: item.cosine_similarity for label, item in zip(CONDITIONS, scored.scores, strict=True)},
            "tokens": [item.tokens for item in scored.scores], "image_ms": scored.image_ms,
            "total_ms": scored.total_ms, "load_ms": scored.load_ms,
        })
    return {
        "channel": scored.channel,
        "vision": [scored.vision_id, scored.vision_revision], "text": [scored.text_id, scored.text_revision],
        "distributions": {label: _stats([item["scores"][label] for item in observations]) for label in CONDITIONS},
        "matched_higher": {label: sum(item["scores"]["matched"] > item["scores"][label] for item in observations) for label in CONDITIONS[1:]},
        "model_load_ms": observations[0]["load_ms"],
        "warm_document_ms_no_load": _stats([item["total_ms"] - item["load_ms"] for item in observations]),
        "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        "observations": observations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="generated dataset directory containing manifest.json")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Hugging Face Hub cache override")
    parser.add_argument("--cpu-threads", type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, ClipAnalyzer(args.cache_dir, cpu_threads=args.cpu_threads)), indent=2))


if __name__ == "__main__":
    main()
