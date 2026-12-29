"""Local model measurements for Stage 13; one model family per process."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

from chequeguard.multimodal.blip_captioner import BlipCaptioner
from chequeguard.multimodal.clip_analyzer import ClipAnalyzer, ClipInputError
from scripts.generate_dataset import LABELS


def load_dataset(root):
    blob = (root / "manifest.json").read_bytes()
    manifest = json.loads(blob)
    if manifest["schema_version"] != 1 or manifest["synthetic"] is not True:
        raise ValueError("Expected the v1 synthetic dataset")
    owners, image_owners, ids = {}, {}, set()
    grouped = defaultdict(list)
    for row in manifest["samples"]:
        split, group, image = row["split"], row["group_id"], row["image_sha256"]
        if (owners.setdefault(group, split) != split or image_owners.setdefault(image, group) != group
                or row["id"] in ids):
            raise ValueError("Family/image overlap or duplicate ID")
        ids.add(row["id"])
        grouped[split].append(row)
    if set(grouped) != {"train", "validation", "test"}:
        raise ValueError(f"Unexpected splits: {sorted(grouped)}")
    return manifest["seed"], sha256(blob).hexdigest(), grouped


def image_bytes(root, row):
    path = (root / row["image_path"]).resolve()
    if not path.is_relative_to(root.resolve() / "images") or not path.is_file():
        raise ValueError("Expected an image inside the dataset")
    data = path.read_bytes()
    if sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError("Encoded image disagrees with manifest")
    return data


def submission_values(row):
    parsed = {lhs: rhs.strip() for lhs, colon, rhs in (line.partition(":") for line in row["submitted_text"].splitlines())
              if colon}
    return {key: parsed[label] for key, label in LABELS.items()}


def description(row):
    values = submission_values(row)
    # Keep every submitted value, including purpose, and conserve tokens by omitting repeated labels.
    return "؛ ".join(values.values())


def clip_scores(root, grouped):
    worker = ClipAnalyzer(cpu_threads=2)
    images = defaultdict(list)
    for split in ("validation", "test"):
        for row in grouped[split]:
            images[row["image_sha256"]].append(row)
    scores, errors, timings = {}, {}, {}
    identity = None
    for digest, rows in sorted(images.items()):
        content = image_bytes(root, rows[0])
        candidates = [description(row) for row in rows]
        # Different raw rows may produce the same text; encode each distinct text only once per image.
        unique = list(dict.fromkeys(candidates))
        try:
            reports = [(unique, worker.score(content, unique))]
        except ClipInputError:
            reports = []
            for text in unique:
                try:
                    reports.append(([text], worker.score(content, [text])))
                except ClipInputError as exc:
                    for row, candidate in zip(rows, candidates, strict=True):
                        if candidate == text:
                            errors[row["id"]] = str(exc)
        found = {}
        for strings, report in reports:
            identity = (report.channel, report.vision_id, report.vision_revision, report.text_id, report.text_revision)
            if report.image_sha256 != digest:
                raise ValueError("Unbound CLIP output")
            found.update((text, dict(asdict(score), image_sha256=report.image_sha256)) for text, score in zip(strings, report.scores, strict=True))
        if reports:
            timings[digest] = {key: sum(getattr(report, key) for _, report in reports)
                               for key in ("load_ms", "image_ms", "total_ms")}
        scores.update((row["id"], found[text]) for row, text in zip(rows, candidates, strict=True) if text in found)
    return {"scores": scores, "identity": identity, "timings_by_image": timings, "input_errors": errors}


def blip_captions(root, grouped):
    worker = BlipCaptioner(cpu_threads=2)
    rows = {row["image_sha256"]: row for row in grouped["test"]}
    return {"captions": {digest: asdict(worker.caption(image_bytes(root, row))) for digest, row in sorted(rows.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("clip", "blip"))
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    seed, digest, grouped = load_dataset(args.dataset)
    start = perf_counter()
    result = (clip_scores if args.stage == "clip" else blip_captions)(args.dataset, grouped)
    result.update(stage=args.stage, dataset_sha256=digest, seed=seed, elapsed_ms=(perf_counter()-start)*1000,
                  peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                  software={pkg: version(pkg) for pkg in ("torch", "transformers", "sentence-transformers", "Pillow")})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
