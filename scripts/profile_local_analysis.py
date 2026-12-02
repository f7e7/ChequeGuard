"""Measure fresh-worker analysis on fixed synthetic inputs inside Docker."""

import argparse
import json
from pathlib import Path
from resource import RUSAGE_CHILDREN, RUSAGE_SELF, getrusage
from time import perf_counter

from chequeguard.core.analysis import analyze_document, preview_document
from chequeguard.core.startup import initialize_application
from chequeguard.decision import Submission


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="directory of local synthetic images")
    args = parser.parse_args()
    application = initialize_application()
    rows = []
    for name in ("CG-SYN-0009-v0.jpg", "CG-SYN-0001-v2.jpg", "CG-SYN-0003-v3.jpg"):
        data = (args.images / name).read_bytes()
        started = perf_counter()
        preview_document(data)
        preview_s = perf_counter() - started
        started = perf_counter()
        marks = {}

        def progress(stage: str) -> None:
            marks[stage] = perf_counter()

        saved = analyze_document(application, data, Submission({}, "چک تمرینی برای پرداخت هزینه پژوهشی"), progress)
        total_s = perf_counter() - started
        durations = {name: round(marks[end] - marks[begin], 3) for name, begin, end in
                     (("preprocessing", "preprocess", "ocr"), ("CLIP", "clip", "blip"), ("BLIP", "blip", "decision"))}
        rows.append({"fixture": name, "preview_s": round(preview_s, 3), "analysis_s": round(total_s, 3),
                     "stage_wall_s": durations, "stages": saved.evidence["stages"],
                     "classification": saved.summary.classification})
    peak = Path("/sys/fs/cgroup/memory.peak")
    print(json.dumps({"threads": application.settings.cpu_threads, "runs": rows,
                      "parent_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
                      "max_child_peak_rss_kib": getrusage(RUSAGE_CHILDREN).ru_maxrss,
                      "container_peak_bytes": int(peak.read_text()) if peak.is_file() else None}, indent=2))


if __name__ == "__main__":
    main()
