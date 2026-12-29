"""Summarize Stage 13's offline inference and transcript-assisted diagnostics."""

import argparse
import csv
import json
import platform
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter

from PIL import Image, ImageDraw, ImageFont

from chequeguard.decision import Calibration, Classification, ComparisonStatus, Conflict, Submission, decide
from chequeguard.extraction import FieldName
from chequeguard.multimodal.blip_captioner import BLIP_MODEL_ID, BLIP_REVISION, DEFAULT_MAX_NEW_TOKENS, CaptionReport
from chequeguard.multimodal.clip_analyzer import CLIP_IDENTITY, ClipReport, ClipScore, prepare_clip_text
from chequeguard.ocr import OCRDocument, OCRRegion, probe_paddle_cpu
from chequeguard.preprocessing import preprocess_document
from scripts.evaluation_inference import description, image_bytes, load_dataset, submission_values
from scripts.generate_dataset import LABELS

CLASSES = tuple(Classification)
CONSISTENT, INCONSISTENT, UNCERTAIN = CLASSES
METHODS = {"A": "OCR + rules", "B": "CLIP only", "C": "OCR + CLIP", "D": "OCR + BLIP", "E": "full fusion"}
FIELDS = dict(zip(("document_type", "amount", "amount_in_words", "date", "recipient", "issuer", "bank"),
                  FieldName, strict=True))
TRANSCRIPT_ID = ("reference-transcript", "ideal-readable-fields", "synthetic-inline-labels", "reference")
CATEGORIES = {
    "amount_mismatch": Conflict.AMOUNT, "amount_in_words_mismatch": Conflict.AMOUNT_IN_WORDS,
    "date_mismatch": Conflict.DATE, "recipient_mismatch": Conflict.RECIPIENT,
    "bank_or_issuer_mismatch": Conflict.ISSUER_OR_BANK, "document_type_mismatch": Conflict.DOCUMENT_TYPE,
    "semantic_inconsistency": Conflict.SEMANTIC, "missing_information": Conflict.MISSING_EVIDENCE,
    "unreadable_or_ambiguous_text": Conflict.MISSING_EVIDENCE,
}


def ratio(n, d):
    return n / d if d else None


def metrics(truth, predicted):
    counts = Counter(zip(truth, predicted, strict=True))
    if any(actual not in CLASSES or guess not in CLASSES for actual, guess in counts):
        raise ValueError("Unknown classification would be omitted from the confusion matrix")
    matrix = [[counts[actual, prediction] for prediction in CLASSES] for actual in CLASSES]
    n = len(truth)
    per_class = {}
    for i, label in enumerate(CLASSES):
        tp, actual, predicted_n = matrix[i][i], sum(matrix[i]), sum(row[i] for row in matrix)
        fp, fn = predicted_n - tp, actual - tp
        per_class[label] = {"support": actual, "precision": ratio(tp, predicted_n), "recall": ratio(tp, actual),
                            "f1": ratio(2*tp, 2*tp+fp+fn), "false_positive_rate": ratio(fp, n-actual),
                            "false_negative_rate": ratio(fn, actual)}
    f1 = [per_class[label]["f1"] for label in CLASSES]
    return {"n": n, "accuracy": ratio(sum(matrix[i][i] for i in range(len(CLASSES))), n),
            "macro_f1": sum(v if v is not None else 0 for v in f1)/len(CLASSES) if n else None,
            "uncertain_rate": ratio(sum(row[2] for row in matrix), n), "per_class": per_class,
            "false_accept_count": matrix[1][0], "false_alarm_on_consistent_count": matrix[0][1],
            "confusion_matrix": matrix}


def clip_class(score, low, high):
    if score is None:
        return UNCERTAIN
    return INCONSISTENT if score < low else CONSISTENT if score >= high else UNCERTAIN


def fit_clip(validation, scores):
    truth = [row["expected_classification"] for row in validation]
    data = [scores[row["id"]]["cosine_similarity"] if row["id"] in scores else None for row in validation]
    ordered = sorted(set(v for v in data if v is not None))
    if not ordered:
        raise ValueError("No valid validation scores")
    boundaries = sorted({-1., 1., *((a+b)/2 for a, b in zip(ordered, ordered[1:]))})
    best = None
    for i, low in enumerate(boundaries):
        for high in boundaries[i+1:]:
            m = metrics(truth, [clip_class(score, low, high) for score in data])
            objective = (m["macro_f1"], -m["false_accept_count"], -m["false_alarm_on_consistent_count"],
                         -m["uncertain_rate"], -low, -high)
            if best is None or objective > best[0]:
                best = (objective, low, high, m)
    return {"low": best[1], "high": best[2], "metrics": best[3], "boundary_count": len(boundaries)}


def transcript_ocr(row):
    """Simulate ideal OCR of visible text only; never use latent/reference field values."""
    regions = []
    for key in FIELDS:
        visible = row["image_transcription"][key]
        if visible is not None:
            y = float(len(regions)*30)
            box = ((10., y), (400., y), (400., y+18), (10., y+18))
            regions.append(OCRRegion(len(regions), f"{LABELS[key]}: {visible}", 1., box, box, 0., "{}"))
    detector, recognizer, profile, variant = TRANSCRIPT_ID
    return OCRDocument(row["image_sha256"], profile, variant, detector, recognizer, tuple(regions), "{}", 0., 0., 0)


def bound_score(row, raw):
    """Check both inputs before allowing a score into calibration or testing."""
    digest = sha256(prepare_clip_text(description(row)).encode()).hexdigest()
    if raw.get("image_sha256") != row["image_sha256"] or raw["text_sha256"] != digest:
        raise ValueError("CLIP input binding mismatch")
    score = ClipScore(**{key: value for key, value in raw.items() if key != "image_sha256"})
    if type(score.cosine_similarity) not in (int, float) or not -1 <= score.cosine_similarity <= 1:
        raise ValueError("Invalid CLIP cosine")
    return score


def validate_captions(captions):
    caption_identity = (BLIP_MODEL_ID, BLIP_REVISION, DEFAULT_MAX_NEW_TOKENS)
    for image, raw in captions.items():
        caption = CaptionReport(**raw)
        if (caption.image_sha256 != image or not caption.caption.strip()
                or (caption.model_id, caption.revision, caption.max_new_tokens) != caption_identity
                or not 1 <= caption.generated_tokens <= caption.max_new_tokens):
            raise ValueError("Invalid or misbound BLIP caption")
    return caption_identity


def comparison_rows(rows, clip, blip, calibration):
    records, fusion_ms = [], []
    for row in rows:
        digest = row["image_sha256"]
        caption = CaptionReport(**blip["captions"][digest])
        raw_score = clip["scores"].get(row["id"])
        report = (ClipReport(*clip["identity"], digest, (bound_score(row, raw_score),), 0., 0., False, 0.)
                  if raw_score is not None else None)
        values = submission_values(row)
        submission = Submission({field: values[key] for key, field in FIELDS.items()}, description(row),
                                date_is_solar_hijri=True)
        start = perf_counter()
        full = decide(digest, submission, ocr=transcript_ocr(row), clip=report, blip=caption, calibration=calibration)
        fusion_ms.append((perf_counter()-start)*1000)
        score = full.clip_cosine
        exact_conflicts = tuple(category for category in full.conflict_categories if category != Conflict.MISSING_EVIDENCE)
        complete = all(field.status == ComparisonStatus.EQUAL for field in full.field_results)
        rules = INCONSISTENT if exact_conflicts else CONSISTENT if complete else UNCERTAIN
        proposal = clip_class(score, calibration.clip_concern_below, calibration.clip_support_at_or_above)
        hybrid = UNCERTAIN if rules == CONSISTENT and proposal != CONSISTENT else rules
        unresolved = any(field.status == ComparisonStatus.UNRESOLVED for field in full.field_results)
        exact_flags = exact_conflicts + ((Conflict.MISSING_EVIDENCE,) if unresolved else ())
        # D retains captions as descriptive evidence. No caption-derived confidence or vote is added.
        decisions = {"A": rules, "B": proposal, "C": hybrid, "D": rules, "E": full.classification}
        flags = {"A": exact_flags, "C": exact_flags, "D": exact_flags, "E": full.conflict_categories}
        # A true removal leaves the full profile's other gates intact. With no OCR,
        # the engine can still observe a contradiction entirely within the submission.
        no_ocr = decide(digest, submission, clip=report, blip=caption, calibration=calibration).classification
        # Keep coverage and CLIP's support gate, disable every exact comparison.
        no_checks = CONSISTENT if not unresolved and proposal == CONSISTENT else UNCERTAIN
        records.append(dict(row=row, score=score, decisions=decisions, flags=flags,
                            ablations={"without_ocr": no_ocr, "without_exact_checks": no_checks}))
    return records, stats(fusion_ms)


def stats(values):
    values = list(values)
    return {"n": len(values), "min": min(values), "median": median(values), "max": max(values)} if values else {"n": 0}


def separation(records):
    buckets, category_buckets = defaultdict(list), defaultdict(list)
    for entry in records:
        if entry["score"] is not None:
            row, score = entry["row"], entry["score"]
            buckets[row["expected_classification"]].append(score)
            category_buckets[row["category"]].append(score)
    correct, conflicts = buckets[CONSISTENT], buckets[INCONSISTENT]
    comparisons = [1 if a > b else .5 if a == b else 0 for a in correct for b in conflicts]
    control = {entry["row"]["group_id"]: entry for entry in records if entry["row"]["category"] == "fully_consistent"}
    paired = defaultdict(list)
    for entry in records:
        row = entry["row"]
        anchor = control[row["group_id"]]
        if (row["expected_classification"] == INCONSISTENT and row["image_sha256"] == anchor["row"]["image_sha256"]
                and entry["score"] is not None and anchor["score"] is not None):
            paired[row["category"]].append(anchor["score"]-entry["score"])
    return {"by_class": {label: stats(buckets[label]) for label in CLASSES},
            "by_category": {key: stats(values) for key, values in sorted(category_buckets.items())},
            "sorted_cosines_by_class": {label: sorted(buckets[label]) for label in CLASSES},
            "rank_auc_consistent_vs_inconsistent": ratio(sum(comparisons), len(comparisons)),
            "same_image_delta_consistent_minus_inconsistent": {
                key: stats(values) | {"strictly_positive": sum(v > 0 for v in values)}
                for key, values in sorted(paired.items())}}


def aggregate_methods(records):
    groups = sorted({entry["row"]["category"] for entry in records})
    truth = [entry["row"]["expected_classification"] for entry in records]
    results = {}
    for method, name in METHODS.items():
        per_category = {}
        for group in groups:
            portion = [entry for entry in records if entry["row"]["category"] == group]
            expected = portion[0]["row"]["expected_classification"]
            flag = CATEGORIES.get(group)
            counts = Counter(entry["decisions"][method] for entry in portion)
            per_category[group] = {"n": len(portion), "correct": counts[expected],
                                   "predicted": {key: counts[key] for key in CLASSES},
                                   "expected_flag": flag, "flag_count": (sum(flag in entry["flags"][method]
                                       for entry in portion) if flag is not None and method != "B" else None)}
        result = metrics(truth, [r["decisions"][method] for r in records])
        result.update(name=name, evidence="native_clip" if method == "B" else "reference_transcript_assisted",
                      per_category=per_category,
                      verdict_changes_vs_a=sum(r["decisions"][method] != r["decisions"]["A"] for r in records))
        results[method] = result
    return results


def ablation_metrics(records):
    truth = [record["row"]["expected_classification"] for record in records]
    full = [record["decisions"]["E"] for record in records]
    return {name: metrics(truth, predicted) | {"verdict_changes_vs_full": sum(a != b for a, b in zip(full, predicted, strict=True))}
            for name, predicted in {
                "without_blip": [r["decisions"]["C"] for r in records],
                "without_clip": [r["decisions"]["D"] for r in records],
                "without_ocr": [r["ablations"]["without_ocr"] for r in records],
                "without_exact_checks": [r["ablations"]["without_exact_checks"] for r in records],
            }.items()}


def caption_summary(rows, captions):
    unique = {row["image_sha256"]: row for row in rows}
    by_type = defaultdict(Counter)
    check = re.compile(r"\b(?:cheque|check)(?:s)?\b(?!\s+card)")
    financial = re.compile(r"\b(?:receipt|voucher|bank|invoice|financial|payment)(?:s)?\b")
    for digest, row in unique.items():
        text = captions[digest]["caption"].lower()
        counts = by_type[row["document_fields"]["document_type"]]
        counts.update({"images": 1, "cheque_word": bool(check.search(text)),
                       "other_financial_word": bool(financial.search(text)),
                       "check_card_phrase": "check card" in text,
                       "dictionary_word": bool(re.search(r"\bdictionary\b", text)),
                       "token_limit": captions[digest]["hit_token_limit"]})
    return {kind: dict(counts) for kind, counts in sorted(by_type.items(), key=lambda item: str(item[0]))}


def resources(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def evaluate(root, clip, blip, host, engine_version):
    seed, digest, groups = load_dataset(root)
    for name, result in (("clip", clip), ("blip", blip)):
        if (result["stage"], result["seed"], result["dataset_sha256"]) != (name, seed, digest):
            raise ValueError("Inference result does not match the dataset/stage")
    if set(clip["scores"]) & set(clip["input_errors"]) or (set(clip["scores"]) | set(clip["input_errors"])) != {
        row["id"] for split in ("validation", "test") for row in groups[split]
    } or set(blip["captions"]) != {row["image_sha256"] for row in groups["test"]}:
        raise ValueError("Incomplete or unexpected inference coverage")
    if tuple(clip["identity"]) != CLIP_IDENTITY or clip["software"] != blip["software"]:
        raise ValueError("Unexpected CLIP checkpoint or mixed inference environments")
    for row in groups["validation"]:
        if row["id"] in clip["scores"]:
            bound_score(row, clip["scores"][row["id"]])
    caption_identity = validate_captions(blip["captions"])
    qualification = fit_clip(groups["validation"], clip["scores"])
    policy = Calibration("stage13-transcript-diagnostic-v1", "synthetic Stage 13 validation only", TRANSCRIPT_ID,
                         CLIP_IDENTITY, caption_identity,
                         .80, qualification["low"], qualification["high"])
    test = groups["test"]
    records, fusion_ms = comparison_rows(test, clip, blip, policy)
    unique = {row["image_sha256"]: row for row in test}
    preprocess_ms = stats(preprocess_document(image_bytes(root, row)).timing.total_ms for row in unique.values())
    info = resources("/proc/cpuinfo") or ""
    flags = next((line.split(":", 1)[1].split() for line in info.splitlines() if line.startswith("flags")), [])
    probe = probe_paddle_cpu()
    if probe.status == "ready":
        raise RuntimeError("Native OCR is ready; this target-specific protocol requires a new native OCR cohort runner")
    return {
        "protocol": "stage13-synthetic-v1", "classes": CLASSES, "manifest_sha256": digest, "seed": seed,
        "splits": {key: {"pairs": len(rows), "families": len({r['group_id'] for r in rows}),
                         "images": len({r['image_sha256'] for r in rows})} for key, rows in groups.items()},
        "environment": {"host_os": host, "docker_server": engine_version, "kernel": platform.release(),
                        "container_os": platform.freedesktop_os_release()["PRETTY_NAME"], "python": platform.python_version(),
                        "cpu_model": next((line.split(":",1)[1].strip() for line in info.splitlines() if line.startswith("model name")), None),
                        "cpu_flags": {key: key in flags for key in ("avx", "avx2", "fma")},
                        "cpu_quota": resources("/sys/fs/cgroup/cpu.max"), "memory_limit_bytes": resources("/sys/fs/cgroup/memory.max"),
                        "model_cpu_threads": 2, **clip["software"]},
        "native": {"A": "blocked", "B": "measured", "C": "blocked", "D": "blocked", "E": "blocked",
                   "ocr_probe": asdict(probe), "cer": None, "wer": None, "ocr_latency_ms": None,
                   "ocr_peak_rss_kib": None, "end_to_end_latency_ms": None, "end_to_end_peak_rss_kib": None},
        "threshold_selection": qualification, "diagnostic_policy": asdict(policy),
        "test_methods": aggregate_methods(records), "ablations": ablation_metrics(records),
        "clip_separation": separation(records),
        "clip_input_failures": {split: sum(row["id"] in clip["input_errors"] for row in groups[split]) for split in ("validation", "test")},
        "blip_lexical_audit": caption_summary(test, blip["captions"]),
        "performance": {
            "preprocessing_test_unique_total_ms": preprocess_ms, "fusion_transcript_and_rules_ms": fusion_ms,
            "clip_test_unique_group_work_ms_excludes_model_load": stats(clip["timings_by_image"][key]["total_ms"] -
                                                                       clip["timings_by_image"][key]["load_ms"] for key in unique
                                                                       if key in clip["timings_by_image"]),
            "clip_cold_load_ms": sum(r["load_ms"] for r in clip["timings_by_image"].values()),
            "clip_validation_and_test_elapsed_ms": clip["elapsed_ms"], "clip_peak_rss_kib": clip["peak_rss_kib"],
            "blip_test_generation_ms": stats(r["inference_ms"] for r in blip["captions"].values()),
            "blip_cold_load_ms": sum(r["load_ms"] for r in blip["captions"].values()),
            "blip_test_elapsed_ms": blip["elapsed_ms"], "blip_peak_rss_kib": blip["peak_rss_kib"],
            "summary_worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss},
    }


def write_outputs(root, result):
    root.mkdir(parents=True, exist_ok=True)
    (root / "evaluation_results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    with (root / "comparative_metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("approach", "evidence", "native_status", "n", "accuracy", "macro_f1", "uncertain_rate",
                         "inconsistent_precision", "inconsistent_recall", "inconsistent_f1", "inconsistent_fpr", "inconsistent_fnr"))
        for key, row in result["test_methods"].items():
            writer.writerow((key, row["evidence"], result["native"][key], row["n"], row["accuracy"], row["macro_f1"],
                             row["uncertain_rate"], *(row["per_class"][INCONSISTENT][metric] for metric in
                                 ("precision", "recall", "f1", "false_positive_rate", "false_negative_rate"))))
    plot_matrix(root / "confusion_matrix.png", result["test_methods"])
    plot_similarity(root / "clip_similarity.png", result["clip_separation"], result["threshold_selection"])


def plot_matrix(path, methods):
    image = Image.new("RGB", (1010, 1170), "#ffffff")
    draw = ImageDraw.Draw(image)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    fonts = {size: ImageFont.truetype(font_path, size) for size in (15, 17, 19, 21, 24, 32)}

    def text(x, y, value, size=19, fill="#182537", anchor=None):
        draw.text((x, y), value, font=fonts[size], fill=fill, anchor=anchor)

    text(32, 24, "ChequeGuard · held-out decisions", 32)
    text(32, 71, f"{methods['B']['n']} synthetic image–registration pairs per panel. Cell values are counts.", 19)
    text(32, 102, "B uses real CLIP. A, C, D and E use reference transcripts in place of OCR.", 19)
    order = ("B", "A", "C", "D", "E")
    labels = ("Consistent", "Inconsistent", "Uncertain")
    scale = max(cell for row in methods.values() for line in row["confusion_matrix"] for cell in line) or 1
    for index, key in enumerate(order):
        x, y = 33+(index % 2)*493, 152+(index//2)*334
        text(x, y, key+"  "+methods[key]["name"], 24)
        text(x, y+33, "Measured CLIP" if key == "B" else "Transcript-assisted diagnostic", 17, "#465974")
        text(x+279, y+68, "Predicted", 19, anchor="mm")
        for j, label in enumerate(labels):
            text(x+180+100*j, y+94, label, 15, anchor="mm")
        text(x, y+101, "Actual", 17, "#465974")
        for i, row in enumerate(methods[key]["confusion_matrix"]):
            text(x, y+139+61*i, labels[i], 17)
            for j, count in enumerate(row):
                fraction = count/scale  # one shared color scale across all panels
                color = tuple(int(a+(b-a)*fraction) for a,b in zip((240,247,251),(24,75,128),strict=True))
                left, top = x+131+100*j, y+111+61*i
                draw.rectangle((left, top, left+97, top+58), fill=color)
                text(left+48, top+29, str(count), 21, "#ffffff" if fraction > .58 else "#182537", "mm")
    image.save(path)


def plot_similarity(path, separation_stats, thresholds):
    image = Image.new("RGB", (1120, 545), "#ffffff")
    draw = ImageDraw.Draw(image)
    fonts = {size: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
             for size in (17, 19, 31)}

    def text(x, y, value, size=19, fill="#182537", anchor=None):
        draw.text((x, y), value, font=fonts[size], fill=fill, anchor=anchor)

    text(32, 25, "CLIP cosine by expected test label", 31)
    text(32, 75, "Each dot is one held-out registration; scores share source images within families.", 19)
    buckets = separation_stats["sorted_cosines_by_class"]
    gates = (thresholds["low"], thresholds["high"])
    values = [*gates, *(score for group in buckets.values() for score in group)]
    lo, hi = min(values) - .003, max(values) + .003

    def x(score):
        return 181 + (score-lo)/(hi-lo) * 881

    for y, label in zip((185, 285, 385), CLASSES, strict=True):
        draw.line((181, y, 1062, y), fill="#d5e0e9")
        scores = buckets[label]
        text(32, y-18, label.capitalize(), 19)
        text(32, y+5, f"n = {len(scores)}", 17, "#465974")
        for i, score in enumerate(scores):
            xp, yp = x(score), y+(((i*5) % 17)-8)*3
            draw.ellipse((xp-3.5, yp-3.5, xp+3.5, yp+3.5), fill="#235e92")
    for gate, y, name in zip(gates, (122, 147), ("Lower", "Upper"), strict=True):
        xp = x(gate)
        for y0 in range(y+13, 420, 10):
            draw.line((xp, y0, xp, min(y0+5, 420)), fill="#9a4c26", width=2)
        draw.text((x(min(gates))-19, y), f"{name} gate {gate:.4f}", font=fonts[17], fill="#813e21", anchor="rm")
    draw.line((181, 435, 1062, 435), fill="#465974")
    for j in range(7):
        score = lo + (hi-lo)*j/6
        xp = x(score)
        draw.line((xp, 435, xp, 441), fill="#465974")
        text(xp, 459, f"{score:.3f}", 17, anchor="mm")
    text(620, 502, "Cosine similarity (unitless)", 19, anchor="mm")
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("clip_results", type=Path)
    parser.add_argument("blip_results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--host-os", required=True)
    parser.add_argument("--docker-server", required=True)
    args = parser.parse_args()
    result = evaluate(args.dataset, json.loads(args.clip_results.read_text()), json.loads(args.blip_results.read_text()),
                      args.host_os, args.docker_server)
    write_outputs(args.output, result)


if __name__ == "__main__":
    main()
