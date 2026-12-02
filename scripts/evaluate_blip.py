"""Run the Stage 11 image-only caption probe and emit human-reviewable JSON."""

import argparse
import io
import json
from dataclasses import asdict
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median

from PIL import Image, ImageDraw

from chequeguard.multimodal.blip_captioner import BlipCaptioner


def control_images() -> list[tuple[str, bytes]]:
    """Fixed non-financial drawings. No external images or network are needed."""
    result = []
    for name in ("mountain_landscape", "geometry_worksheet", "plate_of_fruit", "traffic_light"):
        image = Image.new("RGB", (480, 384), "#ffffff")
        draw = ImageDraw.Draw(image)
        if name == "mountain_landscape":
            draw.rectangle((0, 0, 479, 383), fill="#87c7ed")
            draw.ellipse((355, 38, 424, 107), fill="#ffd257")
            draw.polygon(((0, 336), (134, 83), (279, 336)), fill="#52617c")
            draw.polygon(((158, 336), (327, 137), (479, 336)), fill="#687b91")
            draw.polygon(((95, 155), (134, 83), (174, 155)), fill="#f2f4f3")
            draw.rectangle((0, 318, 479, 383), fill="#3d7852")
        elif name == "geometry_worksheet":
            draw.rectangle((42, 18, 437, 365), fill="#fffdf5", outline="#305080", width=3)
            draw.text((108, 48), "GEOMETRY PRACTICE", fill="#223044", font_size=23)
            draw.polygon(((98, 233), (178, 127), (228, 233)), outline="#295ca4", width=6)
            draw.ellipse((267, 137, 369, 239), outline="#306352", width=6)
            for y in (270, 291, 312):
                draw.line((93, y, 398, y), fill="#606770", width=2)
        elif name == "plate_of_fruit":
            draw.rectangle((0, 0, 479, 383), fill="#c79162")
            draw.ellipse((65, 36, 415, 346), fill="#f8f6df", outline="#27394f", width=5)
            draw.ellipse((90, 62, 390, 320), outline="#9cb4ad", width=4)
            for x, y, color in ((153, 111, "#c22a31"), (231, 137, "#e98e16"), (166, 190, "#8abf43")):
                draw.ellipse((x, y, x + 84, y + 84), fill=color)
                draw.line((x + 42, y + 15, x + 51, y - 10), fill="#4c4828", width=5)
        else:
            draw.rectangle((0, 0, 479, 383), fill="#a9c5d5")
            draw.rectangle((220, 273, 260, 383), fill="#343738")
            draw.rounded_rectangle((174, 30, 306, 291), radius=20, fill="#292929")
            for y, color in ((48, "#e93227"), (126, "#f6c344"), (204, "#41ad68")):
                draw.ellipse((207, y, 273, y + 66), fill=color)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        result.append((name, buffer.getvalue()))
    return result


def evaluate(dataset: Path, captioner: BlipCaptioner) -> dict:
    manifest_bytes = (dataset / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    rows = sorted((row for row in manifest["samples"] if row["split"] == "test"
                   and row["category"] == "fully_consistent"), key=lambda row: row["group_id"])
    if len(rows) != 8 or len({row["image_sha256"] for row in rows}) != 8:
        raise ValueError("Expected eight distinct held-out source images")
    entries = []
    for row in rows:
        report = captioner.caption((dataset / row["image_path"]).read_bytes())
        if report.image_sha256 != row["image_sha256"]:
            raise ValueError("Image bytes do not match the manifest")
        entries.append({"item": row["group_id"], "reference": row["document_fields"]["document_type"], **asdict(report)})
    for name, image in control_images():
        entries.append({"item": name, "reference": "nonfinancial", **asdict(captioner.caption(image))})
    inference = [entry["inference_ms"] for entry in entries]
    return {
        "cold_load_ms": entries[0]["load_ms"],
        "inference_ms": {"min": min(inference), "median": median(inference), "max": max(inference)},
        "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
        "observations": entries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="generated dataset directory containing manifest.json")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, BlipCaptioner()), indent=2))


if __name__ == "__main__":
    main()
