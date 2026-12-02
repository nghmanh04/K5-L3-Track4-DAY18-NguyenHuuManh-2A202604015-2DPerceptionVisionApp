"""Verify dataset provenance and export labeled contact sheets for visual review."""

import csv
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw

from src.dataset import CENTERS, DATASET, FRAMES_PER_SOURCE, SOURCES, samples


def audit():
    source_splits = {source: split for source, split, *_ in SOURCES}
    with ZipFile(DATASET) as archive:
        rows = list(csv.DictReader(archive.read("manifest.csv").decode().splitlines()))
        paths = {row["path"] for row in rows}
        digests = {row["sha256"] for row in rows}
        if len(rows) != len(digests) or len(rows) != len(paths):
            raise ValueError("Duplicate image name or image content")
        if paths | {"manifest.csv"} != set(archive.namelist()):
            raise ValueError("Images and manifest do not match")
        for row in rows:
            if source_splits[row["source"]] != row["split"] or not row["path"].startswith(row["split"] + "/"):
                raise ValueError(f"Wrong split for {row['path']}")
            if len(row["labels"]) != len(CENTERS) or set(row["labels"]) - {"0", "1"}:
                raise ValueError(f"Malformed labels for {row['path']}")
    destination = Path("runs/audit")
    destination.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        batch = {}
        for path, image, labels in samples(split):
            source = Path(path).stem.rsplit("-", 1)[0]
            batch.setdefault(source, []).append((path, image, labels))
        if set(batch) != {source for source, part in source_splits.items() if part == split}:
            raise ValueError(f"Unexpected source list for {split}")
        for source, frames in batch.items():
            if len(frames) != FRAMES_PER_SOURCE:
                raise ValueError(f"Wrong frame count for {source}")
            sheet = Image.new("RGB", (6 * 132, 4 * 148), "#111e2a")
            draw = ImageDraw.Draw(sheet)
            for index, (path, image, labels) in enumerate(frames):
                x = index % 6 * 132 + 6
                y = index // 6 * 148 + 6
                sheet.paste(image.resize((120, 120)), (x, y))
                draw.text((x, y + 122), Path(path).stem, fill="white")
                for (cx, cy), occupied in zip(CENTERS, labels):
                    px, py = x + cx // 2, y + cy // 2
                    draw.rectangle((px - 13, py - 13, px + 13, py + 13),
                                   outline="#78ebbc" if occupied else "#ff9e6b")
            sheet.save(destination / f"{source}.png")
        print(f"{split}: {sum(map(len, batch.values()))} images / {len(batch)} sources")
    print(f"{len(rows)} unique image hashes; contact sheets in {destination}")


if __name__ == "__main__":
    audit()
