"""Generate the labeled TrayCheck dataset, with one split per rendering setup."""

import csv
import hashlib
import io
import random
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from PIL import Image, ImageDraw, ImageFilter

DATASET = Path("dataset/trays.zip")
SIZE = 240
SPACING = 70
CENTERS = tuple((50 + SPACING * col, 50 + SPACING * row) for row in range(3) for col in range(3))
FRAMES_PER_SOURCE = 24

# Source, split, panel shade, recess shade, light angle proxy, blur radii.
SOURCES = (
    ("slate", "train", 96, 66, -8, 0.35),
    ("stone", "train", 169, 138, 7, 0.55),
    ("graphite", "train", 77, 57, 3, 0.75),
    ("silver", "train", 184, 160, -6, 0.85),
    ("steel", "train", 122, 93, 9, 0.50),
    ("ash", "train", 146, 119, -4, 0.65),
    ("cement", "val", 158, 134, -9, 0.90),
    ("pewter", "val", 107, 81, 6, 0.40),
    ("dust", "test", 136, 107, 11, 0.70),
    ("mist", "test", 179, 148, -12, 1.35),
    ("charcoal", "test", 85, 61, 4, 0.60),
)


def render(rng, panel, recess, slope, blur, labels):
    image = Image.new("L", (SIZE, SIZE))
    draw = ImageDraw.Draw(image)
    for x in range(SIZE):
        draw.line((x, 0, x, SIZE), fill=round(panel + slope * (x / 120 - 1)))
    draw.rounded_rectangle((10, 10, 230, 230), 12, outline=panel + 27, width=3)
    for (x, y), occupied in zip(CENTERS, labels):
        shade = round(recess + slope * (x / 120 - 1)) + rng.randint(-8, 8)
        draw.rounded_rectangle((x - 27, y - 27, x + 27, y + 27), 9, fill=shade, outline=shade - 16, width=2)
        draw.arc((x - 25, y - 25, x + 25, y + 25), 0, 180, fill=shade + 12, width=2)
        if rng.random() < 0.16:
            dx, dy = rng.randint(-13, 13), rng.randint(-13, 13)
            draw.line((x + dx - 5, y + dy + 3, x + dx + 5, y + dy - 3), fill=shade + rng.randint(10, 38), width=2)
        if occupied:
            cx, cy = x + rng.randint(-12, 12), y + rng.randint(-12, 12)
            radius = rng.randint(7, 15)
            # Darkened pieces model tarnish or weak illumination.
            highlight = rng.randint(4, 16) if rng.random() < 0.09 else rng.randint(27, 73)
            draw.ellipse((cx - radius + 2, cy - radius + 3, cx + radius + 2, cy + radius + 3), fill=shade - 14)
            draw.regular_polygon((cx, cy, radius), 6, rotation=rng.randrange(60), fill=min(255, shade + highlight))
            draw.arc((cx - radius + 2, cy - radius + 2, cx + radius - 2, cy + radius - 2), 190, 285, fill=min(255, shade + highlight + 18), width=2)
            hole = max(3, radius // 3)
            draw.ellipse((cx - hole, cy - hole, cx + hole, cy + hole), fill=shade - rng.randint(4, 17))
    seed = rng.randrange(2**32)
    noise = random.Random(seed).randbytes(SIZE * SIZE)
    pixels = bytes(max(0, min(255, value + grain // 24 - 5)) for value, grain in zip(image.tobytes(), noise))
    return Image.frombytes("L", image.size, pixels).filter(ImageFilter.GaussianBlur(blur))


def generate():
    DATASET.parent.mkdir(exist_ok=True)
    manifest = io.StringIO(newline="")
    writer = csv.writer(manifest, lineterminator="\n")
    writer.writerow(("path", "source", "split", "labels", "sha256"))
    with ZipFile(DATASET, "w") as archive:
        for index, (source, split, panel, recess, slope, blur) in enumerate(SOURCES):
            rng = random.Random(202604015 + 1009 * index)
            for frame in range(FRAMES_PER_SOURCE):
                labels = [0] * len(CENTERS)
                for slot in rng.sample(range(len(CENTERS)), frame % 10):
                    labels[slot] = 1
                buffer = io.BytesIO()
                render(rng, panel, recess, slope, blur, labels).save(buffer, format="PNG")
                data = buffer.getvalue()
                path = f"{split}/{source}-{frame:02}.png"
                archive.writestr(ZipInfo(path), data, compress_type=ZIP_STORED)
                writer.writerow((path, source, split, "".join(map(str, labels)), hashlib.sha256(data).hexdigest()))
        archive.writestr("manifest.csv", manifest.getvalue())
    print(f"{DATASET}: {len(SOURCES) * FRAMES_PER_SOURCE} images")


def samples(split, path=DATASET):
    with ZipFile(path) as archive:
        rows = list(csv.DictReader(archive.read("manifest.csv").decode().splitlines()))
        for row in rows:
            if row["split"] != split:
                continue
            data = archive.read(row["path"])
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Image checksum differs: {row['path']}")
            with Image.open(io.BytesIO(data)) as image:
                yield row["path"], image.convert("L"), tuple(map(int, row["labels"]))


if __name__ == "__main__":
    generate()
