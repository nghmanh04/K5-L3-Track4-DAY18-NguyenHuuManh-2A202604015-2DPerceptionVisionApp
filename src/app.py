"""Count occupied slots and decide whether a rectified tray can be dispatched."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.dataset import CENTERS, SIZE
from src.model import load_model, predict


def decision(count, target):
    if count < target:
        return "ADD", f"Predicted short by {target - count}"
    if count > target:
        return "REMOVE", f"Predicted excess of {count - target}"
    return "READY", "Predicted count matches target"


def annotate(image, labels, scores, target, truth=None):
    canvas = Image.new("RGB", (740, 580), "#111e2a")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=34)
    body = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=14)
    scale = 2
    left, top = 20, 78
    draw.text((20, 17), "TrayCheck", font=title, fill="#f3f7fb")
    canvas.paste(image.convert("RGB").resize((SIZE * scale,) * 2), (left, top))
    for index, ((x, y), label, score) in enumerate(zip(CENTERS, labels, scores)):
        cx, cy = left + scale * x, top + scale * y
        wrong = truth is not None and label != truth[index]
        color = "#ff9e6b" if wrong else ("#78ebbc" if label else "#dce7ef")
        draw.rounded_rectangle((cx - 52, cy - 52, cx + 52, cy + 52), radius=14, outline=color, width=3)
        draw.rounded_rectangle((cx - 51, cy + 26, cx + 51, cy + 51), 5, fill="#111e2a")
        draw.text((cx, cy + 38), f"{index + 1}  {'IN' if label else 'OUT'}  {score:.4f}",
                  font=small, fill=color, anchor="mm")
    count = sum(labels)
    action, message = decision(count, target)
    draw.text((520, 101), "Occupied slots", font=body, fill="#dce7ef")
    draw.text((520, 134), f"{count} / 9", font=title, fill="#f3f7fb")
    draw.text((520, 207), f"Target   {target}", font=body, fill="#dce7ef")
    draw.text((520, 254), action, font=title, fill="#78ebbc" if action == "READY" else "#ffcd82")
    draw.text((520, 306), message, font=small, fill="#f3f7fb")
    if truth is not None:
        draw.text((520, 374), f"True count   {sum(truth)}", font=body, fill="#ff9e6b")
        draw.text((520, 414), "Orange outlines mark errors.", font=small, fill="#ff9e6b")
    draw.text((520, 512), "IN = occupied", font=small, fill="#78ebbc")
    draw.text((520, 534), "OUT = empty", font=small, fill="#dce7ef")
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="rectified 240×240 tray image")
    parser.add_argument("--target", type=int, choices=range(10), required=True, help="required number of occupied slots")
    parser.add_argument("--output", type=Path, default=Path("runs/tray-result.png"))
    args = parser.parse_args()
    try:
        with Image.open(args.image) as source:
            image = source.convert("L")
        labels, scores = predict(image, load_model())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        annotate(image, labels, scores, args.target).save(args.output)
    except (ValueError, OSError) as error:
        parser.exit(2, f"TrayCheck: {error}\n")
    count = sum(labels)
    action, message = decision(count, args.target)
    print(f"{action} | occupied={count}/9 | target={args.target} | {message}")
    print(args.output)


if __name__ == "__main__":
    main()
