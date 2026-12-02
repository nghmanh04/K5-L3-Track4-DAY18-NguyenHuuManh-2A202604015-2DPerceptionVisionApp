"""Features and inference for the per-slot logistic regression model."""

import json
import math
from pathlib import Path
from statistics import median

from src.dataset import CENTERS, SIZE

MODEL = Path("models/final.json")
CORE = tuple((x, y) for y in range(-21, 22, 2) for x in range(-21, 22, 2) if x*x + y*y <= 22**2)
RING = tuple((x, y) for y in range(-24, 25, 3) for x in range(-24, 25, 3) if 20**2 <= x*x + y*y <= 24**2)


def features(image):
    if image.size != (SIZE, SIZE):
        raise ValueError(f"Expected a rectified {SIZE}×{SIZE} tray image")
    pixels = image.convert("L").load()
    result = []
    for x, y in CENTERS:
        background = median(pixels[x + dx, y + dy] for dx, dy in RING)
        values = sorted(pixels[x + dx, y + dy] - background for dx, dy in CORE)
        gradients = sorted(abs(pixels[x + dx + 1, y + dy] - pixels[x + dx - 1, y + dy])
                           + abs(pixels[x + dx, y + dy + 1] - pixels[x + dx, y + dy - 1])
                           for dx, dy in CORE)
        count = len(values)
        result.append((
            sum(value > 8 for value in values) / count,
            sum(value < -8 for value in values) / count,
            values[int(0.90 * count)],
            values[int(0.10 * count)],
            sum(gradients) / count,
            gradients[int(0.90 * count)],
        ))
    return result


def probability(row, weights):
    score = weights[0] + sum(value * weight for value, weight in zip(row, weights[1:]))
    return 1 / (1 + math.exp(-max(-60, min(60, score))))


def transform(row, means, scales):
    return tuple((value - mean) / scale for value, mean, scale in zip(row, means, scales))


def load_model(path=MODEL):
    return json.loads(path.read_text(encoding="utf-8"))


def predict(image, model):
    scores = [probability(transform(row, model["means"], model["scales"]), model["weights"])
              for row in features(image)]
    return tuple(int(score >= model["threshold"]) for score in scores), scores
