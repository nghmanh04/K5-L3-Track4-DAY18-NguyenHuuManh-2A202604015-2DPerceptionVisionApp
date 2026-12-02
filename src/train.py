"""Fit on train and freeze the epoch and operating threshold on val."""

import csv
import json
import math
from statistics import fmean, pstdev

from src.dataset import samples
from src.model import MODEL, features, probability, transform

EPOCHS = 100
LEARNING_RATE = 0.15
L2 = 0.01
THRESHOLDS = tuple(i / 20 for i in range(2, 19))


def load_split(split):
    return [(features(image), labels) for _, image, labels in samples(split)]


def log_loss(scores, labels):
    return -fmean(math.log(max(1e-12, score if label else 1 - score))
                  for score, label in zip(scores, labels))


def threshold_metrics(scores_by_tray, labels_by_tray, threshold):
    false_positives = false_negatives = exact_maps = exact_counts = 0
    for scores, labels in zip(scores_by_tray, labels_by_tray):
        predictions = tuple(int(score >= threshold) for score in scores)
        false_positives += sum(p and not y for p, y in zip(predictions, labels))
        false_negatives += sum(y and not p for p, y in zip(predictions, labels))
        exact_maps += predictions == labels
        exact_counts += sum(predictions) == sum(labels)
    return 2 * false_positives + false_negatives, false_positives, false_negatives, exact_maps, exact_counts


def train():
    train_data = load_split("train")
    val_data = load_split("val")
    train_features = [row for rows, _ in train_data for row in rows]
    columns = tuple(zip(*train_features))
    means = [fmean(column) for column in columns]
    scales = [pstdev(column) or 1 for column in columns]
    train_rows = [(1, *transform(row, means, scales)) for row in train_features]
    train_labels = [label for _, labels in train_data for label in labels]
    val_rows = [[transform(row, means, scales) for row in rows] for rows, _ in val_data]
    val_labels = [labels for _, labels in val_data]
    flat_val_labels = [label for labels in val_labels for label in labels]

    weights = [0.0] * len(train_rows[0])
    best_loss = float("inf")
    with open("docs/train-log.csv", "w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(("epoch", "train_log_loss", "val_log_loss"))
        for epoch in range(1, EPOCHS + 1):
            gradient = [0.0] * len(weights)
            for row, label in zip(train_rows, train_labels):
                residual = probability(row[1:], weights) - label
                for i, value in enumerate(row):
                    gradient[i] += residual * value
            weights = [
                weight - LEARNING_RATE * (derivative / len(train_rows) + (L2 * weight if i else 0))
                for i, (weight, derivative) in enumerate(zip(weights, gradient))
            ]
            train_loss = log_loss((probability(row[1:], weights) for row in train_rows), train_labels)
            val_scores = [[probability(row, weights) for row in rows] for rows in val_rows]
            val_loss = log_loss((score for scores in val_scores for score in scores), flat_val_labels)
            writer.writerow((epoch, f"{train_loss:.9f}", f"{val_loss:.9f}"))
            if val_loss < best_loss:
                best_loss, best_epoch, best_weights, best_scores = val_loss, epoch, weights, val_scores

    with open("docs/val-thresholds.csv", "w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(("threshold", "cost", "false_positives", "false_negatives", "exact_maps", "exact_counts"))
        results = []
        for threshold in THRESHOLDS:
            cost, fp, fn, maps, counts = threshold_metrics(best_scores, val_labels, threshold)
            writer.writerow((threshold, cost, fp, fn, maps, counts))
            results.append((cost, -maps, abs(threshold - 0.5), threshold))
    threshold = min(results)[-1]
    model = {"epoch": best_epoch, "means": means, "scales": scales, "weights": best_weights,
             "threshold": threshold}
    MODEL.parent.mkdir(exist_ok=True)
    MODEL.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Frozen epoch {best_epoch}, val log loss {best_loss:.4f}, threshold {threshold:.2f}")


if __name__ == "__main__":
    train()
