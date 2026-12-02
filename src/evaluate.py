"""Measure the frozen model on test and save every prediction."""

import csv
import hashlib
from pathlib import Path

from src.app import annotate
from src.dataset import samples
from src.model import MODEL, load_model, predict


def evaluate():
    model = load_model()
    tp = tn = fp = fn = exact_counts = exact_maps = total_error = trays = 0
    errors = Path("runs/test-errors")
    errors.mkdir(parents=True, exist_ok=True)
    with Path("docs/test-predictions.csv").open("w", encoding="utf-8", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(("path", "truth", "prediction", "true_count", "predicted_count", "scores_by_slot"))
        for path, image, truth in samples("test"):
            labels, scores = predict(image, model)
            true_count, predicted_count = sum(truth), sum(labels)
            exact_counts += true_count == predicted_count
            exact_maps += truth == labels
            total_error += abs(true_count - predicted_count)
            trays += 1
            tp += sum(p and y for p, y in zip(labels, truth))
            tn += sum(not p and not y for p, y in zip(labels, truth))
            fp += sum(p and not y for p, y in zip(labels, truth))
            fn += sum(y and not p for p, y in zip(labels, truth))
            writer.writerow((path, "".join(map(str, truth)), "".join(map(str, labels)),
                             true_count, predicted_count, " ".join(f"{score:.6f}" for score in scores)))
            if truth != labels:
                annotate(image, labels, scores, target=true_count, truth=truth).save(errors / Path(path).name)

    slots = tp + tn + fp + fn
    summary = "\n".join((
        f"checkpoint_sha256={hashlib.sha256(MODEL.read_bytes()).hexdigest()}",
        f"epoch={model['epoch']} threshold={model['threshold']:.2f}",
        f"trays={trays} slots={slots}",
        f"exact_count_accuracy={exact_counts / trays:.6f} ({exact_counts}/{trays})",
        f"exact_slot_map_accuracy={exact_maps / trays:.6f} ({exact_maps}/{trays})",
        f"count_mae={total_error / trays:.6f}",
        f"slot_accuracy={(tp + tn) / slots:.6f}",
        f"slot_precision={tp / (tp + fp):.6f}",
        f"slot_recall={tp / (tp + fn):.6f}",
        f"tp={tp} tn={tn} fp={fp} fn={fn}",
    ))
    Path("docs/test-metrics.txt").write_text(summary + "\n", encoding="utf-8", newline="\n")
    print(summary)


if __name__ == "__main__":
    evaluate()
