import numpy as np


def max_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    # P >= the returned value is YES; cuts only where the probability changes, so tied rows fall on one side
    if labels.all() or not labels.any():
        raise ValueError(f"only {'YES' if labels.all() else 'NO'} labels; no threshold can be fitted")
    order = np.argsort(-probabilities, kind="stable")
    sorted_probabilities, sorted_labels = probabilities[order], labels[order].astype(int)
    true_positives, false_positives = np.cumsum(sorted_labels), np.cumsum(1 - sorted_labels)
    f1 = 2 * true_positives / (true_positives + false_positives + sorted_labels.sum())
    cuts = np.flatnonzero(np.append(sorted_probabilities[1:] != sorted_probabilities[:-1], True))
    return float(sorted_probabilities[cuts[np.argmax(f1[cuts])]])


def binary_metrics(labels: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    true_positives = int((labels & predicted).sum())
    precision = true_positives / max(int(predicted.sum()), 1)
    recall = true_positives / max(int(labels.sum()), 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"n": len(labels), "prevalence": float(labels.mean()), "accuracy": float((labels == predicted).mean()), "precision": precision, "recall": recall, "f1": f1}
