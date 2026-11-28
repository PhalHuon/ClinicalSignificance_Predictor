import numpy as np
from sklearn.metrics import roc_auc_score

def compute_metrics(labels, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    true_positive = np.sum((predictions == 1) & (labels == 1))
    true_negative = np.sum((predictions == 0) & (labels == 0))
    false_positive = np.sum((predictions == 1) & (labels == 0))
    false_negative = np.sum((predictions == 0) & (labels == 1))

    accuracy = (true_positive + true_negative) / len(labels)
    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / (true_positive + false_negative)
    f1 = 2 * precision * recall / (precision + recall)
    auc = roc_auc_score(labels, probabilities)

    return {
        "TP": true_positive,
        "TN": true_negative,
        "FP": false_positive,
        "FN": false_negative,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc,
    }