import numpy as np
from sklearn.metrics import roc_auc_score

amino_acid = {}
amino_acid_letters = "ACDEFGHIKLMNPQRSTVWY"

for index, letter in enumerate(amino_acid_letters):
    amino_acid[letter] = index

def encode(df):
    num_rows = len(df)
    row_numbers = np.arange(num_rows)
    X = np.zeros((num_rows, 41), dtype=np.float32)

    old_idx = df['old_aa'].map(amino_acid).to_numpy()
    X[row_numbers, old_idx] = 1

    new_idx = df['new_aa'].map(amino_acid).to_numpy()
    X[row_numbers, new_idx + 20] = 1

    X[:, 40] = (df['position'] / df['sequence'].str.len()).to_numpy()

    y = df['label'].to_numpy(dtype=np.float32)
    return X, y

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