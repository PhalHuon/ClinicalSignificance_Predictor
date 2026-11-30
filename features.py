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

def encode_window(df, half_width=10):
    window_length = 2 * half_width + 1
    num_rows = len(df)
    X = np.zeros((num_rows, 42, window_length), dtype=np.float32)

    sequences = df['sequence'].to_numpy()
    positions = df['position'].to_numpy()
    new_idx = df['new_aa'].map(amino_acid).to_numpy()
    relative_positions = (df['position'] / df['sequence'].str.len()).to_numpy()

    for row in range(num_rows):
        sequence = sequences[row]
        center = positions[row] - 1

        for offset in range(window_length):
            sequence_index = center - half_width + offset
            if sequence_index < 0 or sequence_index >= len(sequence):
                X[row, 20, offset] = 1
            elif sequence[sequence_index] in amino_acid:
                X[row, amino_acid[sequence[sequence_index]], offset] = 1

        X[row, 21 + new_idx[row], half_width] = 1
        X[row, 41, :] = relative_positions[row]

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