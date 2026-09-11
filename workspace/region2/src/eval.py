"""
Evaluation metrics for railway maintenance detection.

Paper (Alisjahbana 2024, Sec 5.1):
  - Binary classification: Accuracy
  - Multi-label: Exact Match Ratio, Hamming Loss
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
)


# ── Binary classification metrics ──────────────────────────────────────────

def evaluate_binary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> Dict:
    """
    Compute binary classification metrics (paper Table 1-3).

    Returns: accuracy, precision, recall, f1, auc, confusion_matrix.
    """
    metrics = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
    }

    if y_proba is not None:
        try:
            metrics['auc'] = float(roc_auc_score(y_true, y_proba[:, 1]))
        except (ValueError, IndexError):
            metrics['auc'] = float(roc_auc_score(y_true, y_proba))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics['confusion_matrix'] = {'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn)}

    return metrics


# ── Multi-label metrics ────────────────────────────────────────────────────

def exact_match_ratio(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Exact Match Ratio (paper Eq.2): fraction of samples with ALL labels correct.

    Strictest metric — ignores partially correct predictions.
    """
    return float(np.mean(np.all(y_true == y_pred, axis=1)))


def hamming_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Hamming Loss (paper Eq.3): fraction of individual labels incorrectly predicted.

    Lower is better.
    """
    return float(np.mean(y_true != y_pred))


def evaluate_multilabel(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
) -> Dict:
    """
    Compute multi-label metrics (paper Table 5-6).

    Returns: exact_match_ratio, hamming_loss, per_label_accuracy.
    """
    return {
        'exact_match_ratio': exact_match_ratio(Y_true, Y_pred),
        'haming_loss': hamming_loss(Y_true, Y_pred),
        'per_label_accuracy': [
            float(accuracy_score(Y_true[:, i], Y_pred[:, i]))
            for i in range(Y_true.shape[1])
        ],
    }


# ── Direction comparison ───────────────────────────────────────────────────

def compare_directions(
    results_x: Dict,
    results_y: Dict,
    results_z: Dict,
) -> pd.DataFrame:
    """
    Compare binary classification performance across accelerometer directions
    (paper Table 1 format).
    """
    rows = []
    for label, r in [('z_vertical', results_z), ('x_longitudinal', results_x),
                      ('y_transverse', results_y)]:
        rows.append({
            'direction': label,
            'train_acc': r.get('train_accuracy', None),
            'test_acc': r.get('val_accuracy', None),
            'precision': r.get('precision', None),
            'recall': r.get('recall', None),
            'f1': r.get('f1', None),
        })
    return pd.DataFrame(rows)


# ── Track-length comparison ────────────────────────────────────────────────

def compare_track_lengths(
    results_by_length: Dict[int, Dict],
) -> pd.DataFrame:
    """
    Compare accuracy vs track portion length (paper Table 4).
    """
    rows = []
    for length_m, r in sorted(results_by_length.items()):
        rows.append({
            'track_length_m': length_m,
            'train_acc': r.get('train_accuracy', None),
            'test_acc': r.get('val_accuracy', None),
        })
    return pd.DataFrame(rows)


# ── Model comparison ───────────────────────────────────────────────────────

def compare_models(results: Dict[str, Dict]) -> pd.DataFrame:
    """
    Compare across model types (paper Table 3).
    """
    rows = []
    for model_name, r in results.items():
        rows.append({
            'model': model_name,
            'train_acc': r.get('train_accuracy', None),
            'test_acc': r.get('val_accuracy', None),
        })
    return pd.DataFrame(rows)
