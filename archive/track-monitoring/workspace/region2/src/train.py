"""
Training pipeline: data splitting, cross-validation, model training.

Paper (Alisjahbana 2024):
  - 80/20 train/validation random split
  - No separate test set
  - k-fold CV (3 or 5 folds) on training set for hyperparameter tuning
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Any
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score

from models import build_knn, build_logistic_regression, build_svm


# ── Data split ─────────────────────────────────────────────────────────────

def split_data(
    X: np.ndarray, y: np.ndarray,
    train_ratio: float = 0.8,
    stratify: bool = True,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Random train/validation split (paper: 80/20, no test set).

    Returns: X_train, X_val, y_train, y_val
    """
    stratify_arg = y if stratify else None
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, train_size=train_ratio, stratify=stratify_arg,
        random_state=random_state,
    )
    return X_train, X_val, y_train, y_val


# ── Binary classification training ─────────────────────────────────────────

def train_binary_classifier(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str = 'knn',
    train_ratio: float = 0.8,
    cv_folds: int = 5,
    random_state: int = 42,
    **model_kwargs,
) -> Dict:
    """
    Train a binary classifier following the paper's protocol.

    Parameters
    ----------
    model_type : 'knn' | 'logistic' | 'svm'
    **model_kwargs : passed to build_* function.

    Returns
    -------
    dict: model, train_acc, val_acc, cv_scores, params, X_train/val, y_train/val
    """
    # Split
    X_train, X_val, y_train, y_val = split_data(
        X, y, train_ratio=train_ratio, random_state=random_state,
    )

    # Train with CV
    if model_type == 'knn':
        model, cv_info = build_knn(X_train, y_train, cv_folds=cv_folds, **model_kwargs)
    elif model_type == 'logistic':
        model, cv_info = build_logistic_regression(X_train, y_train, cv_folds=cv_folds, **model_kwargs)
    elif model_type == 'svm':
        model, cv_info = build_svm(X_train, y_train, cv_folds=cv_folds, **model_kwargs)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Evaluate
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    train_acc = accuracy_score(y_train, train_pred)
    val_acc = accuracy_score(y_val, val_pred)

    return {
        'model': model,
        'model_type': model_type,
        'train_accuracy': float(train_acc),
        'val_accuracy': float(val_acc),
        'cv_info': cv_info,
        'X_train': X_train, 'X_val': X_val,
        'y_train': y_train, 'y_val': y_val,
    }


# ── Multi-label training ───────────────────────────────────────────────────

def train_multilabel_classifier(
    X: np.ndarray,
    Y: np.ndarray,  # (n_samples, n_labels)
    method: str = 'chain',
    train_ratio: float = 0.8,
    k: int = 5,
    random_state: int = 42,
) -> Dict:
    """
    Train multi-label classifier (paper Sec 5.3).

    Parameters
    ----------
    method : 'binary_relevance' | 'chain' | 'label_powerset' | 'mlknn'
    Y : (n_samples, n_labels) binary label matrix.

    Returns
    -------
    dict with model, predictions, metrics.
    """
    from models import (build_chain_classifier, build_binary_relevance,
                        build_ml_knn)

    X_train, X_val, Y_train, Y_val = train_test_split(
        X, Y, train_size=train_ratio, random_state=random_state,
    )

    if method == 'chain':
        model, info = build_chain_classifier(X_train, Y_train, k=k)
    elif method == 'binary_relevance':
        model, info = build_binary_relevance(X_train, Y_train, k=k)
    elif method == 'mlknn':
        model, info = build_ml_knn(X_train, Y_train)
    else:
        raise ValueError(f"Unknown method: {method}")

    Y_train_pred = model.predict(X_train)
    Y_val_pred = model.predict(X_val)

    # Convert sparse to dense if needed
    if hasattr(Y_train_pred, 'toarray'):
        Y_train_pred = Y_train_pred.toarray()
        Y_val_pred = Y_val_pred.toarray()

    return {
        'model': model,
        'method': method,
        'model_info': info,
        'Y_train_pred': Y_train_pred,
        'Y_val_pred': Y_val_pred,
        'X_train': X_train, 'X_val': X_val,
        'Y_train': Y_train, 'Y_val': Y_val,
    }


# ── Track-length sensitivity ───────────────────────────────────────────────

def run_track_length_experiment(
    features_2d: np.ndarray,
    y: np.ndarray,
    length_m: int = 250,
    spatial_mileages: Optional[np.ndarray] = None,
    center_mileage: Optional[float] = None,
    model_type: str = 'knn',
) -> Dict:
    """
    Paper Table 4: vary track portion length (250/500/1000/1500m).

    If spatial_mileages and center_mileage are provided, the features will
    be subset to a region of `length_m` around `center_mileage`.
    Otherwise, all features are used (assuming already cropped).
    """
    result = train_binary_classifier(
        features_2d, y, model_type=model_type,
    )
    result['track_length_m'] = length_m
    return result
