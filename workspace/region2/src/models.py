"""
Model implementations: k-NN, Logistic Regression, SVM, ML-kNN.

Matches paper (Alisjahbana 2024, Sec 4.3):
  - k-NN: distance-weighted, k tuned via CV
  - Logistic Regression: L2 penalty, C tuned via CV
  - SVM: RBF kernel, C & gamma tuned via CV
  - ML-kNN: multi-label k-NN via scikit-multilearn
"""

import numpy as np
from typing import Dict, Optional, Tuple, Any
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.multioutput import MultiOutputClassifier


# ── k-NN ───────────────────────────────────────────────────────────────────

def build_knn(
    X_train: np.ndarray, y_train: np.ndarray,
    k_range: Tuple[int, int] = (1, 15),
    cv_folds: int = 5,
    metric: str = 'euclidean',
    weights: str = 'distance',
) -> Tuple[KNeighborsClassifier, Dict]:
    """
    k-NN with cross-validated k selection.

    Parameters
    ----------
    k_range : (min_k, max_k) for GridSearchCV.
    cv_folds : number of CV folds (paper uses 3 or 5).
    metric : distance metric (paper default: Euclidean).
    weights : 'uniform' or 'distance'.
    """
    param_grid = {'n_neighbors': list(range(k_range[0], k_range[1] + 1))}
    base = KNeighborsClassifier(metric=metric, weights=weights)
    gs = GridSearchCV(base, param_grid, cv=cv_folds, scoring='accuracy')
    gs.fit(X_train, y_train)

    return gs.best_estimator_, {
        'best_k': gs.best_params_['n_neighbors'],
        'best_cv_score': float(gs.best_score_),
        'cv_results': {str(k): float(s) for k, s in
                       zip(param_grid['n_neighbors'],
                           gs.cv_results_['mean_test_score'])},
    }


# ── Logistic Regression ────────────────────────────────────────────────────

def build_logistic_regression(
    X_train: np.ndarray, y_train: np.ndarray,
    C_values: Optional[list] = None,
    cv_folds: int = 5,
    penalty: str = 'l2',
    max_iter: int = 1000,
) -> Tuple[LogisticRegression, Dict]:
    """
    Logistic Regression with L2 penalty, C tuned via CV.

    Paper optimal: C=0.62 with 5-fold CV.
    """
    if C_values is None:
        C_values = [0.01, 0.1, 0.5, 0.62, 1.0, 5.0, 10.0, 100.0]

    param_grid = {'C': C_values}
    base = LogisticRegression(penalty=penalty, solver='lbfgs', max_iter=max_iter)
    gs = GridSearchCV(base, param_grid, cv=cv_folds, scoring='accuracy')
    gs.fit(X_train, y_train)

    return gs.best_estimator_, {
        'best_C': gs.best_params_['C'],
        'best_cv_score': float(gs.best_score_),
        'cv_results': {str(c): float(s) for c, s in
                       zip(C_values, gs.cv_results_['mean_test_score'])},
    }


# ── SVM ────────────────────────────────────────────────────────────────────

def build_svm(
    X_train: np.ndarray, y_train: np.ndarray,
    C_values: Optional[list] = None,
    gamma_values: Optional[list] = None,
    cv_folds: int = 5,
    kernel: str = 'rbf',
) -> Tuple[SVC, Dict]:
    """
    SVM with RBF kernel, C & gamma tuned via CV.

    Paper optimal: C=10, gamma=0.01 with 5-fold CV.
    """
    if C_values is None:
        C_values = [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]
    if gamma_values is None:
        gamma_values = [0.001, 0.01, 0.1, 0.5, 1.0, 'scale', 'auto']

    param_grid = {'C': C_values, 'gamma': gamma_values}
    base = SVC(kernel=kernel, probability=True)
    gs = GridSearchCV(base, param_grid, cv=cv_folds, scoring='accuracy')
    gs.fit(X_train, y_train)

    return gs.best_estimator_, {
        'best_C': gs.best_params_['C'],
        'best_gamma': gs.best_params_['gamma'],
        'best_cv_score': float(gs.best_score_),
    }


# ── Multi-label k-NN ───────────────────────────────────────────────────────

def build_ml_knn(
    X_train: np.ndarray, Y_train: np.ndarray,
    k_range: Tuple[int, int] = (1, 15),
    cv_folds: int = 5,
) -> Tuple[Any, Dict]:
    """
    ML-kNN via scikit-multilearn (paper Sec 4.3.2).

    Parameters
    ----------
    Y_train : (n_samples, n_labels) multi-label target matrix.
    """
    try:
        from skmultilearn.adapt import MLkNN
    except ImportError:
        raise ImportError("scikit-multilearn required: pip install scikit-multilearn")

    # ML-kNN has internal k parameter
    best_k = 5
    best_score = -1
    scores = {}

    for k in range(k_range[0], k_range[1] + 1):
        model = MLkNN(k=k)
        model.fit(X_train, Y_train)
        # Use Hamming loss (lower is better)
        Y_pred = model.predict(X_train)
        hamming = 1 - np.mean(Y_pred.toarray() == Y_train)
        scores[k] = hamming
        if hamming > best_score:
            best_score = hamming
            best_k = k

    final_model = MLkNN(k=best_k)
    final_model.fit(X_train, Y_train)

    return final_model, {
        'best_k': best_k,
        'best_train_score': best_score,
        'k_scores': {str(k): float(s) for k, s in scores.items()},
    }


# ── Multi-label via problem transformation ─────────────────────────────────

def build_chain_classifier(
    X_train: np.ndarray, Y_train: np.ndarray,
    k: int = 5,
) -> Tuple[Any, Dict]:
    """
    Chain classifier with k-NN base (paper's best multi-label method).

    Uses scikit-learn's ClassifierChain + MultiOutputClassifier pattern.
    """
    from sklearn.multioutput import ClassifierChain
    base = KNeighborsClassifier(n_neighbors=k, weights='distance')
    chain = ClassifierChain(base, order='random', random_state=42)
    chain.fit(X_train, Y_train)
    return chain, {'base_k': k, 'method': 'classifier_chain'}


def build_binary_relevance(
    X_train: np.ndarray, Y_train: np.ndarray,
    k: int = 5,
) -> Tuple[Any, Dict]:
    """Binary relevance: independent k-NN per label."""
    base = KNeighborsClassifier(n_neighbors=k, weights='distance')
    br = MultiOutputClassifier(base)
    br.fit(X_train, Y_train)
    return br, {'base_k': k, 'method': 'binary_relevance'}
