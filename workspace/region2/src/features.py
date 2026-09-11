"""
Feature extraction: signal energy, PCA reduction, discriminative index selection.

Implements the paper's methods (Alisjahbana 2024, Sec 4.2):
  - Signal energy: f_n = mean(acceleration^2) at position x
  - 25m averaging window
  - Top-50 most discriminative indices (greatest difference from mean signal)
  - PCA to 2 components (>95% variance explained)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional, List, Dict
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ── Signal energy ──────────────────────────────────────────────────────────

def compute_signal_energy(
    rms_pivot: pd.DataFrame,
    window_m: int = 25,
) -> pd.DataFrame:
    """
    Compute signal energy features with spatial averaging.

    The paper first averages the acceleration-squared signal over a 25m window
    before selecting discriminative indices.

    Parameters
    ----------
    rms_pivot : (n_passes × n_mileages) RMS pivot matrix from Layer 0.
    window_m : averaging window width in meters (default 25 per paper).

    Returns
    -------
    signal_energy : (n_passes × n_mileages) signal energy (RMS² averaged).
    """
    signal_energy = rms_pivot ** 2  # RMS²
    # Rolling average with 25m spatial window
    window_samples = max(1, window_m)  # each column is 1m
    signal_energy_smooth = signal_energy.T.rolling(
        window=window_samples, center=True, min_periods=1
    ).mean().T
    return signal_energy_smooth


# ── Discriminative index selection ─────────────────────────────────────────

def select_discriminative_indices(
    features: np.ndarray,  # (n_samples, n_features)
    labels: np.ndarray,    # (n_samples,) binary: 0=no_maint, 1=need_maint
    n_select: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Select the top-n most discriminative feature indices.

    Criterion from paper: indices with the greatest difference from the
    mean signal between the two classes.

    Parameters
    ----------
    features : (n_samples, n_features) feature matrix.
    labels : (n_samples,) binary labels.
    n_select : number of indices to keep (default 50 per paper).

    Returns
    -------
    selected_indices : the column indices of selected features.
    scores : the discrimination score for each selected index.
    """
    mask_pos = labels == 1
    mask_neg = labels == 0

    mean_pos = features[mask_pos].mean(axis=0)
    mean_neg = features[mask_neg].mean(axis=0)
    mean_all = features.mean(axis=0)

    # Greatest absolute deviation from overall mean
    scores = np.abs(mean_pos - mean_all) + np.abs(mean_neg - mean_all)
    top_indices = np.argsort(scores)[::-1][:n_select]

    return top_indices, scores[top_indices]


# ── PCA reduction ──────────────────────────────────────────────────────────

def apply_pca(
    features: np.ndarray,
    n_components: int = 2,
    scale: bool = True,
) -> Tuple[np.ndarray, PCA, Optional[StandardScaler]]:
    """
    Reduce feature dimensionality with PCA.

    Paper reports >95% variance explained with only 2 components.

    Parameters
    ----------
    features : (n_samples, n_features).
    n_components : number of PCA components (default 2).
    scale : whether to StandardScale before PCA.

    Returns
    -------
    transformed : (n_samples, n_components).
    pca : fitted PCA object.
    scaler : fitted StandardScaler (or None).
    """
    scaler = StandardScaler() if scale else None
    if scaler:
        features = scaler.fit_transform(features)

    pca = PCA(n_components=n_components)
    transformed = pca.fit_transform(features)

    return transformed, pca, scaler


# ── Triaxial fusion ────────────────────────────────────────────────────────

def concatenate_triaxial(
    features_x: np.ndarray,
    features_y: np.ndarray,
    features_z: np.ndarray,
    n_select_per_axis: int = 50,
    n_pca: int = 2,
) -> Tuple[np.ndarray, PCA]:
    """
    Concatenation method (paper Sec 4.2):
      50 indices × 3 axes = 150 features → PCA → 2 components.
    """
    concatenated = np.column_stack([features_x, features_y, features_z])
    transformed, pca, _ = apply_pca(concatenated, n_components=n_pca)
    return transformed, pca


def major_voting_predict(
    preds_x: np.ndarray,
    preds_y: np.ndarray,
    preds_z: np.ndarray,
) -> np.ndarray:
    """
    Major voting: final class = majority of x, y, z predictions.
    """
    stacked = np.column_stack([preds_x, preds_y, preds_z])
    # Majority vote (ties broken toward class 1 = "need maintenance")
    return (stacked.sum(axis=1) >= 2).astype(int)


# ── Full feature pipeline ──────────────────────────────────────────────────

def extract_features_paper(
    rms_pivot: pd.DataFrame,
    labels: pd.Series,
    window_m: int = 25,
    n_select: int = 50,
    n_pca: int = 2,
) -> Dict:
    """
    Full paper feature extraction pipeline.

    Parameters
    ----------
    rms_pivot : (n_passes × n_mileages) RMS pivot.
    labels : (n_passes,) Series with binary labels (same index as pivot).
    window_m : signal averaging window (m).
    n_select : number of discriminative indices.
    n_pca : PCA components.

    Returns
    -------
    dict with keys:
      - features_2d: (n_samples, 2) final PCA-reduced features
      - pca: fitted PCA
      - selected_indices: which spatial bins were selected
      - signal_energy: full signal energy matrix
      - explained_variance_ratio
    """
    # 1. Signal energy
    se = compute_signal_energy(rms_pivot, window_m=window_m)

    # 2. Align labels
    common_idx = rms_pivot.index.intersection(labels.index)
    se_aligned = se.loc[common_idx].values
    y_aligned = labels.loc[common_idx].values.astype(int)

    # 3. Select discriminative indices
    n_select_actual = min(n_select, se_aligned.shape[1])
    selected_idx, scores = select_discriminative_indices(
        se_aligned, y_aligned, n_select=n_select_actual,
    )
    features_selected = se_aligned[:, selected_idx]

    # 4. PCA
    features_2d, pca, scaler = apply_pca(features_selected, n_components=n_pca)

    return {
        'features_2d': features_2d,
        'pca': pca,
        'scaler': scaler,
        'selected_indices': selected_idx,
        'selection_scores': scores,
        'signal_energy': se,
        'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
        'samples': common_idx.tolist(),
        'labels': y_aligned,
    }
