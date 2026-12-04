"""
First-principles noise module for railway in-service vibration.

Physics: band energy E_band ~ |track roughness|^2 * |speed transfer|^2 * |sensor gain|^2
          =  signal  *  pass_gain  *  loc_gain   (multiplicative)

Noise module removes the two multiplicative gains (self-calibrating, per-region):
  1. log transform          -> multiplicative becomes additive
  2. pass-gain removal      -> subtract per-pass median (speed/wheel/load factor)
  3. location-gain removal  -> subtract per-location median (sensor/bed factor)

After removal, the residual is the track-condition signal (what tamping changes).
This is NOT cross-region transfer: the gains are re-estimated from each region's
own data, so the same module self-calibrates to R5, R8, etc.

Feature-type awareness:
  - energy-like (ch_energy/ch_envelope/band_energy/modulation): multiplicative, log + 2-way polish
  - scale-invariant (spectral_shape/inter_ch_corr): already gain-free, only 2-way centering
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
os.environ['PYTHONIOENCODING'] = 'utf-8'
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

CONFIGS = ['coch_low', 'coch_mid', 'coch_wide']

def classify_feat(name):
    if any(k in name for k in ['centroid','spread','skew','kurt','flatness','slope','rolloff']):
        return 'spectral_shape'
    if 'corr_' in name: return 'inter_ch_corr'
    if 'mod_' in name: return 'modulation'
    if any(k in name for k in ['b0_','b1_','b2_','b3_']): return 'band_energy'
    if 'env_' in name: return 'ch_envelope'
    if any(k in name for k in ['ce_','energy','rms','power']): return 'ch_energy'
    return 'other'

def noise_normalize(df, feat_cols, verbose=False):
    """Apply the legacy full-data noise module to feature columns.

    This function intentionally preserves the historical protocol: pass and
    location medians are computed from the complete input frame before any
    train/test split. Do not use it for strict fold-isolated evaluation.

    Returns a DataFrame copy with noise-normalized feature columns (same index).
    """
    out = df.copy()
    energy_groups = {'ch_energy', 'ch_envelope', 'band_energy', 'modulation'}
    scale_groups = {'spectral_shape', 'inter_ch_corr'}

    pass_ids = df['pass_id'].values
    locs = df['center_pos'].round(1).values

    # Build per-column type
    types = {c: classify_feat(c) for c in feat_cols}
    energy_cols = [c for c in feat_cols if types[c] in energy_groups]
    scale_cols = [c for c in feat_cols if types[c] in scale_groups]

    # ── 1. energy-like: log -> 2-way median polish ──
    if energy_cols:
        X = np.log1p(np.maximum(out[energy_cols].values.astype(np.float64), 0.0))
        X = X - _group_median(X, pass_ids)   # pass gain (speed/load)
        X = X - _group_median(X, locs)       # location gain (sensor/bed)
        out[energy_cols] = X

    # ── 2. scale-invariant: 2-way centering only (already gain-free) ──
    if scale_cols:
        X = out[scale_cols].values.astype(np.float64)
        X = X - _group_median(X, pass_ids)
        X = X - _group_median(X, locs)
        out[scale_cols] = X

    if verbose:
        print(f"  noise module: {len(energy_cols)} energy-like (log+2way), "
              f"{len(scale_cols)} scale-invariant (2way)", flush=True)
    return out


class NoiseNormalizer:
    """Fold-isolated noise normalization with unlabeled whole-pass calibration.

    Protocol:
      * ``fit(train_df, feat_cols)`` estimates location medians only from the
        pass-centered training rows.
      * ``transform(df)`` estimates each input pass median from that pass's
        own unlabeled rows, then applies the frozen training location medians.
      * locations absent from the training fold receive a zero location
        correction and are reported in the transform coverage summary.
      * missing ``pass_id`` or missing/non-finite ``center_pos`` raises
        ``ValueError``; those rows are not treated as unseen locations.

    The class deliberately does not fit or apply a StandardScaler; that stays
    in the fold-level evaluator. The test-pass median is an explicitly
    transductive, whole-pass calibration statistic and must be documented as
    such when this interface is used for evaluation.
    """

    ENERGY_GROUPS = frozenset({'ch_energy', 'ch_envelope', 'band_energy', 'modulation'})
    SCALE_GROUPS = frozenset({'spectral_shape', 'inter_ch_corr'})

    def __init__(self):
        self.fitted_ = False
        self.feature_cols_ = None
        self.energy_cols_ = None
        self.scale_cols_ = None
        self.location_medians_ = None
        self.fit_location_count_ = 0
        self.last_transform_report_ = None

    @staticmethod
    def _validate_frame(df, feat_cols):
        required = {'pass_id', 'center_pos'}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f'Missing required columns: {sorted(missing)}')
        missing_features = [c for c in feat_cols if c not in df.columns]
        if missing_features:
            raise ValueError(f'Missing feature columns: {missing_features}')

        if df['pass_id'].isna().any():
            raise ValueError('pass_id contains missing values')

        positions = pd.to_numeric(df['center_pos'], errors='coerce')
        position_values = positions.to_numpy(dtype=np.float64)
        if (~np.isfinite(position_values)).any():
            raise ValueError(
                'center_pos contains missing, non-numeric, or non-finite values'
            )

    @staticmethod
    def _location_keys(df):
        """Return validated, rounded location keys used by both fit stages."""
        return pd.to_numeric(df['center_pos'], errors='raise').round(1).to_numpy(
            dtype=np.float64
        )

    @staticmethod
    def _working_values(df, cols):
        """Return the feature values in the same representation as legacy code."""
        if not cols:
            return np.empty((len(df), 0), dtype=np.float64)
        return df[list(cols)].values.astype(np.float64)

    def _pass_centered_values(self, df):
        values = {}
        if self.energy_cols_:
            x = np.log1p(np.maximum(
                self._working_values(df, self.energy_cols_), 0.0))
            values.update({
                c: row for c, row in zip(self.energy_cols_, x.T)
            })
            energy = np.column_stack([values[c] for c in self.energy_cols_])
            energy -= _group_median(energy, df['pass_id'].values)
            values.update({c: row for c, row in zip(self.energy_cols_, energy.T)})

        if self.scale_cols_:
            scale = self._working_values(df, self.scale_cols_)
            scale -= _group_median(scale, df['pass_id'].values)
            values.update({c: row for c, row in zip(self.scale_cols_, scale.T)})

        cols = list(self.energy_cols_ or []) + list(self.scale_cols_ or [])
        if not cols:
            return pd.DataFrame(index=df.index)
        return pd.DataFrame({c: values[c] for c in cols}, index=df.index)

    def fit(self, train_df, feat_cols):
        """Fit frozen location statistics using training rows only."""
        feat_cols = list(feat_cols)
        self._validate_frame(train_df, feat_cols)
        if train_df.empty:
            raise ValueError('Cannot fit NoiseNormalizer on an empty frame')

        self.feature_cols_ = tuple(feat_cols)
        self.energy_cols_ = tuple(
            c for c in feat_cols if classify_feat(c) in self.ENERGY_GROUPS)
        self.scale_cols_ = tuple(
            c for c in feat_cols if classify_feat(c) in self.SCALE_GROUPS)

        pass_centered = self._pass_centered_values(train_df)
        locs = self._location_keys(train_df)
        norm_cols = list(self.energy_cols_) + list(self.scale_cols_)
        if norm_cols:
            self.location_medians_ = _group_median_frame(
                pass_centered[norm_cols].to_numpy(), locs, norm_cols)
        else:
            self.location_medians_ = pd.DataFrame(columns=norm_cols, dtype=float)

        self.fit_location_count_ = int(len(self.location_medians_))
        self.last_transform_report_ = None
        self.fitted_ = True
        return self

    def transform(self, df, return_report=False):
        """Transform rows with frozen training location statistics.

        The input frame is never modified. By default only the transformed
        DataFrame is returned; ``return_report=True`` returns ``(frame,
        report)`` and records the same report in ``last_transform_report_``.
        """
        if not self.fitted_:
            raise RuntimeError('NoiseNormalizer.fit() must be called first')
        self._validate_frame(df, self.feature_cols_)

        out = df.copy(deep=True)
        pass_centered = self._pass_centered_values(df)
        norm_cols = list(self.energy_cols_) + list(self.scale_cols_)
        locs = self._location_keys(df)

        unique_locs = pd.Index(locs).unique()
        known_index = self.location_medians_.index
        known_rows = pd.Index(locs).isin(known_index)
        known_unique = unique_locs.isin(known_index)
        unseen_unique = unique_locs[~known_unique]

        if norm_cols and len(df):
            corrections = self.location_medians_.reindex(locs)
            corrections = corrections.fillna(0.0).to_numpy(dtype=np.float64)
            transformed = pass_centered[norm_cols].to_numpy(dtype=np.float64) - corrections
            # Assign by position, one column at a time.  This remains correct
            # when the input has a non-consecutive or duplicate row index.
            for col_idx, col in enumerate(norm_cols):
                out[col] = transformed[:, col_idx]

        unique_count = int(len(unique_locs))
        row_count = int(len(df))
        report = {
            'row_count': row_count,
            'pass_count': int(df['pass_id'].nunique(dropna=False)),
            'unique_location_count': unique_count,
            'covered_location_count': int(known_unique.sum()),
            'unseen_location_count': int((~known_unique).sum()),
            'location_coverage': float(known_unique.mean()) if unique_count else 1.0,
            'row_location_coverage': float(known_rows.mean()) if row_count else 1.0,
            'unseen_locations': unseen_unique.tolist(),
        }
        self.last_transform_report_ = report
        if return_report:
            return out, report
        return out

    def fit_transform(self, train_df, feat_cols, return_report=False):
        """Fit on ``train_df`` and transform it using the fitted state."""
        self.fit(train_df, feat_cols)
        return self.transform(train_df, return_report=return_report)

def _group_median(X, group_ids):
    """Subtract per-group median of each column. Returns X - group_median."""
    df = pd.DataFrame(X)
    g = pd.Series(group_ids, index=df.index)
    med = df.groupby(g).transform('median')
    return med.values


def _group_median_frame(X, group_ids, columns):
    """Return a group-indexed feature median table without mutating inputs."""
    if len(columns) == 0:
        return pd.DataFrame(columns=columns, dtype=float)
    values = pd.DataFrame(np.asarray(X, dtype=np.float64), columns=columns)
    groups = pd.Series(np.asarray(group_ids), name='_group')
    medians = values.groupby(groups, sort=True, dropna=True).median()
    medians.index.name = 'center_pos'
    return medians

def cochlear_cols(df):
    return sorted([c for c in df.columns if any(c.startswith(cfg + '_') for cfg in CONFIGS)
                   and df[c].dtype in ('float64','float32')])
