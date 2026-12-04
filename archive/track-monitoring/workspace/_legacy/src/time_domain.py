"""
Time-domain analysis of railway vibration signals.

Key indicators for track faults in time domain:
- RMS (root mean square): Overall vibration energy → elevated for defects
- Crest factor: Peak/RMS ratio → sensitive to impacts (squats, joints)
- Kurtosis: Impulsiveness → high for localized defects
- Skewness: Asymmetry → asymmetry in vibration distribution
- Zero-crossing rate: Dominant frequency indicator
- Shape/impulse/margin factors: Various ratios sensitive to different faults
"""

import numpy as np
from scipy import stats as sp_stats
from typing import Dict, Optional, Tuple


def compute_rms(signal: np.ndarray) -> float:
    """Root Mean Square - overall vibration energy level."""
    return float(np.sqrt(np.mean(np.square(signal))))


def compute_peak(signal: np.ndarray) -> float:
    """Peak amplitude (absolute maximum)."""
    return float(np.max(np.abs(signal)))


def compute_peak_to_peak(signal: np.ndarray) -> float:
    """Peak-to-peak amplitude."""
    return float(np.max(signal) - np.min(signal))


def compute_crest_factor(signal: np.ndarray) -> float:
    """
    Crest Factor = Peak / RMS.

    High crest factor → localized impacts (squats, joint defects).
    Normal track: CF ~ 3-5; Faulty track: CF > 6-8.
    """
    rms = compute_rms(signal)
    if rms == 0:
        return 0.0
    return compute_peak(signal) / rms


def compute_skewness(signal: np.ndarray) -> float:
    """Skewness - asymmetry of signal distribution."""
    return float(sp_stats.skew(signal))


def compute_kurtosis(signal: np.ndarray) -> float:
    """
    Kurtosis - impulsiveness / "peakedness" of signal distribution.

    High kurtosis (>3 for normal) → impulsive events (rail breaks, severe squats).
    Low kurtosis → continuous excitation (corrugation).
    """
    return float(sp_stats.kurtosis(signal, fisher=True))  # Excess kurtosis (normal=0)


def compute_shape_factor(signal: np.ndarray) -> float:
    """Shape factor = RMS / mean_abs."""
    rms = compute_rms(signal)
    mean_abs = np.mean(np.abs(signal))
    if mean_abs == 0:
        return 0.0
    return rms / mean_abs


def compute_impulse_factor(signal: np.ndarray) -> float:
    """Impulse factor = Peak / mean_abs."""
    mean_abs = np.mean(np.abs(signal))
    if mean_abs == 0:
        return 0.0
    return compute_peak(signal) / mean_abs


def compute_clearance_factor(signal: np.ndarray) -> float:
    """
    Clearance factor = Peak / (mean of sqrt(|signal|))^2.

    Sensitive to sharp impacts.
    """
    mean_sqrt_abs = np.mean(np.sqrt(np.abs(signal)))
    if mean_sqrt_abs == 0:
        return 0.0
    return compute_peak(signal) / (mean_sqrt_abs ** 2)


def compute_margin_factor(signal: np.ndarray) -> float:
    """
    Margin factor = Peak / (mean of |signal|)^2 ... correction:
    Actually: Peak / ((1/N)*sum(sqrt(|x_i|)))^2 - same as clearance

    Let's use the correct definition:
    L_factor = Peak / ((1/N * sum(sqrt(|x|)))^2)  -- this is clearance
    Margin = Peak / ((1/N * sum(sqrt(|x|)))^2) [same as clearance in some texts]

    Better margin: Peak / mean(|signal|)^2 [no sqrt]
    """
    mean_abs_sqrt = np.mean(np.sqrt(np.abs(signal)))
    if mean_abs_sqrt == 0:
        return 0.0
    return compute_peak(signal) / (mean_abs_sqrt ** 2)


def compute_zero_crossing_rate(signal: np.ndarray) -> float:
    """
    Zero-crossing rate normalized by signal length.

    Indicates dominant frequency content.
    """
    zero_crossings = np.sum(np.abs(np.diff(np.signbit(signal))))
    return float(zero_crossings / len(signal))


def compute_energy(signal: np.ndarray) -> float:
    """Total signal energy (sum of squared amplitudes)."""
    return float(np.sum(np.square(signal)))


def compute_moving_rms(signal: np.ndarray, window_size: int) -> np.ndarray:
    """
    Compute moving RMS for detecting transient events.

    Returns array of same length as signal.
    """
    squared = np.square(signal)
    kernel = np.ones(window_size) / window_size
    return np.sqrt(np.convolve(squared, kernel, mode='same'))


def compute_moving_kurtosis(signal: np.ndarray, window_size: int) -> np.ndarray:
    """
    Sliding window kurtosis - detect localized impulsive events.

    High moving kurtosis sections → possible rail defects.
    """
    n = len(signal)
    result = np.zeros(n)
    half = window_size // 2
    for i in range(half, n - half):
        window = signal[i - half:i + half]
        result[i] = sp_stats.kurtosis(window, fisher=True)
    return result


def extract_time_domain_features(signal: np.ndarray,
                                  fs: float = 6400,
                                  window_sec: float = 2.0) -> Dict[str, float]:
    """
    Extract comprehensive time-domain features from a vibration signal.

    Parameters
    ----------
    signal : 1D acceleration array
    fs : sampling frequency (Hz)
    window_sec : window size in seconds for moving statistics

    Returns
    -------
    dict of feature names to values
    """
    if len(signal) < 2:
        return {}

    sig = signal.astype(np.float64)

    features = {
        'mean': float(np.mean(sig)),
        'std': float(np.std(sig)),
        'rms': compute_rms(sig),
        'peak': compute_peak(sig),
        'peak_to_peak': compute_peak_to_peak(sig),
        'crest_factor': compute_crest_factor(sig),
        'skewness': compute_skewness(sig),
        'kurtosis': compute_kurtosis(sig),
        'shape_factor': compute_shape_factor(sig),
        'impulse_factor': compute_impulse_factor(sig),
        'clearance_factor': compute_clearance_factor(sig),
        'zero_crossing_rate': compute_zero_crossing_rate(sig),
        'energy': compute_energy(sig),
    }

    # Moving statistics
    win_samples = int(window_sec * fs)
    if win_samples > 10 and win_samples < len(sig) // 2:
        moving_rms = compute_moving_rms(sig, win_samples)
        moving_kurt = compute_moving_kurtosis(sig, win_samples)

        features['moving_rms_max'] = float(np.max(moving_rms))
        features['moving_rms_std'] = float(np.std(moving_rms))
        features['moving_kurtosis_max'] = float(np.max(moving_kurt))
        features['moving_kurtosis_std'] = float(np.std(moving_kurt))

        # Transient detection: sections where moving RMS exceeds threshold
        rms_thresh = features['rms'] * 2.5
        transient_mask = moving_rms > rms_thresh
        features['transient_ratio'] = float(np.sum(transient_mask) / len(transient_mask))

    return features


def segment_signal(signal: np.ndarray,
                   fs: float,
                   segment_sec: float = 1.0,
                   overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Segment a long signal into overlapping windows.

    Returns (segments, time_centers)
    """
    seg_samples = int(segment_sec * fs)
    step = int(seg_samples * (1 - overlap))

    if seg_samples >= len(signal):
        return signal.reshape(1, -1), np.array([len(signal) / 2 / fs])

    n_segments = (len(signal) - seg_samples) // step + 1
    segments = np.zeros((n_segments, seg_samples))
    times = np.zeros(n_segments)

    for i in range(n_segments):
        start = i * step
        end = start + seg_samples
        segments[i] = signal[start:end]
        times[i] = (start + seg_samples / 2) / fs

    return segments, times


def detect_impacts(signal: np.ndarray,
                   fs: float,
                   threshold_rms_mult: float = 4.0,
                   min_distance_sec: float = 0.1) -> Dict[str, np.ndarray]:
    """
    Detect impact events in acceleration signal.

    Parameters
    ----------
    signal : 1D acceleration signal
    fs : sampling rate
    threshold_rms_mult : multiplier of global RMS for impact threshold
    min_distance_sec : minimum time between detected impacts

    Returns
    -------
    dict with 'indices', 'times', 'amplitudes'
    """
    rms = compute_rms(signal)
    threshold = threshold_rms_mult * rms
    min_distance = int(min_distance_sec * fs)

    # Find peaks above threshold
    abs_sig = np.abs(signal)
    above = abs_sig > threshold

    # Find local maxima in above-threshold regions
    from scipy.signal import find_peaks
    peaks, properties = find_peaks(abs_sig, height=threshold,
                                    distance=min_distance)

    return {
        'indices': peaks,
        'times': peaks / fs,
        'amplitudes': abs_sig[peaks],
    }
