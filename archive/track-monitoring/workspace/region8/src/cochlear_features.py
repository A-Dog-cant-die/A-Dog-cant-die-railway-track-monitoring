"""
Cochlear Feature Extractor — GammaTone Cochleogram for Railway Vibration.
Migrated from 赵航宇's human auditory model pipeline (Verhulst 2018 / HSNN).
Reference: cochlear_model2018.py, HSNN/HSNN.m, inner_hair_cell2018.py

Produces per-block feature dict compatible with feature_extraction.py's
compute_block_features() output format — drop-in replacement/extension.

Architecture:
  raw_accel → GammaTone filterbank → cochleogram (time × channels)
  → per-channel energy + spectral stats → feature vector (20d/axis)

Author: Railway cochlear migration study, 2026-07-31
"""
import numpy as np
from scipy.signal import hilbert
from scipy.stats import skew, kurtosis
import warnings

warnings.filterwarnings('ignore')

# ── ERB Scale & GammaTone Filterbank ──────────────────────────────────────────

def erb_scale(f_hz):
    """Equivalent Rectangular Bandwidth (Glasberg & Moore 1990)."""
    return 24.7 * (4.37 * f_hz / 1000.0 + 1.0)

def erb_spaced_frequencies(f_min, f_max, n_channels):
    """Generate ERB-spaced center frequencies."""
    # Convert to ERB scale, space linearly, convert back
    erb_min = erb_scale(f_min)
    erb_max = erb_scale(f_max)
    erb_centers = np.linspace(erb_min, erb_max, n_channels)
    # Inverse ERB: f = (ERB/24.7 - 1) * 1000/4.37
    f_centers = (erb_centers / 24.7 - 1.0) * 1000.0 / 4.37
    return f_centers


def gammatone_impulse_response(fc, fs, order=4, duration_ms=50):
    """
    Generate a 4th-order GammaTone impulse response in the time domain.

    g(t) = a * t^(n-1) * cos(2π * f_c * t) * exp(-2π * b * t)

    where b = ERB(f_c), n = filter order (4).

    Reference:
      Patterson et al. (1988) "Complex sounds and auditory images"
      Slaney (1993) "An efficient implementation of the Patterson-Holdsworth
      auditory filter bank" (Apple Tech Report #35)

    Returns:
        ir: impulse response array (1D)
    """
    bw = erb_scale(fc)  # ERB bandwidth in Hz
    n_samples = int(fs * duration_ms / 1000.0)
    t = np.arange(n_samples) / fs

    # 4th-order GammaTone: t^3 * cos(2π*fc*t) * exp(-2π*b*t)
    envelope = t ** (order - 1) * np.exp(-2.0 * np.pi * bw * t)
    carrier = np.cos(2.0 * np.pi * fc * t)

    ir = envelope * carrier

    # Normalize: make the filter have unity gain at fc
    # Compute the frequency response at fc
    ir_complex = envelope * np.exp(1j * 2.0 * np.pi * fc * t)
    gain_at_fc = np.abs(np.sum(ir_complex))
    if gain_at_fc > 1e-12:
        ir = ir / gain_at_fc

    return ir


def design_filterbank(f_min=20, f_max=3000, n_channels=36, fs=6400, order=4):
    """
    Design a GammaTone filterbank using time-domain impulse responses.

    Args:
        f_min: lowest center frequency (Hz)
        f_max: highest center frequency (Hz)
        n_channels: number of filter channels
        fs: sampling rate (Hz)
        order: GammaTone filter order (4 = human cochlea model)

    Returns:
        filters: list of impulse response arrays
        f_centers: center frequencies array
    """
    f_centers = erb_spaced_frequencies(f_min, f_max, n_channels)

    # Adaptive duration: lower freq → longer IR needed
    filters = []
    for fc in f_centers:
        # Longer duration for low frequencies
        dur_ms = max(30, min(80, 3000.0 / max(fc, 10.0)))
        ir = gammatone_impulse_response(fc, fs, order=order, duration_ms=dur_ms)
        filters.append(ir)

    return filters, f_centers


def apply_filterbank(signal, filters):
    """
    Apply GammaTone filterbank to signal via FFT convolution.

    Returns (n_samples, n_channels) array.
    """
    from scipy.signal import fftconvolve

    n = len(signal)
    n_chan = len(filters)
    output = np.zeros((n, n_chan))

    for i, ir in enumerate(filters):
        # Use FFT convolution for efficiency
        filtered = fftconvolve(signal, ir, mode='same')
        output[:, i] = filtered

    return output


# ── Cochlear Feature Extraction ──────────────────────────────────────────────

# Global filterbank cache (designed once, reused)
_FILTERBANK_CACHE = {}


def _get_filterbank(f_min=20, f_max=3000, n_channels=36, fs=6400):
    """Get or create cached filterbank."""
    key = (f_min, f_max, n_channels, fs)
    if key not in _FILTERBANK_CACHE:
        _FILTERBANK_CACHE[key] = design_filterbank(f_min, f_max, n_channels, fs)
    return _FILTERBANK_CACHE[key]


def compute_cochlear_features(raw_segment, fs=6400,
                               f_min=20, f_max=3000, n_channels=36):
    """
    Compute cochlear-inspired features for a single acceleration segment.

    Pipeline:
      1. GammaTone filterbank → cochleogram (time × channels)
      2. Per-channel envelope extraction (Hilbert) → mimics IHC
      3. Band aggregation (8 ERB bands × statistics)
      4. Global spectral shape
      5. Temporal modulation

    Args:
        raw_segment: 1D numpy array of acceleration samples
        fs: sampling rate (Hz)
        f_min, f_max: filterbank frequency range
        n_channels: number of GammaTone channels

    Returns:
        dict of feature_name → float value
    """
    n = len(raw_segment)
    feats = {}
    feats['n_samples'] = n
    feats['low_samples'] = n < 256  # minimum for reliable filterbank output

    if n < 64:
        # Too short: return zeros
        for k in _cochlear_feature_names():
            feats[k] = 0.0
        return feats

    # Remove DC
    x = raw_segment - np.mean(raw_segment)

    # ── 1. GammaTone Cochleogram ──────────────────────────────────────────
    filters, f_centers = _get_filterbank(f_min, f_max, n_channels, fs)
    cochleogram = apply_filterbank(x, filters)

    # ── 2. Inner Hair Cell: envelope extraction ───────────────────────────
    # Half-wave rectification + lowpass → mimics IHC transduction
    coch_rectified = np.maximum(cochleogram, 0)

    # Envelope via Hilbert (analytic signal → envelope)
    envelope = np.abs(hilbert(coch_rectified, axis=0))

    # ── 3. Per-channel energy ─────────────────────────────────────────────
    channel_energy = np.mean(envelope**2, axis=0)  # n_channels
    # Log-scale (dB-like)
    channel_energy_db = 10.0 * np.log10(channel_energy + 1e-12)

    # ── 4. Band aggregation ───────────────────────────────────────────────
    # Divide channels into 8 ERB-spaced bands
    n_bands = 8
    band_edges = np.linspace(0, n_channels, n_bands + 1, dtype=int)

    for band_i in range(n_bands):
        lo, hi = band_edges[band_i], band_edges[band_i + 1]
        band_energies = channel_energy[lo:hi]
        band_energies_db = channel_energy_db[lo:hi]
        band_fcs = f_centers[lo:hi]

        # Band total energy
        feats[f'coch_band{band_i}_energy'] = float(np.log1p(np.sum(band_energies)))

        # Band max energy (peak channel)
        if len(band_energies_db) > 0:
            feats[f'coch_band{band_i}_peak'] = float(np.max(band_energies_db))
            # Spectral centroid within band
            if np.sum(band_energies) > 1e-12:
                centroid = np.sum(band_fcs * band_energies) / np.sum(band_energies)
            else:
                centroid = np.mean(band_fcs)
            feats[f'coch_band{band_i}_centroid'] = float(centroid)
        else:
            feats[f'coch_band{band_i}_peak'] = 0.0
            feats[f'coch_band{band_i}_centroid'] = 0.0

    # ── 5. Global spectral shape ──────────────────────────────────────────
    # Weighted by energy
    weights = channel_energy / (np.sum(channel_energy) + 1e-12)
    spectral_centroid = np.sum(f_centers * weights)
    spectral_spread = np.sqrt(np.sum(((f_centers - spectral_centroid)**2) * weights))

    feats['coch_centroid'] = float(spectral_centroid)
    feats['coch_spread'] = float(spectral_spread)
    feats['coch_skewness'] = float(skew(channel_energy_db) if len(channel_energy_db) > 2 else 0.0)
    feats['coch_kurtosis'] = float(kurtosis(channel_energy_db) if len(channel_energy_db) > 3 else 0.0)

    # ── 6. Temporal modulation ─────────────────────────────────────────────
    # Envelope modulation depth per channel (~4-20 Hz modulation)
    # Sum across channels, extract low-frequency envelope modulation
    envelope_sum = np.sum(envelope, axis=1)  # global envelope
    if len(envelope_sum) > 32:
        # Modulation depth: std of envelope / mean envelope
        feats['coch_mod_depth'] = float(np.std(envelope_sum) / (np.mean(envelope_sum) + 1e-12))
        # Zero-crossing rate of envelope (modulation rate proxy)
        env_ac = envelope_sum - np.mean(envelope_sum)
        feats['coch_mod_rate'] = float(np.sum(np.diff(np.signbit(env_ac)) != 0) / len(env_ac))
        # Burstiness: peak-to-mean ratio
        feats['coch_burstiness'] = float(np.max(envelope_sum) / (np.mean(envelope_sum) + 1e-12))
    else:
        feats['coch_mod_depth'] = 0.0
        feats['coch_mod_rate'] = 0.0
        feats['coch_burstiness'] = 0.0

    # ── 7. Inter-channel correlation (cochlear coupling proxy) ─────────────
    if n_channels >= 8:
        # Correlation between adjacent channel pairs (local coupling)
        local_corrs = []
        for i in range(0, n_channels - 1, 4):  # every 4th channel
            if np.std(envelope[:, i]) > 1e-10 and np.std(envelope[:, i+1]) > 1e-10:
                corr = np.corrcoef(envelope[:, i], envelope[:, i+1])[0, 1]
                local_corrs.append(corr if not np.isnan(corr) else 0.0)
        feats['coch_coupling'] = float(np.mean(local_corrs)) if local_corrs else 0.0
    else:
        feats['coch_coupling'] = 0.0

    return feats


# ── Feature name registry ────────────────────────────────────────────────────

def _cochlear_feature_names():
    """Return ordered list of all cochlear feature names."""
    names = []
    # Band features
    for band_i in range(8):
        names.append(f'coch_band{band_i}_energy')
        names.append(f'coch_band{band_i}_peak')
        names.append(f'coch_band{band_i}_centroid')
    # Global spectral
    names.extend(['coch_centroid', 'coch_spread', 'coch_skewness', 'coch_kurtosis'])
    # Temporal modulation
    names.extend(['coch_mod_depth', 'coch_mod_rate', 'coch_burstiness'])
    # Coupling
    names.append('coch_coupling')
    return names


COCHLEAR_FEATURE_NAMES = _cochlear_feature_names()
N_COCHLEAR_FEATURES = len(COCHLEAR_FEATURE_NAMES)  # 8*3 + 4 + 3 + 1 = 32


# ── Integration helpers ──────────────────────────────────────────────────────

def compute_combined_block_features(raw_segment, fs=6400):
    """
    Compute BOTH traditional features AND cochlear features.
    Returns combined dict. Use as drop-in replacement for compute_block_features().
    """
    from feature_extraction import compute_block_features as _traditional
    traditional = _traditional(raw_segment, fs)
    cochlear = compute_cochlear_features(raw_segment, fs)
    return {**traditional, **cochlear}


def cochlear_feature_vector_per_axis():
    """Return list of cochlear feature names (for per-axis extraction)."""
    return COCHLEAR_FEATURE_NAMES


# ── Self-test ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import time

    print("=" * 60)
    print("COCHLEAR FEATURE EXTRACTOR — Self Test")
    print("=" * 60)

    # Design filterbank
    fs = 6400
    filters, f_centers = design_filterbank(f_min=20, f_max=3000, n_channels=36, fs=fs)

    print(f"\nGammaTone Filterbank:")
    print(f"  Channels: {len(filters)}")
    print(f"  Frequency range: {f_centers[0]:.1f} — {f_centers[-1]:.1f} Hz")
    print(f"  First 5 CFs: {f_centers[:5]}")
    print(f"  Last 5 CFs: {f_centers[-5:]}")

    # Test on synthetic signal
    print(f"\nTest signal: 100 ms of 200 Hz + 800 Hz tones + noise, FS={fs}")
    t = np.arange(0, 0.1, 1 / fs)
    test_signal = (
        np.sin(2 * np.pi * 200 * t) * 0.5
        + np.sin(2 * np.pi * 800 * t) * 0.3
        + np.random.randn(len(t)) * 0.05
    )

    t0 = time.time()
    feats = compute_cochlear_features(test_signal, fs=fs)
    elapsed = time.time() - t0

    print(f"\nFeatures computed in {elapsed*1000:.1f} ms")
    print(f"Feature count: {len(feats)} (incl. metadata)")
    coch_only = {k: v for k, v in feats.items() if k.startswith('coch_')}
    print(f"Cochlear features: {len(coch_only)}")
    print(f"\nSample features:")
    for k, v in list(coch_only.items())[:12]:
        print(f"  {k:30s} = {v:.4f}")
    print(f"  ...")
    for k, v in list(coch_only.items())[-8:]:
        print(f"  {k:30s} = {v:.4f}")

    # Verify filterbank with frequency sweep
    print(f"\nFilterbank verification (sine sweep test, fc=200,500,1000,2000 Hz):")
    for fc_test in [200, 500, 1000, 2000]:
        t_sweep = np.arange(0, 0.2, 1/fs)
        tone = np.sin(2 * np.pi * fc_test * t_sweep)
        coch_out = apply_filterbank(tone, filters)
        # Find which channel has max energy
        chan_energy = np.mean(coch_out**2, axis=0)
        best_chan = np.argmax(chan_energy)
        print(f"  Test tone {fc_test:4d} Hz → max energy in channel {best_chan:2d}"
              f" (fc={f_centers[best_chan]:6.1f} Hz, energy={chan_energy[best_chan]:.4f})")

    print(f"\n{'=' * 60}")
    print("COCHLEAR FEATURE EXTRACTOR — Ready")
    print(f"Feature names: {COCHLEAR_FEATURE_NAMES}")
    print(f"N features per axis: {N_COCHLEAR_FEATURES}")
    print(f"{'=' * 60}")
