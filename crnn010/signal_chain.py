"""Reference signal chain for crnn010.

This module is deliberately small, dependency-light (NumPy/SciPy), and
self-contained. It is a *teaching and validation* implementation, not the final
production frontend. Use it to:

- convert between dB SPL and dBFS,
- detect clipping and estimate SNR,
- simulate acoustic overload and codec processing,
- generate Friedlander / N-wave test signals,
- extract transient descriptors,
- estimate TDOA with GCC-PHAT,
- score N-wave-like shapes.

Run `python signal_chain.py` for a self-test.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps
from scipy.fft import irfft, rfft

P_REF = 20e-6  # Pa
EPS = 1e-12


# ---------------------------------------------------------------------------
# Level and calibration
# ---------------------------------------------------------------------------

def db_spl_to_pa(level_db: float | np.ndarray) -> np.ndarray:
    """Convert dB SPL to pressure in pascals."""
    return P_REF * 10.0 ** (np.asarray(level_db) / 20.0)


def pa_to_db_spl(pressure: float | np.ndarray) -> np.ndarray:
    """Convert pressure in pascals to dB SPL."""
    return 20.0 * np.log10(np.maximum(np.abs(pressure), EPS) / P_REF)


def dbfs(x: np.ndarray, full_scale: float = 1.0) -> np.ndarray:
    """Sample values to dBFS (0 dBFS = full_scale)."""
    return 20.0 * np.log10(np.maximum(np.abs(x), EPS) / full_scale)


def calibration_offset(cal_level_db: float, cal_rms_dbfs: float | np.ndarray) -> float:
    """Return K such that dB SPL = dBFS + K."""
    return float(cal_level_db - cal_rms_dbfs)


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------

def clip_ratio(x: np.ndarray, threshold: float = 0.999) -> float:
    """Fraction of samples at or above the clipping threshold."""
    x = np.asarray(x)
    if x.size == 0:
        return 0.0
    return float(np.mean(np.abs(x) >= threshold))


def is_clipped(x: np.ndarray, threshold: float = 0.999, min_ratio: float = 1e-5) -> bool:
    return clip_ratio(x, threshold) >= min_ratio


def remove_dc(x: np.ndarray, sr: int, cutoff_hz: float = 20.0, order: int = 2) -> np.ndarray:
    """Remove DC/infrasound with a Butterworth high-pass."""
    x = np.asarray(x, dtype=np.float32)
    if x.size < 8 or cutoff_hz <= 0:
        return x - np.mean(x)
    sos = sps.butter(order, cutoff_hz / (sr / 2), btype="highpass", output="sos")
    return sps.sosfilt(sos, x).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + EPS)


def snr_estimate_db(x: np.ndarray, sr: int, noise_ms: float = 100.0) -> float:
    """Crude SNR estimate: event RMS vs. the first `noise_ms` as noise.

    This is a diagnostic, not a substitute for a labelled noise-only segment.
    """
    x = np.asarray(x, dtype=np.float64)
    n = max(1, int(noise_ms * sr / 1000))
    if x.size <= n:
        return 0.0
    noise = x[:n]
    event = x[n:]
    return float(20.0 * np.log10((rms(event) + EPS) / (rms(noise) + EPS)))


# ---------------------------------------------------------------------------
# Physical and hardware simulations
# ---------------------------------------------------------------------------

def simulate_aop_clipping(
    x: np.ndarray,
    sr: int,
    aop_db_spl: float = 130.0,
    calibration_k_db: float = 120.0,
    full_scale: float = 1.0,
) -> np.ndarray:
    """Clip a signal at a microphone's acoustic overload point.

    `calibration_k_db` is the offset such that dB SPL = dBFS + K.
    """
    x = np.asarray(x, dtype=np.float64)
    peak_dbfs = 20.0 * np.log10(max(float(np.max(np.abs(x))) / max(full_scale, EPS), EPS))
    peak_spl = peak_dbfs + calibration_k_db
    if peak_spl <= aop_db_spl:
        return x.astype(np.float32)
    # Clip in the sample domain at the sample value corresponding to the AOP.
    clip_sample = float(full_scale * 10.0 ** ((aop_db_spl - calibration_k_db) / 20.0))
    return np.clip(x, -clip_sample, clip_sample).astype(np.float32)


def simulate_microphone(
    x: np.ndarray,
    sr: int,
    low_hz: float = 80.0,
    high_hz: float = 10000.0,
    noise_snr_db: float | None = 30.0,
    gain_db: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """A simple, transparent microphone/codec-like transform."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype=np.float64)
    nyq = sr / 2.0
    low = max(20.0, min(low_hz, nyq * 0.9))
    high = max(low + 1.0, min(high_hz, nyq * 0.95))
    sos = sps.butter(2, [low / nyq, high / nyq], btype="bandpass", output="sos")
    y = sps.sosfilt(sos, x)
    if noise_snr_db is not None:
        p_signal = np.mean(y ** 2) + EPS
        p_noise = p_signal / (10.0 ** (noise_snr_db / 10.0))
        y = y + rng.normal(0.0, np.sqrt(p_noise), y.shape)
    y = y * (10.0 ** (gain_db / 20.0))
    peak = np.max(np.abs(y)) + EPS
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


def simulate_codec(
    x: np.ndarray,
    sr: int,
    agc: bool = True,
    agc_target: float = 0.2,
    agc_attack_ms: float = 5.0,
    agc_release_ms: float = 200.0,
    highpass_hz: float = 80.0,
    noise_gate_db: float | None = -60.0,
) -> np.ndarray:
    """A crude phone-codec model: AGC + high-pass + optional gate.

    This is intentionally simple. Real codecs are more complex and must be
    characterized per device.
    """
    y = remove_dc(x, sr, highpass_hz)
    if noise_gate_db is not None:
        gate = 10.0 ** (noise_gate_db / 20.0)
        y = np.where(np.abs(y) < gate, 0.0, y)
    if agc:
        # Envelope follower with attack/release, then gain toward a target RMS.
        env = np.abs(sps.hilbert(y))
        a_att = np.exp(-1.0 / max(1.0, agc_attack_ms * sr / 1000.0))
        a_rel = np.exp(-1.0 / max(1.0, agc_release_ms * sr / 1000.0))
        smooth = np.empty_like(env)
        s = 0.0
        for i, v in enumerate(env):
            coeff = a_att if v > s else a_rel
            s = coeff * s + (1.0 - coeff) * v
            smooth[i] = s
        gain = agc_target / (smooth + EPS)
        y = y * np.clip(gain, 0.1, 10.0)
    peak = np.max(np.abs(y)) + EPS
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# Synthetic gunshot waveforms
# ---------------------------------------------------------------------------

def friedlander(t: np.ndarray, peak_pa: float = 100.0, duration_s: float = 3e-3, theta_s: float = 0.3e-3) -> np.ndarray:
    """Friedlander muzzle-blast model."""
    t = np.asarray(t, dtype=np.float64)
    p = np.zeros_like(t)
    m = (t >= 0.0) & (t <= duration_s)
    p[m] = peak_pa * (1.0 - t[m] / duration_s) * np.exp(-t[m] / theta_s)
    return p


def n_wave(t: np.ndarray, peak_pa: float = 100.0, duration_s: float = 1e-3) -> np.ndarray:
    """Idealized N-wave: fast positive lobe, negative lobe, recovery."""
    t = np.asarray(t, dtype=np.float64)
    p = np.zeros_like(t)
    m = (t >= 0.0) & (t <= duration_s)
    x = t[m] / duration_s
    # Positive lobe for x < 0.5, negative lobe for x >= 0.5.
    p[m] = peak_pa * np.where(x < 0.5, 1.0 - 2.0 * x, -1.0 + 2.0 * (x - 0.5))
    return p


# ---------------------------------------------------------------------------
# Envelope and transient descriptors
# ---------------------------------------------------------------------------

def envelope(x: np.ndarray, sr: int, smooth_ms: float = 1.0) -> np.ndarray:
    """Hilbert envelope, optionally smoothed."""
    env = np.abs(sps.hilbert(np.asarray(x, dtype=np.float64)))
    n = max(1, int(smooth_ms * sr / 1000.0))
    if n > 1:
        env = sps.convolve(env, np.ones(n) / n, mode="same")
    return env


def attack_time_ms(x: np.ndarray, sr: int) -> float:
    """10% to 90% rise time of the envelope, in milliseconds."""
    env = envelope(x, sr)
    peak = float(np.max(env)) + EPS
    i90 = np.where(env >= 0.9 * peak)[0]
    if len(i90) == 0:
        return float("nan")
    i90 = int(i90[0])
    before = np.where(env[: max(i90, 1)] <= 0.1 * peak)[0]
    i10 = int(before[-1]) if len(before) else 0
    return float((i90 - i10) / sr * 1000.0)


def decay_slope_db_s(x: np.ndarray, sr: int, fit_ms: float = 300.0) -> tuple[float, float]:
    """Linear fit of the post-peak envelope in dB; returns (slope dB/s, R^2)."""
    env = envelope(x, sr)
    peak = float(np.max(env)) + EPS
    i_peak = int(np.argmax(env))
    n = max(8, int(fit_ms * sr / 1000.0))
    seg = env[i_peak : i_peak + n]
    if len(seg) < 8:
        return 0.0, 0.0
    t = np.arange(len(seg)) / sr
    db = 20.0 * np.log10(seg / peak + EPS)
    slope, intercept = np.polyfit(t, db, 1)
    pred = slope * t + intercept
    ss_res = float(np.sum((db - pred) ** 2))
    ss_tot = float(np.sum((db - db.mean()) ** 2)) + EPS
    return float(slope), float(1.0 - ss_res / ss_tot)


def crest_factor(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.max(np.abs(x)) / (rms(x) + EPS))


def kurtosis_excess(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean()
    var = np.mean((x - mu) ** 2) + EPS
    return float(np.mean((x - mu) ** 4) / var ** 2 - 3.0)


def spectral_flux(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    nperseg = max(16, min(n_fft, x.size))
    noverlap = max(0, nperseg - max(1, min(hop, nperseg - 1)))
    f, t, Z = sps.stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary=None)
    mag = np.abs(Z)
    if mag.shape[1] < 2:
        return np.zeros(max(0, mag.shape[1]), dtype=np.float32)
    flux = np.sqrt(np.sum(np.maximum(0.0, np.diff(mag, axis=1)) ** 2, axis=0))
    return flux.astype(np.float32)


def high_frequency_ratio(x: np.ndarray, sr: int, split_hz: float = 4000.0) -> float:
    x = np.asarray(x, dtype=np.float64)
    nperseg = max(16, min(1024, x.size))
    noverlap = max(0, nperseg - max(1, min(256, nperseg - 1)))
    f, _, Z = sps.stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap, boundary=None)
    power = np.mean(np.abs(Z) ** 2, axis=1)
    low = float(np.sum(power[f < split_hz])) + EPS
    high = float(np.sum(power[f >= split_hz])) + EPS
    return float(high / low)


def descriptors(x: np.ndarray, sr: int) -> dict[str, float]:
    """Small, physically meaningful descriptor set."""
    slope, r2 = decay_slope_db_s(x, sr)
    env = envelope(x, sr)
    ac = 0.0
    lag = max(1, int(0.02 * sr))
    if len(env) > lag + 1:
        with np.errstate(invalid="ignore"):
            ac = float(np.corrcoef(env[:-lag], env[lag:])[0, 1])
        if not np.isfinite(ac):
            ac = 0.0
    return {
        "attack_ms": attack_time_ms(x, sr),
        "decay_slope_db_s": slope,
        "decay_r2": r2,
        "crest_factor": crest_factor(x),
        "kurtosis_excess": kurtosis_excess(x),
        "hf_ratio": high_frequency_ratio(x, sr),
        "envelope_autocorr_lag20ms": ac,
        "snr_db": snr_estimate_db(x, sr),
        "clip_ratio": clip_ratio(x),
    }


# ---------------------------------------------------------------------------
# N-wave and TDOA
# ---------------------------------------------------------------------------

def n_wave_score(x: np.ndarray, sr: int, durations_ms: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)) -> float:
    """Normalized matched-filter score against idealized N-waves.

    A higher score means the waveform contains a positive/negative lobe pair
    resembling an N-wave. This is a diagnostic, not a calibrated detector.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    x = x / (np.linalg.norm(x) + EPS)
    best = 0.0
    for d_ms in durations_ms:
        n = max(8, int(d_ms * sr / 1000.0))
        t = np.arange(n) / sr
        tmpl = n_wave(t, peak_pa=1.0, duration_s=n / sr)
        tmpl = tmpl - tmpl.mean()
        tmpl = tmpl / (np.linalg.norm(tmpl) + EPS)
        corr = sps.correlate(x, tmpl, mode="valid")
        if corr.size:
            best = max(best, float(np.max(np.abs(corr))))
    return best


def gcc_phat(x1: np.ndarray, x2: np.ndarray, sr: int, max_delay_s: float | None = None) -> float:
    """Estimate the delay of x2 relative to x1 with GCC-PHAT (seconds)."""
    x1 = np.asarray(x1, dtype=np.float64)
    x2 = np.asarray(x2, dtype=np.float64)
    n = x1.size + x2.size
    X1 = rfft(x1, n)
    X2 = rfft(x2, n)
    R = X1 * np.conj(X2)
    R /= np.abs(R) + EPS
    cc = irfft(R, n)
    max_shift = int((max_delay_s if max_delay_s is not None else n / (2 * sr)) * sr)
    max_shift = max(1, min(max_shift, n // 2 - 1))
    cc = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    lags = np.arange(-max_shift, max_shift + 1)
    lag = int(lags[np.argmax(cc)])
    # irfft gives the correlation in the opposite sign convention for lag
    # extraction in this implementation; the self-test fixes the convention.
    return float(-lag / sr)


def tdoa_to_angle(delay_s: float, mic_spacing_m: float, speed_m_s: float = 343.0) -> float:
    """Far-field angle (radians) from a two-mic TDOA."""
    arg = np.clip(delay_s * speed_m_s / max(mic_spacing_m, EPS), -1.0, 1.0)
    return float(np.arcsin(arg))


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def _selftest() -> None:
    sr = 48000
    rng = np.random.default_rng(7)

    # Level conversions
    assert abs(pa_to_db_spl(db_spl_to_pa(94.0)) - 94.0) < 1e-6

    # Clipping detection
    x = np.ones(1000, dtype=np.float32)
    assert is_clipped(x)
    assert clip_ratio(x) > 0.99

    # AOP clipping reduces peak
    t = np.arange(int(0.01 * sr)) / sr
    blast = friedlander(t, peak_pa=db_spl_to_pa(170.0), duration_s=3e-3)
    y = simulate_aop_clipping(blast, sr, aop_db_spl=130.0, calibration_k_db=120.0)
    assert np.max(np.abs(y)) < np.max(np.abs(blast))

    # N-wave score beats a sine of similar length
    nw = 0.9 * n_wave(np.arange(int(0.002 * sr)) / sr, peak_pa=1.0, duration_s=0.002)
    sine = np.sin(2 * np.pi * 1000 * np.arange(nw.size) / sr)
    assert n_wave_score(nw, sr) > n_wave_score(sine, sr)

    # GCC-PHAT delay
    src = rng.normal(size=int(0.02 * sr))
    delay = 7
    delayed = np.concatenate([np.zeros(delay), src[:-delay]])
    est = gcc_phat(src, delayed, sr)
    assert abs(est - delay / sr) < 1.5 / sr, est

    # Descriptor sanity
    d = descriptors(nw, sr)
    assert np.isfinite(d["attack_ms"])
    assert np.isfinite(d["decay_r2"])
    assert d["clip_ratio"] == 0.0

    print("signal_chain self-test: OK")
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()})


if __name__ == "__main__":
    _selftest()
