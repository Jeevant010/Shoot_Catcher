"""Shared audio frontend for crnn010.

Training, offline evaluation and the live microphone all import this file, so
the features a model sees in the field are the ones it was trained on. NumPy,
SciPy and soundfile only: it also runs on a Raspberry Pi without librosa.
"""

from __future__ import annotations

from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal as sps
from scipy.fft import irfft, next_fast_len, rfft
from scipy.stats import kurtosis, skew

SR = 22050
WIN = int(SR * 0.750)
HOP = int(SR * 0.250)
N_FFT, STFT_HOP, N_MELS = 512, 128, 64
N_FRAMES = 1 + WIN // STFT_HOP
N_DESC = 16
EPS = 1e-9


def resample(y: np.ndarray, sr: int, target: int = SR) -> np.ndarray:
    if sr == target:
        return y.astype(np.float32)
    g = gcd(int(sr), target)
    return sps.resample_poly(y, target // g, int(sr) // g).astype(np.float32)


def load_audio(path) -> np.ndarray:
    """Read any file as mono float32 at SR."""
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(np.nan_to_num(y.mean(axis=1)), sr)


def fit_window(y: np.ndarray) -> np.ndarray:
    return y[:WIN] if len(y) >= WIN else np.pad(y, (0, WIN - len(y)))


def normalize(y: np.ndarray) -> np.ndarray:
    """Remove DC, then peak-normalize."""
    y = y - np.mean(y)
    peak = float(np.max(np.abs(y)))
    return (y / peak if peak > 1e-6 else y).astype(np.float32)


def sliding_windows(y: np.ndarray, hop: int = HOP) -> np.ndarray:
    """All windows the live detector would see, including the final partial one."""
    if len(y) <= WIN:
        return fit_window(y)[None]
    starts = list(range(0, len(y) - WIN + 1, hop))
    if starts[-1] != len(y) - WIN:
        starts.append(len(y) - WIN)
    return np.stack([y[s:s + WIN] for s in starts])


def _mel_filterbank() -> np.ndarray:
    """Slaney-normalized mel filterbank (matches librosa's default)."""
    step = np.log(6.4) / 27.0

    def to_mel(f):
        return np.where(f < 1000, f * 3 / 200, 15 + np.log(np.maximum(f, 1) / 1000) / step)

    def to_hz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp(step * (m - 15)))

    hz = to_hz(np.linspace(to_mel(np.float64(0)), to_mel(np.float64(SR / 2)), N_MELS + 2))
    ramps = hz[:, None] - np.fft.rfftfreq(N_FFT, 1 / SR)[None]
    width = np.diff(hz)[:, None]
    w = np.maximum(0, np.minimum(-ramps[:-2] / width[:-1], ramps[2:] / width[1:]))
    return w * (2.0 / (hz[2:] - hz[:-2]))[:, None]


MEL = _mel_filterbank()
_HANN = sps.windows.hann(N_FFT, sym=False)
_FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)


def stft_mag(y: np.ndarray) -> np.ndarray:
    pad = np.pad(y, N_FFT // 2)
    frames = np.lib.stride_tricks.sliding_window_view(pad, N_FFT)[::STFT_HOP]
    return np.abs(np.fft.rfft(frames * _HANN, axis=1)).T


def pcen(mag: np.ndarray) -> np.ndarray:
    """PCEN with the frozen Model 04 constants (matches librosa.pcen)."""
    alpha, delta, r, eps = 0.98, 2.0, 0.5, 1e-6
    s = (MEL @ mag) * 2.0 ** 31
    t = 0.025 * SR / STFT_HOP
    b = (np.sqrt(1 + 4 * t * t) - 1) / (2 * t * t)
    zi = np.full((1, 1), sps.lfilter_zi([b], [1, b - 1])[0])
    m, _ = sps.lfilter([b], [1, b - 1], s, axis=-1, zi=np.repeat(zi, N_MELS, axis=0))
    gain = np.exp(-alpha * (np.log(eps) + np.log1p(m / eps)))
    return (delta ** r * np.expm1(r * np.log1p(s * gain / delta))).astype(np.float32)


def physics_descriptors(y: np.ndarray, mag: np.ndarray) -> np.ndarray:
    """Sixteen transient descriptors, in the order used by crnn010.ipynb."""
    n = max(3, int(0.002 * SR))
    env = np.convolve(np.abs(sps.hilbert(y)), np.ones(n) / n, mode="same")
    peak = float(env.max()) + EPS
    i_peak = int(np.argmax(env))
    i90 = int(np.argmax(env >= 0.9 * peak))
    before = np.flatnonzero(env[:max(i90, 1)] <= 0.1 * peak)
    attack_ms = (i90 - (before[-1] if len(before) else 0)) / SR * 1000

    seg = env[i_peak:i_peak + int(0.3 * SR)]
    slope = r2 = 0.0
    if len(seg) > 8:
        t = np.arange(len(seg)) / SR
        db = 20 * np.log10(seg / peak + EPS)
        slope, icpt = np.polyfit(t, db, 1)
        r2 = 1 - np.sum((db - slope * t - icpt) ** 2) / (np.sum((db - db.mean()) ** 2) + EPS)

    peaks, _ = sps.find_peaks(env, height=0.5 * peak, distance=int(0.03 * SR))
    mel = MEL @ (mag ** 2)
    rise = np.maximum(0, np.diff(mel, axis=1))
    power = np.maximum(mag ** 2, 1e-10)
    flatness = np.mean(np.exp(np.mean(np.log(power), axis=0)) / np.mean(power, axis=0))
    col = mag.sum(axis=0)
    centroid_hz = np.mean(np.where(col > 1e-8, (_FREQS @ mag) / np.maximum(col, 1e-8), 0))
    spec = mag.mean(axis=1)
    low = spec[_FREQS < 4000].sum() + EPS
    high = spec[(_FREQS >= 4000) & (_FREQS < 10000)].sum() + EPS

    lag = int(0.020 * SR)
    a, b = env[:-lag] - env[:-lag].mean(), env[lag:] - env[lag:].mean()
    autocorr = a @ b / (np.sqrt((a @ a) * (b @ b)) + EPS)
    # Only lags below SR // 50 are used, so pad by that much, to a fast FFT size.
    n_ac = next_fast_len(len(y) + SR // 50, real=True)
    ac = irfft(np.abs(rfft(y - y.mean(), n_ac)) ** 2, n_ac)
    periodicity = np.max(ac[SR // 500:SR // 50]) / (ac[0] + EPS)

    quiet = float(np.std(y)) < 1e-6
    out = np.array([
        np.log1p(attack_ms), slope / 1000, peak / (np.sqrt(np.mean(y ** 2)) + EPS),
        env @ np.arange(len(env)) / (env.sum() + EPS) / len(env), len(peaks),
        0 if quiet else skew(y), 0 if quiet else kurtosis(y),
        np.mean(np.signbit(y[1:]) != np.signbit(y[:-1])),
        np.log1p(np.sqrt(np.mean(rise ** 2))), flatness, np.log1p(high / low),
        centroid_hz / (SR / 2), autocorr, np.log1p(low / high), r2, periodicity,
    ], dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=8.0, neginf=-8.0)


def extract(window: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One 750 ms window -> (raw PCEN [64, 130], raw descriptors [16])."""
    y = normalize(fit_window(window))
    mag = stft_mag(y)
    return pcen(mag), physics_descriptors(y, mag)
