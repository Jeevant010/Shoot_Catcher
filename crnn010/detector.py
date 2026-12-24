"""Load a trained model and score 750 ms windows. Used by train.py and live_mic.py."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import features as F

HERE = Path(__file__).resolve().parent
RUNS = HERE / "outputs" / "runs"
MODEL04 = HERE.parent / "04_Robust_CRNN_PCEN" / "output"


def standardize(p: np.ndarray, d: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip((p - stats["pcen_mean"]) / stats["pcen_std"], -8, 8).astype(np.float32)
    d = np.clip((d - np.float32(stats["desc_mean"])) / np.float32(stats["desc_std"]), -8, 8)
    return p[..., None], d.astype(np.float32)


def score_features(model, stats: dict, p: np.ndarray, d: np.ndarray, batch: int = 256) -> np.ndarray:
    out = []
    for i in range(0, len(p), batch):
        x = standardize(p[i:i + batch], d[i:i + batch], stats)
        x = list(x) if len(model.inputs) == 2 else x[0]
        out.append(np.asarray(model.predict_on_batch(x)).reshape(-1))
    return np.concatenate(out)


def latest_run() -> Path:
    runs = sorted(RUNS.glob("*/metrics.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError("No trained crnn010 run found. Run train.py first, or use --model 04.")
    return runs[-1].parent


class Detector:
    """`Detector("04")` is the old CRNN-PCEN; otherwise pass a run directory."""

    def __init__(self, which: str | Path = "latest"):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from tensorflow import keras

        self.threshold = 0.5
        if str(which) == "04":
            class BatchNorm(keras.layers.BatchNormalization):
                def __init__(self, **kw):
                    for k in ("renorm", "renorm_clipping", "renorm_momentum"):
                        kw.pop(k, None)
                    super().__init__(**kw)

            self.name = "Model 04"
            self.model = keras.models.load_model(
                MODEL04 / "crnn_pcen_best.h5", compile=False,
                custom_objects={"BatchNormalization": BatchNorm})
            s = json.loads((MODEL04 / "pcen_stats.json").read_text())
            self.stats = dict(pcen_mean=s["mean"], pcen_std=s["std"],
                              desc_mean=[0.0] * F.N_DESC, desc_std=[1.0] * F.N_DESC)
        else:
            run = latest_run() if str(which) == "latest" else Path(which)
            self.name = run.name
            self.model = keras.models.load_model(run / "model.keras", compile=False)
            self.stats = json.loads((run / "stats.json").read_text())
            if (run / "metrics.json").exists():
                self.threshold = json.loads((run / "metrics.json").read_text())["threshold"]

    def score_features(self, p: np.ndarray, d: np.ndarray) -> np.ndarray:
        return score_features(self.model, self.stats, p, d)

    def score(self, windows: np.ndarray) -> np.ndarray:
        feats = [F.extract(w) for w in windows]
        return self.score_features(np.stack([f[0] for f in feats]), np.stack([f[1] for f in feats]))
