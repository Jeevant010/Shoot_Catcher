"""Train and evaluate PostNets-Bio v0.1 on the source-grouped manifest.

    python build_manifest.py
    python train.py --prepare            # cache features once
    python train.py                      # with physics descriptors
    python train.py --no-descriptors     # ablation
    python train.py --eval-04            # score the old Model 04 the same way

Files are scored as the live detector hears them: 750 ms windows every 250 ms,
and the file score is the highest window. The threshold is chosen on `val`
(at most 1% of negative files flagged) and then used unchanged everywhere else.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import subprocess
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import signal as sps

import features as F
from build_manifest import MANIFEST, leaks, split_hash
from detector import HERE, RUNS, Detector, score_features, standardize

CACHE = HERE / "outputs" / "cache"
EVAL_SPLITS = ("val", "test", "edge", "freesound")
TARGET_FAR = 0.01


# --- feature cache ----------------------------------------------------------

def simulate_mic(y: np.ndarray, rng) -> np.ndarray:
    """Band-limit, soft-clip and add noise (same ranges as crnn010.ipynb)."""
    band = [rng.uniform(150, 350), rng.uniform(6000, 9000)]
    y = sps.sosfilt(sps.butter(2, band, "bandpass", fs=F.SR, output="sos"), y)
    limit = rng.uniform(0.60, 0.95) * (np.max(np.abs(y)) + F.EPS)
    y = np.tanh(np.clip(y, -limit, limit) / limit * rng.uniform(1, 2))
    noise = np.sqrt(np.mean(y ** 2) / 10 ** (rng.uniform(15, 30) / 10))
    return y + rng.normal(0, noise + F.EPS, len(y))


def window_at(y: np.ndarray, center: int, rng) -> np.ndarray:
    """Window with `center` at a random position, so position is not a cue."""
    start = center - int(rng.uniform(0.05, 0.75) * F.WIN)
    return F.fit_window(np.pad(y, (F.WIN, F.WIN))[start + F.WIN:])


def shot_sample(row: dict, y: np.ndarray) -> int:
    return int(float(row["first_shot_s"]) * F.SR) if row["first_shot_s"] else int(np.argmax(np.abs(y)))


def train_windows(job):
    row, noise_path, seed = job
    rng = np.random.default_rng([seed, zlib.crc32(row["path"].encode())])
    y = F.load_audio(row["path"])
    label = int(row["label"])
    center = shot_sample(row, y)
    out = [(window_at(y, center, rng), label), (simulate_mic(window_at(y, center, rng), rng), label)]
    if label:
        shot = F.normalize(window_at(y, center, rng))
        noise = F.load_audio(noise_path)
        noise = F.normalize(window_at(noise, int(rng.integers(len(noise))), rng))
        level = np.sqrt(np.mean(shot ** 2) / (np.mean(noise ** 2) + F.EPS))
        out.append((shot + noise * level * 10 ** (-rng.uniform(5, 20) / 20), 1))
        # Same microphone, no shot yet: the model must not learn the device.
        pre = y[:center - int(0.05 * F.SR)] if center > int(0.05 * F.SR) else y[:0]
        if len(pre) >= F.WIN:
            out += [(pre[-F.WIN:], 0), (simulate_mic(pre[-F.WIN:], rng), 0)]
    else:
        out.append((window_at(y, int(rng.integers(len(y))), rng), 0))
    return [(*F.extract(w), lab) for w, lab in out]


def eval_windows(row):
    """kind: 1 = window can contain the event, 0 = ends before the first shot."""
    y = F.load_audio(row["path"])
    wins = F.sliding_windows(y)
    kind = np.ones(len(wins), np.int8)
    # Freesound clips can hold several shots, so nothing in them is surely shot-free.
    if int(row["label"]) and row["split"] != "freesound":
        ends = np.minimum(np.arange(len(wins)) * F.HOP + F.WIN, len(y))
        kind[ends < shot_sample(row, y) - int(0.05 * F.SR)] = 0
    return [(*F.extract(w), k) for w, k in zip(wins, kind)]


def prepare(rows: list[dict], splits: list[str], workers: int, seed: int = 0) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    noise = [r["path"] for r in rows if r["split"] == "train" and r["label"] == "0"]
    with ProcessPoolExecutor(workers) as pool:
        for split in splits:
            t0 = time.time()
            part = [r for r in rows if r["split"] == split]
            if split == "train":
                jobs = [(r, noise[rng.integers(len(noise))], seed) for r in part]
                results = pool.map(train_windows, jobs, chunksize=16)
            else:
                results = pool.map(eval_windows, part, chunksize=8)
            P, D, K, I = [], [], [], []
            for i, res in enumerate(results):
                for p, d, k in res:
                    P.append(p.astype(np.float16)); D.append(d); K.append(k); I.append(i)
            np.save(CACHE / f"{split}_pcen.npy", np.stack(P))
            np.savez(CACHE / f"{split}_meta.npz", desc=np.stack(D), kind=np.int8(K),
                     index=np.int32(I), split_hash=split_hash(rows))
            print(f"{split}: {len(part)} files, {len(P)} windows, {time.time() - t0:.0f}s", flush=True)


def load_cache(split: str, expect: str):
    meta = np.load(CACHE / f"{split}_meta.npz")
    if str(meta["split_hash"]) != expect:
        raise SystemExit("Feature cache is from another manifest. Run train.py --prepare.")
    return np.load(CACHE / f"{split}_pcen.npy", mmap_mode="r"), meta["desc"], meta["kind"], meta["index"]


# --- metrics ----------------------------------------------------------------

def threshold_at_far(neg: np.ndarray, far: float = TARGET_FAR) -> float:
    """Lowest threshold (score >= t) that flags at most `far` of the negatives."""
    allowed = int(np.floor(far * len(neg)))
    return float(np.nextafter(np.sort(neg)[::-1][allowed], np.inf, dtype=np.float32))


def rate_ci(hit: np.ndarray, source: np.ndarray, n: int = 1000) -> dict:
    """Rate with a 95% bootstrap interval that resamples whole sources."""
    _, idx = np.unique(source, return_inverse=True)
    hits, total = np.bincount(idx, hit.astype(float)), np.bincount(idx).astype(float)
    pick = np.random.default_rng(0).integers(len(total), size=(n, len(total)))
    boot = hits[pick].sum(1) / total[pick].sum(1)
    return dict(rate=float(hit.mean()), ci95=[float(v) for v in np.percentile(boot, [2.5, 97.5])],
                hits=int(hit.sum()), n=int(len(hit)), sources=int(len(total)))


def file_scores(prob, kind, file, n_files):
    s = np.zeros(n_files, np.float32)
    np.maximum.at(s, file[kind == 1], prob[kind == 1])
    return s


def evaluate(det: Detector, rows: list[dict], h: str) -> dict:
    from sklearn.metrics import average_precision_score

    scored = {}
    for split in EVAL_SPLITS:
        P, D, kind, file = load_cache(split, h)
        part = [r for r in rows if r["split"] == split]
        prob = det.score_features(P, D)
        scored[split] = (part, prob, kind, file, file_scores(prob, kind, file, len(part)))

    part, _, _, _, s = scored["val"]
    y = np.array([int(r["label"]) for r in part])
    thr = threshold_at_far(s[y == 0])
    out = {"threshold": thr, "threshold_rule": f"val file FAR <= {TARGET_FAR:.0%}", "splits": {}}
    for split, (part, prob, kind, file, s) in scored.items():
        y = np.array([int(r["label"]) for r in part])
        src = np.array([r["source_id"] for r in part])
        sub = np.array([r["subtype"] for r in part])
        res = {"recall": rate_ci(s[y == 1] >= thr, src[y == 1]),
               "recall_by_type": {t: float(np.mean(s[(y == 1) & (sub == t)] >= thr))
                                  for t in sorted(set(sub[y == 1]))}}
        res["at_0.5"] = {"recall": float(np.mean(s[y == 1] >= 0.5))}
        if (y == 0).any():
            res["at_0.5"]["file_far"] = float(np.mean(s[y == 0] >= 0.5))
            res["file_far"] = rate_ci(s[y == 0] >= thr, src[y == 0])
            res["average_precision"] = float(average_precision_score(y, s))
            res["false_alarms_by_type"] = {
                t: f"{int(np.sum(s[(y == 0) & (sub == t)] >= thr))}/{int(np.sum((y == 0) & (sub == t)))}"
                for t in sorted(set(sub[y == 0]))}
        pre = kind == 0
        if pre.any():
            res["preshot_window_far"] = rate_ci(prob[pre] >= thr, src[file[pre]])
        out["splits"][split] = res
    return out


def summarize(name: str, m: dict) -> None:
    print(f"\n{name}  threshold {m['threshold']:.4f} ({m['threshold_rule']})")
    for split, r in m["splits"].items():
        line = f"  {split:<10}"
        for key, label in (("recall", "recall"), ("file_far", "files falsely flagged"),
                           ("preshot_window_far", "pre-shot windows flagged")):
            if key in r:
                v = r[key]
                line += f" | {label} {v['rate']:.1%} [{v['ci95'][0]:.1%}, {v['ci95'][1]:.1%}] n={v['n']}"
        print(line)
        print(f"  {'':<10} | at 0.5: " + ", ".join(f"{k} {v:.1%}" for k, v in r["at_0.5"].items()))


# --- model ------------------------------------------------------------------

def build_model(descriptors: bool = True):
    from tensorflow import keras
    from tensorflow.keras import layers as L

    coch = L.Input((F.N_MELS, F.N_FRAMES, 1), name="cochleagram")
    x = L.ReLU()(L.BatchNormalization()(L.Conv2D(32, 3, padding="same", use_bias=False)(coch)))
    for ch in (64, 128):
        x = L.SeparableConv2D(ch, 3, padding="same", use_bias=False)(x)
        x = L.ReLU()(L.BatchNormalization()(x))
        s = L.Dense(ch // 8, activation="relu")(L.GlobalAveragePooling2D()(x))
        x = L.Multiply()([x, L.Reshape((1, 1, ch))(L.Dense(ch, activation="sigmoid")(s))])
        x = L.MaxPooling2D(2)(x)
    x = L.Reshape((F.N_FRAMES // 4, 128))(L.AveragePooling2D((F.N_MELS // 4, 1))(x))
    x = L.Bidirectional(L.GRU(64, return_sequences=True, dropout=0.1))(x)
    attention = L.Softmax(axis=1, name="attention")(L.Dense(1)(x))
    x = L.Flatten()(L.Dot(axes=1)([attention, x]))
    x = L.Dropout(0.3)(L.Dense(96, activation="relu")(x))
    inputs = coch
    if descriptors:
        desc = L.Input((F.N_DESC,), name="physics_descriptors")
        d = L.Dense(32, activation="relu")(L.BatchNormalization()(L.Dense(32, activation="relu")(desc)))
        x, inputs = L.Concatenate()([x, d]), [coch, desc]
    x = L.Dropout(0.4)(L.Dense(128, activation="relu")(x))
    out = L.Dense(1, activation="sigmoid", name="gunshot")(x)
    return keras.Model(inputs, out, name="PostNetsBio_v0_1")


def train(rows: list[dict], h: str, args) -> None:
    import tensorflow as tf
    from sklearn.metrics import average_precision_score
    from tensorflow import keras

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    keras.utils.set_random_seed(args.seed)
    use_desc = not args.no_descriptors
    tag = ("E1_descriptors" if use_desc else "E0_pcen_only") + f"_s{args.seed}"
    run = RUNS / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}"
    run.mkdir(parents=True)

    P, D, y, _ = load_cache("train", h)
    P = np.asarray(P, np.float32)
    stats = dict(pcen_mean=float(P.mean()), pcen_std=float(P.std()),
                 desc_mean=D.mean(0).tolist(), desc_std=(D.std(0) + 1e-6).tolist())
    (run / "stats.json").write_text(json.dumps(stats, indent=2))
    X, Xd = standardize(P, D, stats)
    del P
    x = [X, Xd] if use_desc else X
    pos = float(y.mean())

    vP, vD, vk, vf = load_cache("val", h)
    vy = np.array([int(r["label"]) for r in rows if r["split"] == "val"])

    class FileAP(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            prob = score_features(self.model, stats, vP, vD)
            logs["val_file_ap"] = float(average_precision_score(vy, file_scores(prob, vk, vf, len(vy))))
            print(f"epoch {epoch + 1}: loss {logs['loss']:.4f} val_file_ap {logs['val_file_ap']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    model = build_model(use_desc)
    # Keras enables XLA by default; on CPU it makes this model about 2.5x slower.
    model.compile(keras.optimizers.Adam(1e-3), keras.losses.BinaryFocalCrossentropy(gamma=2.0),
                  jit_compile=False)
    t0 = time.time()
    hist = model.fit(
        x, y.astype(np.float32), batch_size=64, epochs=args.epochs, verbose=0,
        class_weight={0: 0.5 / (1 - pos), 1: 0.5 / pos},
        callbacks=[FileAP(),
                   keras.callbacks.ReduceLROnPlateau("val_file_ap", mode="max", factor=0.5, patience=2),
                   keras.callbacks.EarlyStopping("val_file_ap", mode="max", patience=5,
                                                 restore_best_weights=True)])
    model.save(run / "model.keras")
    m = evaluate(Detector(run), rows, h)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True)
    m.update(run=run.name, seed=args.seed, descriptors=use_desc, parameters=model.count_params(),
             epochs=len(hist.history["loss"]), train_windows=len(y), split_sha256=h,
             commit=commit.stdout.strip(), train_seconds=round(time.time() - t0),
             val_file_ap=max(hist.history["val_file_ap"]))
    (run / "metrics.json").write_text(json.dumps(m, indent=2))
    summarize(run.name, m)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true", help="cache features, then exit")
    ap.add_argument("--splits", nargs="+", choices=("train",) + EVAL_SPLITS,
                    default=("train",) + EVAL_SPLITS, help="splits to --prepare")
    ap.add_argument("--eval-04", action="store_true", help="evaluate Model 04, then exit")
    ap.add_argument("--no-descriptors", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0, help="TensorFlow threads (0 = all cores)")
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = ap.parse_args()
    if not MANIFEST.exists():
        raise SystemExit("Run build_manifest.py first.")
    with open(MANIFEST, newline="") as f:
        rows = list(csv.DictReader(f))
    if leaks(rows):
        raise SystemExit("Manifest leaks sources between splits; rebuild it.")
    h = split_hash(rows)
    if args.prepare:
        prepare(rows, args.splits, args.workers)
    elif args.eval_04:
        m = evaluate(Detector("04"), rows, h)
        out = RUNS / "model04_reference"
        out.mkdir(parents=True, exist_ok=True)
        (out / "reference_metrics.json").write_text(json.dumps({**m, "split_sha256": h}, indent=2))
        summarize("Model 04", m)
    else:
        train(rows, h, args)


if __name__ == "__main__":
    main()
