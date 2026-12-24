"""E-1: build a source-grouped manifest from the raw recordings.

The shipped 750 ms split puts clips of the same recording in train and test.
This one separates by firearm (Samsung corpus) and by Freesound source ID
(ESC-50), and keeps two corpora completely out of training:

    edge       phone + array recordings of 4 other firearms (Kabealo et al.)
    freesound  the 300-clip gunshot / ambient / imposter benchmark

Raw audio is only read. Output: outputs/manifest.csv
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
MANIFEST = HERE / "outputs" / "manifest.csv"
FIELDS = ["path", "split", "label", "source_id", "subtype", "first_shot_s"]

VAL_GUNS = {"Glock45", "Ruger22", "WASR"}
TEST_GUNS = {"SW38SP", "Rem700", "HKUSP", "Colt1911"}
ESC_SPLIT = {"1": "train", "2": "train", "3": "train", "4": "val", "5": "test"}
ESC_CONFUSERS = {19: "thunderstorm", 21: "sneezing", 22: "clapping", 24: "coughing",
                 25: "footsteps", 30: "door_knock", 31: "mouse_click", 34: "can_opening",
                 39: "glass_breaking", 41: "chainsaw", 44: "engine", 48: "fireworks"}


def wavs(folder: Path, pattern: str) -> list[Path]:
    found = sorted(p for p in folder.glob(pattern) if not p.name.startswith("._"))
    if not found:
        raise FileNotFoundError(f"No audio matching {folder}/{pattern}")
    return found


def build(raw: Path, bench: Path) -> list[dict]:
    rows: list[dict] = []

    def add(path, split, label, source, subtype, shot=""):
        rows.append(dict(path=str(path), split=split, label=label, source_id=source,
                         subtype=subtype, first_shot_s=shot))

    for p in wavs(raw / "gun", "*_Samsung/*.wav"):
        gun = p.parent.name.removesuffix("_Samsung")
        split = "val" if gun in VAL_GUNS else "test" if gun in TEST_GUNS else "train"
        add(p, split, 1, "samsung:" + re.match(r"SA_\d+", p.name).group(), gun)

    esc = wavs(raw / "audio" / "44100", "*.wav")
    folds = defaultdict(set)
    for p in esc:
        fold, src = p.stem.split("-")[:2]
        folds[src].add(ESC_SPLIT[fold])
    for p in esc:
        fold, src, _, target = p.stem.split("-")
        if len(folds[src]) == 1:
            add(p, ESC_SPLIT[fold], 0, "freesound:" + src,
                ESC_CONFUSERS.get(int(target), "ambient"))

    # Only nine source recordings, so all of it goes to train.
    for p in wavs(raw / "sound", "*.wav"):
        add(p, "train", 0, "road:" + re.sub(r"_\d+$", "", p.stem), "road")

    # One microphone channel per recording: channels are not independent events.
    edge = raw / "edge-collected-gunshot-audio"
    with open(edge / "gunshot-audio-all-metadata.csv", newline="") as f:
        shots = {r["filename"]: r["gunshot_location_in_seconds"] for r in csv.DictReader(f)}
    seen = set()
    for p in wavs(edge, "*/*/*.wav"):
        uuid = p.name[:36]
        if uuid in seen:
            continue
        seen.add(uuid)
        try:
            shot = min(ast.literal_eval(shots.get(p.stem, "")))
        except (ValueError, SyntaxError, TypeError):
            shot = ""
        add(p, "edge", 1, "edge:" + uuid, p.parent.name, shot)

    for folder, label, subtype in (("1_gunshots", 1, "gunshot"), ("2_nongunshots", 0, "ambient"),
                                   ("3_imposters", 0, "imposter")):
        for p in wavs(bench / folder, "*.wav"):
            if p.stem not in folds:
                add(p, "freesound", label, "freesound:" + p.stem, subtype)
    return rows


def leaks(rows: list[dict]) -> list[str]:
    splits = defaultdict(set)
    for r in rows:
        splits[r["source_id"]].add(r["split"])
    return sorted(s for s, v in splits.items() if len(v) > 1)


def split_hash(rows: list[dict]) -> str:
    lines = sorted(f"{Path(r['path']).name}:{r['split']}:{r['label']}:{r['source_id']}" for r in rows)
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, default=WORKSPACE / "Data-Cleaner" / "Data")
    ap.add_argument("--bench", type=Path, default=WORKSPACE / "test_dataset")
    args = ap.parse_args()
    rows = build(args.raw, args.bench)
    if leaks(rows):
        raise SystemExit(f"Sources in more than one split: {leaks(rows)[:10]}")
    MANIFEST.parent.mkdir(exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    files = Counter((r["split"], r["label"]) for r in rows)
    sources = {k: len({r["source_id"] for r in rows if (r["split"], r["label"]) == k}) for k in files}
    print(f"{'split':<10} {'label':<8} {'files':>6} {'sources':>8}")
    for (s, l), n in sorted(files.items()):
        print(f"{s:<10} {'gunshot' if l else 'other':<8} {n:>6} {sources[(s, l)]:>8}")
    print(f"No source spans two splits. sha256 {split_hash(rows)}\nWrote {MANIFEST}")


if __name__ == "__main__":
    main()
