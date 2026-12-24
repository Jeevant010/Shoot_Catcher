# crnn010 — PostNets Bioacoustic Gunshot Detector

`crnn010` is the next-generation, **fully isolated** research workspace for the
Shoot_Catcher acoustic gunshot detection system.

The previous model (`04_Robust_CRNN_PCEN`) established a useful PCEN + CRNN
baseline, but its evidence came from a small, balanced, clip-level test set and a
synthetic microphone transform. `crnn010` starts from the physics of a gunshot,
the limits of real microphones, and an honest measurement protocol — not from a
generic spectrogram classifier.

> **Goal:** the most reliable, deployable, and scientifically defensible gunshot
> detection system we can build — for communities, for field responders, and for
> publication.

> **Read before training:** `PRIOR_WORK_AUDIT.md` explains why the current
> benchmark cannot support low-FAR or field-reliability claims. Two entries in
> the old bibliography are unverifiable and must not be cited.
> `MICROPHONES_AND_SIGNAL_PROCESSING.md` explains what the microphone and signal
> chain must look like. `DATA_COLLECTION_PROTOCOL.md` is the field protocol.

---

## Isolation contract

This folder is intentionally self-contained. Nothing here imports from
`01_1D_CNN`, `02_2D_CNN`, `03_Mic_Test`, or `04_Robust_CRNN_PCEN`, and no file
outside `crnn010/` needs to change for this work to progress.

| Rule | Meaning |
|---|---|
| **No parent imports** | All feature code, models, and utilities live in the notebook or in this folder. |
| **Read-only data access** | Training data is read from `../Data/SPLIT_DATASET_750MS` (or `GUNSHOT_DATA_ROOT`). It is never modified. |
| **Artifacts stay here** | Checkpoints, logs, figures, and exports go under `crnn010/outputs/` (git-ignored). |
| **No retro-edits** | Experiments are additive. Prior models and reports remain untouched. |
| **Portable** | The notebook runs from a fresh environment with `requirements.txt` only. |

---

## Layout

```
crnn010/
├── README.md                            # this file — mission, isolation, quickstart
├── PRIOR_WORK_AUDIT.md                  # what the old evidence does/doesn't show
├── MICROPHONES_AND_SIGNAL_PROCESSING.md # physics, mics, DSP, equations, limits
├── DATA_COLLECTION_PROTOCOL.md          # calibrated live-fire/confuser protocol
├── ARCHITECTURE.md                      # PostNets-Bio v0.1/v1 design, math, shapes
├── BRAINSTORM.md                        # hypotheses, confusers, ideas, risks
├── EXPERIMENTS.md                       # experiment ledger, gates, naming, reporting
├── RELATED_WORK_MAP.md                  # claim → verified reference map for the paper
├── REFERENCE_AUDIT_EVIDENCE.md          # exact Crossref checks behind the audit
├── PAPER_PLAN.md                        # defensible contributions, figures, venue fit
├── references_foundational.bib          # verified acoustics/mic/DSP bibliography
├── signal_chain.py                      # reference DSP: calibration, AOP, N-wave, GCC-PHAT
├── signal_chain_lab.ipynb               # hands-on teaching lab (no dataset needed)
├── crnn010.ipynb                        # notebook-first implementation
├── requirements.txt                     # isolated environment
├── configs/
│   └── baseline.yaml                    # frozen v0.1 configuration
└── outputs/                             # git-ignored: models, logs, figures, metrics
```

---

## Quickstart

```bash
cd Shoot_Catcher/crnn010
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python signal_chain.py          # reference DSP self-test
jupyter lab crnn010.ipynb
```

Optional environment variable when the dataset lives elsewhere:

```bash
export GUNSHOT_DATA_ROOT=/absolute/path/to/SPLIT_DATASET_750MS
```

### Train, evaluate, listen

```bash
python build_manifest.py               # source-grouped split (E-1)
python train.py --prepare              # cache features, about 2 minutes
python train.py                        # E1: with physics descriptors
python train.py --no-descriptors       # E0: PCEN stream only
python train.py --eval-04              # old Model 04, scored the same way

python live_mic.py --check             # is the microphone healthy?
python live_mic.py                     # live detection, newest run
python live_mic.py --model 04          # live detection, old model
python live_mic.py --file clip.wav     # same pipeline on a recording
python -m unittest test_crnn010        # quick checks
```

`features.py` is the only frontend: training, evaluation and the microphone all
use it. `live_mic.py` captures with ALSA's `arecord`, so it needs no PortAudio.
Model 04 is only read, as a reference; nothing outside `crnn010/` changes.

`build_manifest.py` reads the raw audio in `../../Data-Cleaner/Data` and
`../../test_dataset` (`--raw`, `--bench` to override), not the old 750 ms split.

### Before you train with the notebook

The shipped split has 22 negative test clips. The smallest non-zero false-alarm
rate it can measure is **1/22 = 4.5%**. It cannot support a 1% or 0.1% FAR claim.
The `source_group` column is also effectively per-clip, not per-recording, so the
"GroupKFold" is not a source split.

Do this first:

1. Rebuild the manifest with `source_id` grouping and verify zero leakage.
2. Read `PRIOR_WORK_AUDIT.md` and retire the invalid citations.
3. Read `MICROPHONES_AND_SIGNAL_PROCESSING.md` before trusting any phone/laptop
   recording.
4. Use `DATA_COLLECTION_PROTOCOL.md` for the first real campaign.
5. Only then run `QUICK_MODE=False` and report recall@FAR with confidence
   intervals.

---

## What is new compared with Model 04

| Axis | Model 04 (CRNN-PCEN) | crnn010 (PostNets-Bio) |
|---|---|---|
| Frontend | Log-Mel + PCEN | Cochleagram + PCEN + **bioacoustic descriptor stream** |
| Input evidence | Spectro-temporal texture | Texture **plus** transient physics (onset, N-wave, decay) |
| Temporal model | 2×Conv2D → Bi-GRU | Multi-scale separable CNN → **Bi-GRU + temporal attention** |
| Task | Binary gunshot | Binary + **auxiliary physics heads** (when labels exist) |
| Negative mining | Random non-gun | **Hard-confuser curriculum** (fireworks, backfire, hammer, door slam, thunder) |
| Calibration | None | Temperature scaling + reported ECE |
| Deployment | Post-hoc INT8 | **QAT-aware, streaming-first** design |

Model 04 remains the reproducible baseline. `crnn010` must beat it on
recall-at-fixed-FAR, cross-dataset generalization, and calibration before it is
allowed to replace it.

---

## Roadmap

| Stage | Deliverable | Gate |
|---|---|---|
| **v0.1** | Self-contained BioCRNN baseline in the notebook | Reproduces Model 04 on the held-out split |
| **v0.2** | Hard-negative mining + physics descriptors | +5 pp recall at ≤1% FAR on confusers |
| **v0.3** | Dual-stream waveform + cochleagram | Better N-wave/impulse separation |
| **v0.4** | Auxiliary heads + calibration + QAT | ECE < 0.05, INT8 drop < 1 pp |
| **v1.0** | Cross-dataset + edge field validation | Paper-ready evidence |

---

## Scientific principles

1. **Physics before parameters.** A gunshot is an impulsive muzzle blast, often
   followed by a ballistic N-wave and reverberation. The frontend must expose
   those structures explicitly.
2. **Bioacoustics before fashion.** Cochlear compression, adaptation, and
   multi-resolution processing are used because they are robust to distance and
   microphone mismatch — not because they are novel.
3. **Hard negatives define the system.** Recall is cheap; reliable rejection of
   fireworks, backfires, hammers, and door slams is the real problem.
4. **Every claim is measured.** No architecture survives without an ablation on
   a leakage-free split.
5. **The field is the final test.** A model that only wins on a lab split is a
   hypothesis, not a detector.

---

## Reading order

1. `PRIOR_WORK_AUDIT.md` — what is broken and why.
2. `MICROPHONES_AND_SIGNAL_PROCESSING.md` — the physics and the chain.
3. `signal_chain_lab.ipynb` — see the limits numerically.
4. `DATA_COLLECTION_PROTOCOL.md` — how to get real data.
5. `ARCHITECTURE.md` — the model, only after the first four.
6. `EXPERIMENTS.md` — how to prove it.
7. `BRAINSTORM.md` — what to try next.
8. `PAPER_PLAN.md` — how to write it without overclaiming.

---

## Branch

Development happens on the `post-nets` branch. `main` and prior experiment
branches are left untouched.
