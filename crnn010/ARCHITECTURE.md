# PostNets-Bio — Architecture Specification

**Version:** 0.1 (baseline) → 1.0 (target)
**Branch:** `post-nets`
**Status:** design frozen for v0.1 implementation; v1 remains open for ablation.

---

## 0. Prerequisites

This document assumes the reader has read:

- `PRIOR_WORK_AUDIT.md` — the current benchmark cannot support low-FAR claims;
- `MICROPHONES_AND_SIGNAL_PROCESSING.md` — the microphone and signal chain;
- `DATA_COLLECTION_PROTOCOL.md` — how to obtain calibrated real audio.

If the microphone clips, the AGC is enabled, or the negative set is too small to
resolve the target FAR, no architecture below will save the result. Architecture
is downstream of measurement.

---

## 1. Design thesis

A gunshot is not a generic "loud sound". It is a short, high-energy physical
event with a recognizable envelope:

```
muzzle blast  →  ballistic N-wave / shock  →  room or terrain reverberation
   (impulse)          (if supersonic)                (decay tail)
```

Most audio classifiers learn the *texture* of a spectrogram. That is enough on a
clean benchmark and fragile in the field. PostNets-Bio adds three things:

1. **A cochlear-style frontend** that compresses dynamic range and adapts to
   background noise (PCEN), so a gunshot remains detectable across gain and
   background changes. This helps with level adaptation; it does **not** undo
   clipping, codec AGC, wind, or a microphone that overloaded.
2. **An explicit transient/physics stream** that measures onset sharpness,
   N-wave asymmetry, crest factor, and decay slope — the invariants that separate
   a gunshot from a door slam or a firework.
3. **A multi-scale temporal backbone** that sees both the 5 ms attack and the
   500 ms reverberation tail.

The network is a *decision system*, not a spectrogram classifier. The target is
**recall at a fixed, very low false-alarm rate** on hard confusers.

---

## 2. Acoustic priors the model must respect

| Cue | Physical origin | Why it discriminates |
|---|---|---|
| Sharp attack (< 10 ms) | Explosive deflagration at the muzzle | Fireworks also impulsive; thunder is slower |
| Broadband spectrum (0.2–8 kHz) | Shock and muzzle gas expansion | Speech/music are band-limited |
| N-wave asymmetry | Supersonic projectile shock | Rare in environmental sounds; strongest physics cue |
| Double transient / echo | Muzzle blast + ground/terrain reflection | Helps in open fields, confuses in cities |
| Exponential decay tail | Reverberation and absorption | Door slams decay faster and narrower |
| High crest factor + kurtosis | Impulsiveness | Separates impulsive vs sustained |
| Spectral flux spike | Sudden spectral change | Separates onsets from steady noise |

**Hard confusers to target from day one:** fireworks, backfire/car exhaust,
hammer/construction, door slam, thunder, balloon pop, gunshot in TV/film audio,
crowd cheering, motorcycle engine, pneumatic nail gun.

---

## 3. Bioacoustic frontend

### 3.1 Cochlear filterbank

A gammatone filter models the basilar-membrane impulse response:

$$
g(t) = t^{\,n-1} \, e^{-2\pi b t} \cos(2\pi f_c t + \phi), \quad t \ge 0
$$

with order $n=4$ and bandwidth from the equivalent rectangular bandwidth:

$$
\text{ERB}(f) = 24.7\left(4.37\frac{f}{1000} + 1\right).
$$

Filters are spaced on the ERB scale between 60 Hz and $0.5 f_s$ (≈11 kHz at
22.05 kHz). The result is a **cochleagram** $C[f,t]$: 64 channels × time frames.

> **v0.1 implementation note:** the notebook uses a Slaney-normalized Mel
> filterbank (the same family as Model 04) as a numerically stable stand-in.
> A true gammatone filterbank is a v0.2 ablation, not a prerequisite.

### 3.2 PCEN sensory adaptation

Per-Channel Energy Normalization supplies short-term automatic gain control:

$$
M[f,t] = (1-b)M[f,t-1] + b\,S[f,t],
$$

$$
P[f,t] = \left(\frac{S[f,t]}{(\epsilon + M[f,t])^\alpha} + \delta\right)^{r} - \delta^{r}.
$$

Frozen baseline values (must match Model 04 for a fair comparison):
$b \approx 0.2068$ (25 ms time constant), $\alpha = 0.98$, $\delta = 2.0$,
$r = 0.5$, $\epsilon = 10^{-6}$, followed by z-score with training-set
statistics.

### 3.3 Multi-resolution context

Two views of the same clip:

- **Fine view** — 25 ms window / 10 ms hop: attack shape and micro-transients.
- **Coarse view** — 100 ms window / 25 ms hop: decay slope and background.

v0.1 uses the fine view only. v0.3 fuses both (shared encoder, cross-attention or
simple concatenation after temporal alignment).

### 3.4 Physics descriptor stream

Sixteen scalar descriptors per clip, all normalized with training statistics:

| Group | Descriptors |
|---|---|
| Envelope | attack time, decay slope (dB/s), crest factor, temporal centroid, impulse count |
| Distribution | waveform skewness, kurtosis, peak-to-RMS, zero-crossing rate |
| Spectrum | spectral flux peak, spectral flatness, high-frequency ratio (4–8 kHz / 0–4 kHz), spectral centroid |
| Structure | lag-1 autocorrelation of envelope, decay-fit $R^2$, low/high band energy ratio, harmonicity proxy |

They are cheap, interpretable, and force the network to see physics the CNN can
otherwise ignore.

---

## 4. PostNets-Bio v0.1 (implemented in the notebook)

```
cochleagram (64×T×1) ──► Conv2D stem ──► 2× separable conv blocks
                                             │
                                       frequency pooling
                                             │
                                        reshape (T, F)
                                             │
                                       Bi-GRU (64) ──► temporal attention
                                                             │
                                                          Dense 96
                                                             │
descriptors (16) ──► MLP (32) ───────────────────────────────┤
                                                             ▼
                                                    concat (96+32)
                                                             │
                                                     Dense 128 → Dropout
                                                             │
                                              sigmoid gunshot probability
```

v0.1 is deliberately conservative: it reproduces Model 04's training protocol
and adds the descriptor stream. If it does not beat Model 04, the physics
features are not earning their place and must be revised before adding
complexity.

### 4.1 Tensor shapes (750 ms, 22.05 kHz)

| Stage | Shape |
|---|---|
| Cochleagram input | `(B, 64, 130, 1)` |
| Stem 3×3, 32 | `(B, 64, 130, 32)` |
| Block 1: DW 3×3 + PW, pool (2,2) | `(B, 32, 65, 64)` |
| Block 2: DW 3×3 + PW, pool (2,2) | `(B, 16, 32, 128)` |
| Frequency pooling | `(B, 32, 2048)` |
| Bi-GRU 64 | `(B, 32, 128)` |
| Temporal attention | `(B, 128)` |
| Post-attention Dense 96 | `(B, 96)` |
| Descriptor MLP | `(B, 32)` |
| Fusion | `(B, 128)` |
| Head | `(B, 1)` |

Target budget: **< 250 K parameters**, **< 40 MMAC per 750 ms window** before
quantization.

---

## 5. PostNets-Bio v1.0 (target)

Three encoders, one decision.

```mermaid
flowchart LR
    A["Raw waveform<br/>22.05 kHz"] --> B["Cochleagram<br/>gammatone + PCEN"]
    A --> C["Waveform stream<br/>multi-scale 1D conv / SincNet"]
    A --> D["Physics descriptors"]
    B --> E["2D separable CNN<br/>frequency-aware"]
    C --> F["1D CNN<br/>N-wave / attack"]
    D --> G["MLP"]
    E --> H["Bi-GRU + attention"]
    F --> H
    G --> I["Fusion"]
    H --> I
    I --> J["Shared trunk"]
    J --> K["Gunshot head"]
    J --> L["Impulsive head"]
    J --> M["Muzzle-blast head"]
    J --> N["Confuser-type head"]
    J --> O["Distance bucket"]
```

### 5.1 Stream A — cochleagram encoder

Depthwise-separable 2D convolutions with asymmetric frequency pooling, so time
resolution is preserved for the GRU. Optional squeeze-and-excitation on the
frequency axis. No aggressive global pooling before the recurrent layer.

### 5.2 Stream B — waveform encoder

Multi-scale 1D convolutions (kernel widths ≈ 80, 200, 400 samples → 3.6, 9, 18 ms)
followed by residual blocks. This stream sees the N-wave directly and is the
main defense against confusers that look impulsive in a spectrogram but have the
wrong waveform symmetry. An optional SincNet first layer learns band-pass
filters end-to-end.

### 5.3 Fusion and temporal model

Concatenate per-frame features from A and B, project to 128, then run a
2-layer Bi-GRU (or a causal TCN for streaming). Add a learned temporal attention
pool that is biased toward the attack region:

$$
a_t = \text{softmax}\left(w^\top \tanh(W h_t + b)\right), \quad
z = \sum_t a_t h_t.
$$

The attention map is logged for every false positive; it is a debugging tool,
not just a pooling trick.

### 5.4 Auxiliary heads

Auxiliary supervision is used only where labels exist. Missing labels are masked
(zero loss contribution), never imputed.

| Head | Label source | Purpose |
|---|---|---|
| Gunshot | binary split | primary objective |
| Impulsive | derived or annotated | learn transient concept |
| Muzzle blast | annotated subset | separate blast from shock |
| Confuser type | dataset taxonomy | hard-negative structure |
| Distance bucket | metadata / synthetic gain | invariance to propagation |

### 5.5 Loss

$$
\mathcal{L} = \mathcal{L}_{\text{focal-BCE}}^{\text{gunshot}}
+ \lambda_1 \mathcal{L}_{\text{impulsive}}
+ \lambda_2 \mathcal{L}_{\text{confuser-CE}}
+ \lambda_3 \mathcal{L}_{\text{distance}}.
$$

Focal loss ($\gamma = 2$) handles the extreme negative-to-positive imbalance of
field audio. Auxiliary weights are tuned only on validation, never on test.

---

## 6. Training protocol

1. **Leakage-free grouping.** Split by source recording / YouTube video /
   dataset origin, not by random clip. The same event must never appear in both
   train and test. `GroupKFold` by extracted source group is the default.
2. **Balanced evaluation is not enough.** Report recall at 0.1%, 1%, and 5%
   false-alarm rate, plus AUC-PR and per-confuser recall.
3. **Hard-negative curriculum.**
   - Stage 1: train on the balanced set.
   - Stage 2: mine top-$k$ false positives from the confuser pool and oversample
     them at 2–4×.
   - Stage 3: fine-tune with a lower learning rate on the hardest 10%.
4. **Augmentation.** PCEN and mic simulation (bandpass, saturation, noise, gain),
   random gain, time shift, SpecAugment (time/frequency masks), background
   mixing at 5–20 dB SNR, and RIR convolution where available. Mixup is applied
   in feature space, not to labels across classes.
5. **Reproducibility.** Every run writes config, git commit, seed, split hash,
   and metrics to `outputs/runs/<run_id>/`. The notebook is a view; the run
   directory is the evidence.

---

## 7. Calibration and uncertainty

- **Temperature scaling** on the validation set; report ECE and reliability
  diagrams alongside AUC.
- **Deep ensemble** of 3–5 seeds for the deployment candidate; report mean and
  disagreement.
- A clip is escalated to "uncertain" when ensemble disagreement exceeds a
  threshold. In a real system this is better than a confident wrong answer.

---

## 8. Edge deployment

| Constraint | Target |
|---|---|
| Model size (INT8) | < 300 KB |
| Per-window compute | < 40 MMAC |
| Latency (750 ms window, 250 ms hop) | < 50 ms on Raspberry Pi 4 CPU |
| Memory (streaming) | < 2 MB |
| Power | compatible with battery/solar node |

Streaming requirements:

- 750 ms ring buffer, 250 ms hop; no future context beyond the window.
- Causal or cached recurrent state between hops to avoid recomputation.
- Quantization-aware training (QAT), then INT8 export; verify parity against
  float on a fixed calibration set.
- Log the exact frontend constants with the model. A mismatch between training
  and deployment PCEN statistics is the single most common silent failure.

---

## 9. Ablation matrix (pre-registered)

| ID | Change | Metric of interest |
|---|---|---|
| A0 | Model 04 reproduction | baseline recall@FAR |
| A1 | + physics descriptors | recall@1% FAR |
| A2 | + hard-negative curriculum | confuser rejection |
| A3 | + multi-resolution frontend | cross-dataset recall |
| A4 | + waveform stream | N-wave confuser separation |
| A5 | + auxiliary heads | AUC-PR, calibration |
| A6 | + QAT | INT8 parity, size |
| A7 | − PCEN (log-mel only) | proves PCEN contribution |
| A8 | − Augmentation | proves robustness contribution |
| A9 | Cross-dataset (unseen corpus) | generalization gap |

Each ablation changes one factor. A result without A0 is not reportable.

---

## 10. Interfaces and artifacts

Every run must produce:

```
outputs/runs/<run_id>/
├── config.yaml          # frozen configuration
├── metrics.json         # all thresholds, per-class and per-confuser
├── confusion.png
├── pr_curve.png
├── reliability.png
├── attention_examples/  # true positive / false positive / false negative
├── model.keras
└── model_int8.tflite
```

The notebook must be able to reload a run directory and reproduce its metrics
without retraining.
