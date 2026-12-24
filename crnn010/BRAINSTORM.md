# BRAINSTORM — crnn010 / PostNets-Bio

This is the working brain for the next-generation gunshot detector. Nothing here
is a commitment until it appears in `EXPERIMENTS.md` with an ID and a result.
Write freely; measure ruthlessly.

---

## 0. North star

Build the detector we would trust in our own neighbourhood:

- **High recall** on real gunshots, including distant and obstructed ones.
- **Very low false-alarm rate** on fireworks, backfires, hammers, thunder, and
  media audio.
- **Stable across microphones, weather, terrain, and background noise.**
- **Runs on a cheap edge node**, offline, for days.
- **Honest about uncertainty** and auditable after the fact.

Paper framing: *"A bioacoustically grounded, physics-aware CRNN for reliable
gunshot detection under domain shift."* The contribution is not a bigger network;
it is the evidence that explicit auditory and transient priors buy reliability.

---

## 1. Questions we must answer

1. What actually separates a gunshot from a firework in a single microphone
   recording? Is it the attack, the N-wave, the spectrum, or the tail?
2. How much of Model 04's apparent robustness is PCEN, and how much is the
   synthetic microphone augmentation?
3. What is the real false-alarm rate on a full day of city/forest audio? Nobody
   has measured this yet.
4. Does an explicit N-wave/waveform stream help, or does the CNN already learn it?
5. Can a <300 KB INT8 model match a larger float model on confusers?
6. How quickly does performance collapse as SNR drops from 20 dB to 0 dB?
7. Do distant shots (low-passed, reverberant) fail differently from close shots?
8. Are model errors concentrated in specific confusers or specific sources?
9. Does calibration survive domain shift, or only AUC?
10. What is the smallest descriptor set that preserves the physics gain?

---

## 2. Hypotheses

| ID | Hypothesis | Test |
|---|---|---|
| H1 | PCEN is the main driver of cross-mic robustness | A7: ablation without PCEN |
| H2 | Waveform N-wave asymmetry separates gunshots from impulsive confusers | A4 vs A1 on confuser recall |
| H3 | Hard-negative mining gives larger gains than extra depth | A2 vs deeper baseline |
| H4 | Multi-resolution frontend helps distant/reverberant shots | A3 on low-SNR subset |
| H5 | Auxiliary impulsive/muzzle heads improve calibration, not just AUC | A5 reliability plot |
| H6 | Group split by source reduces reported performance but predicts field performance | compare random vs grouped split |
| H7 | Ensemble disagreement flags the errors that matter | disagreement vs error curve |
| H8 | Descriptor stream is redundant once the waveform stream exists | A1+A4 interaction |

A hypothesis that fails is still a result. Record it.

---

## 3. Architecture ideas

### 3.1 Near-term (v0.1–v0.3)

- Cochleagram + PCEN, depthwise-separable CNN, Bi-GRU, attention pooling.
- Physics descriptors fused before the classifier.
- Multi-resolution two-branch frontend (fine attack / coarse tail).
- Waveform branch with multi-scale 1D convolutions or SincNet.
- Squeeze-and-excitation on frequency channels.
- Auxiliary heads for impulsive / muzzle blast / confuser type.
- Focal loss + class weights + hard-negative curriculum.

### 3.2 Medium-term

- **Causal TCN** alternative to Bi-GRU for true streaming.
- **Conformer / transformer** block only if it beats the GRU at equal size.
- **Learnable filterbank** initialized from gammatone, constrained to stay
  smooth and positive.
- **Cross-attention fusion** between waveform and cochleagram streams.
- **Prototype / metric learning**: an embedding space where confusers are far
  from gunshots, used for open-set rejection.
- **Domain-adversarial or CORAL** training across microphone/background domains.
- **Self-supervised pretraining** on unlabeled field audio (contrastive or
  masked-spectrogram), then fine-tune on the small labeled set.
- **Knowledge distillation** from the large ensemble into the edge model.

### 3.3 Speculative — evaluate before believing

- State-space models (Mamba-style) for long context at low compute.
- Spiking/neuromorphic frontend for always-on micro-power sensing.
- Event-based onset detector feeding a lightweight classifier.
- Physics-informed loss that penalizes wrong attack/decay statistics.
- Bayesian last layer for cheap uncertainty.
- Federated fine-tuning across sensor nodes without sharing raw audio.

### 3.4 Anti-patterns to avoid

- Adding depth before fixing the split.
- Reporting accuracy on a balanced test set and calling it reliability.
- Tuning thresholds on test data.
- Quantizing without checking frontend parity.
- Training on clips from the same source that appear in test.
- Treating "not gunshot" as one class.

---

## 4. Feature and signal ideas

### 4.1 Bioacoustic / cochlear

- Gammatone filterbank, ERB spacing.
- PCEN with per-dataset statistics; compare fixed vs adaptive.
- Loudness / compressed cochleagram instead of dB.
- Onset-strength envelope from the cochleagram.
- Adaptation after a loud event (forward masking) as a feature.
- Inter-channel correlation across frequency (broadband burst signature).
- Low-frequency vs high-frequency envelope lag (dispersion cue).

### 4.2 Transient physics

- Attack time: 10–90% rise time of the envelope.
- Crest factor: peak / RMS.
- Kurtosis and skewness of the waveform.
- N-wave detector: sign asymmetry and positive/negative lobe widths.
- Decay slope fit and $R^2$ over 50–500 ms.
- Number of distinct impulses in the window.
- Envelope autocorrelation at 20–200 ms lags (echo/reverb).
- Spectral flux peak and its width.
- High-frequency ratio and spectral tilt.
- Harmonicity / cepstral peak (to reject music and engines).

### 4.3 Robustness features

- Background-noise estimate from a pre-trigger window.
- SNR estimate and an "is this clip trustworthy" scalar.
- Microphone band-limit estimate (low/high cutoff) as a domain code.
- Gain-invariant normalization (peak, RMS, or PCEN only).
- Time-difference-of-arrival if multiple mics ever become available.

---

## 5. Data strategy

### 5.1 Current data

- `SPLIT_DATASET_750MS`: binary gunshot / non-gunshot, train/val/test.
- Existing confuser pool from FSD50K evaluation subsets.
- Prior reports indicate strong lab performance; field confusers are the gap.

### 5.2 What we need next

| Need | Why |
|---|---|
| Curated hard-confuser set with sub-labels | The core of reliability |
| Multi-mic recordings of the same events | Domain-shift training/eval |
| Distant / reverberant shots | Real deployment regime |
| Long negative-only recordings (hours) | True false-alarm rate |
| Source-grouped metadata | Leakage-free splits |
| Environmental audio (wind, rain, insects, traffic) | Background robustness |
| Synthetic N-wave / blast models | Rare-event augmentation |
| Field recordings from our own nodes | The final test |

### 5.3 Synthetic augmentation

- RIR convolution with measured and simulated impulse responses.
- Distance simulation: low-pass, delay, attenuation, reverb.
- Mic simulation: bandpass, saturation, noise, gain (already in Model 04).
- Overlap: gunshot + speech/music/traffic at controlled SNR.
- N-wave synthesis matched to projectile speed and mic geometry.
- Time-stretch / pitch-shift used sparingly; it can destroy transient physics.

### 5.4 Labeling discipline

- Label the event, not the clip: onset time, event type, confuser subtype,
  distance bucket, microphone, environment.
- Keep an "unknown / uncertain" bucket. Do not force every sound into positive
  or negative.
- Version the manifest. Every split has a hash.

---

## 6. Confuser taxonomy (hard negatives)

**Impulsive:** firework, firecracker, balloon pop, backfire, car exhaust,
pneumatic nail gun, hammer, metal impact, door slam, gunshot in media,
construction blast, sonic boom, lightning/thunder.

**Broadband:** wind gust, waterfall, rain, crowd, market, traffic, helicopter,
drone.

**Tonal/harmonic:** music, singing, engine, chainsaw, siren, insect chorus,
bird call.

**System:** clipping, wind buffeting, handling noise, electronic hum, ADC
artifacts.

For each, add a "why it is hard" note and at least one representative clip to the
confuser suite.

---

## 7. Evaluation ideas

- Recall at fixed FAR: 0.1%, 1%, 5%.
- AUC-PR (primary), AUC-ROC (secondary), accuracy (report only for continuity).
- Per-confuser recall and false-positive rate.
- Performance vs SNR: 30, 20, 10, 5, 0 dB.
- Performance vs distance: near / mid / far.
- Performance vs microphone simulation profile.
- Cross-dataset leave-one-corpus-out.
- Calibration: ECE, Brier, reliability curve.
- Selective prediction: accuracy vs coverage using ensemble disagreement.
- Sliding-window event-level metrics, not only clip-level.
- Long-recording false alarms per hour.
- Latency, memory, and energy on the actual edge device.
- Error audit: every false positive listened to and categorized.

Statistical honesty: report confidence intervals (bootstrap) and the number of
independent source groups, not just clip counts.

---

## 8. Deployment ideas

- Always-on low-power trigger (energy/onset) followed by the full model.
- Two-threshold decision: definite alert vs "review" with uncertainty.
- On-device logging of the 2 s around each alert for later audit.
- Model + frontend constants versioned together.
- OTA update path with rollback.
- Privacy: audio never leaves the node unless an alert is escalated.
- Multi-node fusion: require agreement across nearby sensors to cut false alarms.
- Solar/battery budget: duty-cycled inference, wake-on-sound.

---

## 9. Paper and story ideas

### 9.1 Claims worth making

1. Bioacoustic frontend + physics descriptors improve reliability under domain
   shift, not just clean-set accuracy.
2. Hard-negative mining is more valuable than model depth for this task.
3. A sub-300 KB INT8 model can match a much larger model on confuser rejection.
4. Calibration and selective prediction are essential for field trust.
5. Grouped splits expose a generalization gap that random splits hide.

### 9.2 Figures we want

- Architecture with the three streams and the physics priors annotated.
- Recall vs FAR for Model 04 and PostNets, with confidence bands.
- Confuser confusion matrix and per-confuser bars.
- Performance vs SNR and distance.
- Reliability diagram before/after temperature scaling.
- Attention maps for TP / FP / FN.
- Edge latency/size trade-off.
- Field false alarms per hour over a long recording.

### 9.3 Reviewer questions to pre-empt

- "Isn't this just another CNN on spectrograms?" → ablations A1/A4/A7.
- "Where is the domain-shift evaluation?" → cross-corpus and multi-mic results.
- "How do you know it works in the field?" → long recordings + false alarms/hour.
- "Is it deployable?" → INT8 parity, latency, memory, power.
- "Did you leak data?" → source-grouped split and hash.

---

## 10. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Confuser labels are too coarse | Can't train auxiliary heads | Start with binary, add subtype labels incrementally |
| Source leakage in split | Inflated results | Group by source; audit manifest |
| Dataset too clean | Field failure | Long recordings, RIR, noise, mic augmentation |
| Overfitting to one corpus | Poor generalization | Cross-corpus evaluation from day one |
| PCEN train/deploy mismatch | Silent field failure | Ship constants with model; parity tests |
| Quantization hurts rare class | Missed shots | QAT; evaluate per-confuser after export |
| Notebook grows unmaintainable | Slow science | Move stable code to modules after v0.2 |
| Chasing SOTA architectures | Wasted time | Every change must beat A0 on a gate metric |
| False alarms erode trust | System rejected | Optimize FAR first, report honestly |

---

## 11. Parking lot (not now)

- Multi-mic TDOA localization and fusion.
- Caliber / weapon classification (ethically and technically hard).
- Gunshot vs suppressed gunshot under low SNR.
- On-device continual learning from operator feedback.
- Acoustic camera / beamforming.
- Integration with camera or vibration sensors.
- Real-time alerting app and dispatch workflow.

---

## 12. Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-10-26 | Create isolated `crnn010` on branch `post-nets` | Protect prior models and reports; clean slate |
| 2026-10-26 | Model 04 is the reproducible baseline, not a starting checkpoint | Fair comparison and clean provenance |
| 2026-10-26 | v0.1 is notebook-first, no parent imports | Portability and reviewer reproducibility |
| 2026-10-26 | Primary metric is recall at fixed FAR, not accuracy | Field reliability is the goal |
| 2026-10-26 | Physics descriptors are an explicit stream | Force the model to see transient structure |
| 2026-10-26 | Auxiliary heads only where labels exist | No imputed labels, no fake supervision |
| 2026-11-14 | Measurement-first: no low-FAR claim until the split can resolve it | 22 negatives cannot measure 1% FAR |
| 2026-11-14 | Rebuild `source_group` as `source_id` | The shipped groups are per-clip, not per-recording |
| 2026-11-14 | Remove unverifiable citations and use `references_foundational.bib` | `saha2025` and `valero2020` do not resolve; `maher2007` DOI is wrong |
| 2026-11-14 | Treat 48 kHz/24-bit + calibrated mic as the reference chain | 22.05 kHz and consumer mics destroy transient/level evidence |
| 2026-11-14 | Report recall@FAR, FAR/hour, ECE, and per-confuser FPR | Accuracy on a balanced set is not a field metric |

Add a row whenever a design choice is made. The log is the paper's methods
section in embryo.
