# PAPER PLAN — The Paper We Can Actually Defend

**Working title:**
*From Lab Accuracy to Field Reliability: A Calibrated, Source-Grouped Evaluation
of Bioacoustic Gunshot Detection*

**One-sentence thesis:**
A gunshot detector becomes trustworthy only when its frontend respects
microphone/SPL limits and its evaluation resolves the false-alarm rates that
matter; a physics-aware CRNN evaluated this way is more useful than a larger model
trained on a balanced clip benchmark.

---

## 1. The honest contribution

Do **not** claim "state-of-the-art gunshot detection". Claim four things you can
measure:

1. **A measurement protocol** for gunshot audio: calibrated chain, source-grouped
   splits, FAR floor, per-confuser/long-negative evaluation.
2. **A physics-aware frontend**: PCEN + transient descriptors + (later) a
   waveform/N-wave stream, with ablations showing which part earns its keep.
3. **A reliability result**: recall at fixed FAR, false alarms/hour, calibration,
   and cross-site/mic generalization — including the bad numbers.
4. **A deployable edge model**: real-board latency/size/energy, QAT parity, and a
   streaming inference budget.

The protocol and the negative results may be the most valuable part. A paper that
shows why the old 99% number was meaningless is a contribution.

---

## 2. What the paper must not claim

- "99% accuracy" without operating point/prevalence.
- "Zero leakage" unless the split is source-grouped and hashed.
- "Domain-shift resilient" from synthetic-only evidence.
- "Bioacoustic" without an implemented/ablated mechanism.
- "Real-time on edge" from a VM.
- "State-of-the-art" without a comparable split and metric.
- Any unverified citation.

See `PRIOR_WORK_AUDIT.md` and `RELATED_WORK_MAP.md`.

---

## 3. Experiment matrix (minimum publishable)

| ID | Experiment | Figure/table |
|---|---|---|
| E-1 | Source-grouped data audit + FAR floor | Table 1 (dataset/splits) |
| E0 | Model 04 reproduction on audited split | Table 2 baseline |
| E1 | + physics descriptors | Table 2 / ablation |
| E2 | + hard-negative curriculum | Table 3 per-confuser |
| E3 | + multi-resolution frontend | Table 2 |
| E4 | + waveform/N-wave stream | Table 2 / Fig. attention |
| E5 | + calibration/selective prediction | Reliability figure |
| E6 | QAT/INT8 on real board | Latency/size table |
| E7 | − PCEN | Ablation |
| E8 | − augmentation | Ablation |
| E9 | Cross-corpus / cross-site | Generalization table |
| E11 | Real microphone/field | Field table |

A paper with E-1, E0, E1, E2, E7, E9, and E11 is already more credible than a
paper with ten architectures and one leaky split.

---

## 4. Figures

1. **Chain figure**: source → propagation → mic/AOP → ADC/codec → DSP → model →
   decision, with the failure modes annotated.
2. **Gunshot physics figure**: muzzle blast + N-wave + reverberation, with
   time/frequency scales.
3. **Dataset/split figure**: source groups, sites, confuser taxonomy, FAR floor.
4. **Recall vs FAR** with confidence bands, Model 04 vs PostNets.
5. **Per-confuser FPR** (the reliability figure).
6. **Performance vs SNR / distance / microphone**.
7. **Reliability diagram** before/after calibration.
8. **Attention/error examples**: TP, FP, FN, clipped, wind.
9. **Edge trade-off**: size/latency/energy.

---

## 5. Abstract draft (to be revised with real numbers)

> Acoustic gunshot detection systems often report high accuracy on balanced,
> curated clip sets, yet field deployments remain dominated by false alarms and
> microphone-dependent failures. We argue that this gap is primarily a measurement
> problem: consumer microphones overload on close-range gunshots, codecs remove
> level and low-frequency information, and small balanced test sets cannot resolve
> the false-alarm rates required for deployment. We present a calibrated,
> source-grouped evaluation protocol for gunshot detection and a physics-aware
> CRNN that combines per-channel energy normalization with explicit transient
> descriptors. On a held-out, source-grouped benchmark with long negative
> recordings and a hard-confuser suite, we report recall at fixed false-alarm
> rates, false alarms per hour, calibration, and cross-microphone generalization.
> We show that [result], and that [ablation] contributes more than [architecture
> change]. The protocol and the negative results are released to make future
> gunshot-detection claims comparable.

Do not fill the brackets until the runs exist.

---

## 6. Venue fit

| Venue | Fit | What they will ask |
|---|---|---|
| **ICASSP** | Signal processing + detection + edge | Strong DSP/ML novelty, real evaluation |
| **EUSIPCO** | Audio/acoustic signal processing | Clear methodology, European relevance |
| **DCASE Workshop** | SED/domain shift | Open data, reproducible baselines |
| **IEEE Sensors** | MEMS/array/edge sensing | Hardware characterization, field data |
| **Applied Acoustics** | Gunshot acoustics/measurement | Physical insight, calibration |
| **ACM SenSys / IPSN** | Edge/WSN deployment | Real deployment, energy, latency |
| **IEEE Access** | Broad engineering | Complete story, less novelty pressure |

A reliability/protocol paper fits EUSIPCO/DCASE/Applied Acoustics better than a
pure "new CNN" paper.

---

## 7. Reviewer objections and pre-emptions

| Objection | Pre-emption |
|---|---|
| "Another CNN on spectrograms." | Ablations E1/E4/E7; explicit physics descriptors. |
| "Where is the field data?" | E11, long negatives, per-hour FAR. |
| "Did you leak data?" | Source-grouped split, hash, audit. |
| "Is 1% FAR measurable?" | Report FAR floor and confidence intervals. |
| "Synthetic augmentation is not domain shift." | Real mic/site test; cite Niu et al. 2023. |
| "Phone mics are the deployment target." | Characterize them; show clipping/AGC; use external mic for reference. |
| "Is it deployable?" | Real board, QAT, size/latency/energy. |
| "Why not a bigger model?" | Show compute/reliability trade-off; hard negatives matter more. |
| "Ethics of surveillance?" | Privacy-by-design, human review, governance. |

---

## 8. Writing order

1. Methods: chain, dataset, split, metrics.
2. Results: baseline, ablations, field.
3. Related work: use `RELATED_WORK_MAP.md`.
4. Introduction: start from the field failure, not the architecture.
5. Abstract: last, with real numbers.
6. Ethics/limitations: before submission, not after review.

---

## 9. The sentence that should survive review

> We do not claim that our model is universally better; we claim that under a
> calibrated, source-grouped, low-false-alarm evaluation, these design choices
> improve reliability, and we report where they fail.

That is a paper worth writing.
