# RELATED WORK MAP — How to Write the Paper Without Overclaiming

This file maps each section of the planned paper to the references that actually
support it. It exists because the previous draft cited generic ML papers for
gunshot-specific claims, and two citations were unverifiable.

Use `references_foundational.bib`. Read `PRIOR_WORK_AUDIT.md` first.

---

## 1. The rule

Every sentence in related work should answer one of these:

1. **What is the physical phenomenon?** → gunshot acoustics papers.
2. **What have detectors done?** → detection/localization papers.
3. **What has deep learning added?** → gunshot CNN papers (with their caveats).
4. **What is the frontend?** → PCEN/bioacoustic/SED papers.
5. **What limits the hardware?** → microphone/array/measurement papers.
6. **What limits the evaluation?** → SED evaluation/domain-shift papers.
7. **What is the field evidence?** → live-fire/field-trial papers.

If a citation does not answer one of these, it is decoration. Cut it.

---

## 2. Section-by-section map

### 2.1 Gunshot acoustics

**Claim:** a gunshot is a muzzle blast, optionally a ballistic N-wave, plus
propagation and reflections; its waveform depends on source, distance, azimuth,
and environment.

**Cite:** Maher 2006, Maher 2007, Beck et al. 2011, Stoughton 1997, Maher & Shaw
2008/2010, Maher 2011, Maher & Routh 2016, Routh & Maher 2016, Begault et al.
2019.

**Do not write:** "gunshots have a fixed spectral signature." They do not.

**Useful sentence:**

> Recorded gunshot waveforms are a source–path–receiver product: muzzle blast
> and ballistic shock contributions vary with firearm, ammunition, distance,
> azimuth, ground reflection, and microphone (Maher, 2007; Beck et al., 2011).

### 2.2 Detection and localization

**Claim:** classical detectors use energy/onset/wavelet/shock models; array
methods use TDOA/GCC-PHAT/SRP-PHAT; performance is evaluated with ROC/FAR.

**Cite:** Chacón-Rodríguez et al. 2011, Ahmed et al. 2013, Valenzise et al. 2007,
Pikrakis et al. 2008, Lojka et al. 2016, Lyon Freire 2014, López-Morillas et al.
2016, Vargas et al. 2018, Calhoun et al. 2021.

**Do not write:** "deep learning is the first method to detect gunshots." It is
not. The classical literature is mature and cheap.

**Useful sentence:**

> Classical gunshot detectors exploit impulsive energy, wavelet bands, and
> shock-wave timing, and are evaluated with ROC/false-alarm operating curves
> (Chacón-Rodríguez et al., 2011; Ahmed et al., 2013).

### 2.3 Deep learning for gunshots

**Claim:** CNNs/CRNNs improve classification on curated datasets, but reported
accuracy is often on balanced, web-sourced, or small test sets; field
generalization is the open problem.

**Cite:** Bajzik et al. 2020, Morehead et al. 2019, Katsis et al. 2022,
García-de-la-Puente et al. 2023, Raponi et al. 2022, Kabealo et al. 2023,
Singh & Zhuang 2021/2022.

**Do not write:** "CNN X achieved 99%, therefore it is deployable." A balanced
clip accuracy is not a field false-alarm rate.

**Useful sentence:**

> CNN-based gunshot classifiers report high accuracy on curated or balanced
> clip sets, but field studies show that generalization to new sites,
> microphones, and confusers remains the limiting factor (Katsis et al., 2022;
> García-de-la-Puente et al., 2023).

### 2.4 Bioacoustic / PCEN frontend

**Claim:** PCEN provides short-term gain control and Gaussianizes/whitens
spectrograms in heterogeneous soundscapes; it was developed for far-field
bioacoustic and keyword-spotting tasks, not gunshots.

**Cite:** Lostanlen et al. 2019 (SPL), Lostanlen et al. 2019 (TASLP), Salamon &
Bello 2017, Mesaros et al. 2021.

**Do not write:** "PCEN makes the model robust to microphones." It helps with
gain/background; it does not undo clipping or codec processing.

**Useful sentence:**

> PCEN is an adaptive frontend that normalizes per-channel energy and has been
> shown to improve far-field acoustic event detection (Lostanlen et al., 2019);
> its benefit for high-SPL impulsive events must be established by ablation, not
> assumed.

### 2.5 Microphones and arrays

**Claim:** consumer microphones have limited AOP/SNR and unknown processing;
gunshots exceed consumer AOP at close range; arrays require synchronization and
geometry; wind is a major outdoor noise source.

**Cite:** Hromadová et al. 2022, Sant et al. 2022, Faber 2017, Brixen 2005,
Jones et al. 2021, Lyon Freire 2014, Vargas et al. 2018.

**Do not write:** "phone microphones are sufficient because everyone has one."
They are a deployment domain, not a reference instrument.

**Useful sentence:**

> Consumer MEMS microphones are typically specified around 120–130 dB SPL AOP
> and ~60–70 dB SNR, whereas close-range gunshots reach 150–168 dB peak
> (Sant et al., 2022; Begault et al., 2019); clipping and codec processing must
> therefore be treated as first-class domain variables.

### 2.6 Domain shift and augmentation

**Claim:** simulated RIR/noise augmentation helps, but simulated conditions can
fail under real mismatch; evaluate on real recordings.

**Cite:** Koyama et al. 2022, Niu et al. 2023, Wilkinghoff et al. 2025, Salamon &
Bello 2017.

**Do not write:** "synthetic microphone distortion proves domain-shift
resilience." It proves robustness to that transform only.

**Useful sentence:**

> Spatial augmentation with simulated RIRs improves simulated SELD, but several
> augmentations that help on simulated data lose effectiveness under realistic
> conditions (Niu et al., 2023); real-recording validation is mandatory.

### 2.7 Evaluation and field evidence

**Claim:** event-level metrics, recall@FAR, calibration, and per-hour false
alarms are the right evaluation; field trials show detection/location rates but
also operational caveats.

**Cite:** Mesaros et al. 2021, Calhoun et al. 2021, Watkins et al. 2002,
Ratcliffe et al. 2019.

**Do not write:** "accuracy on a balanced test set demonstrates reliability."
It does not.

**Useful sentence:**

> Sound event detection evaluation distinguishes clip-level tagging from
> event-level detection and requires operating-point metrics such as recall at a
> fixed false-alarm rate (Mesaros et al., 2021).

---

## 3. Claims-to-evidence table

| Claim you want to make | Minimum evidence | Cite |
|---|---|---|
| Gunshots are impulsive, broadband, directional | Acoustics measurements | Maher 2007; Beck 2011 |
| N-wave requires high bandwidth | Shock measurements | Stoughton 1997; Routh & Maher 2016 |
| Waveforms vary with source/geometry | Controlled recordings | Beck 2011; Maher & Routh 2016 |
| Classical detectors are mature | ROC evaluation | Chacón-Rodríguez 2011 |
| CNNs can classify gunshots on curated data | CNN experiments | Bajzik 2020; Morehead 2019 |
| Field generalization is hard | Field datasets | Katsis 2022; García 2023 |
| Confusers are the main problem | Confuser studies | Singh 2021/2022; Lojka 2016 |
| PCEN helps far-field SED | PCEN papers | Lostanlen 2019 |
| Consumer mics clip on gunshots | Mic specs + gunshot SPL | Sant 2022; Begault 2019 |
| Wind corrupts outdoor audio | Wind measurements | Brixen 2005; Jones 2021 |
| Arrays can localize | TDOA/SRP papers | Lyon Freire 2014; López-Morillas 2016 |
| Real deployment needs FAR/hour | Field/live-fire studies | Calhoun 2021; Watkins 2002 |

---

## 4. What the paper must not say

- "99% accuracy" without the operating point and prevalence.
- "Zero leakage" unless the split is source-grouped and hashed.
- "Domain-shift resilient" from synthetic-only evidence.
- "Bioacoustic" without implementing or ablating the mechanism.
- "Real-time on edge" from a VM timing.
- "State-of-the-art" without a comparable split and metric.
- "The model learned the physics" without an ablation or attribution.
- Any citation that has not been verified.

---

## 5. A safe related-work skeleton

1. **Gunshot acoustics.** Muzzle blast + N-wave + propagation; waveform
   variability (Maher, Beck, Stoughton).
2. **Classical detection/localization.** Energy/wavelet/shock detectors; TDOA and
   SRP-PHAT (Chacón, Ahmed, Lyon Freire, López-Morillas).
3. **Deep learning.** CNNs/CRNNs on curated data; field studies and their gaps
   (Bajzik, Morehead, Katsis, García).
4. **Frontend.** PCEN and bioacoustic SED; why it is a hypothesis for gunshots
   (Lostanlen, Mesaros).
5. **Hardware reality.** Consumer mic AOP/SNR, codecs, wind, arrays (Sant,
   Hromadová, Faber, Brixen, Jones).
6. **Evaluation.** Recall@FAR, calibration, source-grouped splits, cross-site
   validation (Mesaros, Wilkinghoff, Niu).
7. **Contribution.** A physics-aware, calibrated, source-grouped, low-FAR
   evaluation of a bioacoustic CRNN — with the bad numbers reported.

That is a paper that teaches something real, even if the model is modest.
