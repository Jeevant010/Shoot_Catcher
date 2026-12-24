# PRIOR WORK AUDIT — Why the Current Evidence Is Not Yet Reliability Evidence

**Scope:** the existing `Shoot_Catcher` references, benchmark reports, split files, and
the claims built on them.
**Status:** working audit for `crnn010` / `post-nets`. Read this before writing
another "99% accuracy" sentence.

---

## 0. TL;DR

1. **The project has a measurement problem, not a model problem.** The current
   test sets are too small and too balanced to measure the false-alarm rates that
   decide whether a field system is usable.
2. **`GroupKFold` is not actually grouping by source recording.** In the shipped
   manifest, `source_group` is essentially the clip filename: 1,692 clean files →
   1,692 unique groups. That is a random clip split with extra steps.
3. **A 44-clip or 300-clip balanced test cannot support claims about 0.1% or 1%
   false-alarm rate.** With 22 negatives, the smallest non-zero FPR is 4.5%; with
   100 negatives it is 1%. The measurement floor is above the claimed operating
   point.
4. **Two cited works appear unverifiable or invalid** (`saha2025`, `valero2020`),
   and one real paper (`maher2007`) has a wrong DOI. Remove the first two from
   the paper and fix the third.
5. **Most other references are real but are being asked to do a job they cannot
   do.** Generic CNN, dataset, TinyML, and augmentation papers are method
   components, not evidence that a gunshot detector works in the field.
6. **PCEN is real and useful, but it is not a gunshot-specific solution.** It
   addresses gain and background adaptation, not clipping, acoustic overload,
   wind, codec processing, N-wave physics, or TDOA.
7. **The synthetic "microphone distortion" experiment proves invariance to that
   synthetic transform only.** It does not prove invariance to real phones,
   laptops, MEMS capsules, codecs, or weather.
8. **The phone speaker cannot reproduce a gunshot.** Playback tests through a
   phone or laptop speaker are invalid as acoustic proxies for live fire.
9. **Accuracy on a 1:1 test set is the wrong headline.** The field prior is
   extremely imbalanced; report recall at fixed FAR, precision at realistic
   prevalence, and false alarms per hour.
10. **The path forward is data and protocol.** Calibrated microphones, real
    confusers, source-grouped splits, long negative recordings, multiple sites,
    and an honest error audit. Architecture is downstream of that.

---

## 1. What the current reports claim vs what the evidence supports

| Claim in the repo | What the experiment actually shows | What it does **not** show |
|---|---|---|
| "99% accuracy" / "99% specificity" | Separation on a balanced, curated clip set | Field precision, false alarms/hour, low-FAR recall |
| "Zero data leakage" / "GroupKFold" | Filename-level grouping in the manifest | Source-level grouping; same recording split across clips |
| "Domain-shift resilient" / "PCEN invariance" | Robustness to one synthetic bandpass + clipping + Gaussian noise + gain transform | Robustness to real microphones, AGC, codecs, wind, reverberation, distance |
| "Bioacoustic CRNN" | PCEN + Bi-GRU, inspired by prior bioacoustic work | Explicit cochlear filterbank, N-wave model, transient physics, or biological validation |
| "Real-world unseen test" | Clips from FSD50K/YouTube-style sources | Known microphone, known distance, known environment, independent sites |
| "Edge latency 0.09 ms" / "RPi4 VM" | Timing inside a VM / host | Real Cortex-A72/M4 timing, memory bandwidth, thermal throttling, I/O |
| "71% recall, 62% imposter rejection" | Performance on 100/100/100 clips | Per-hour false alarms; confidence intervals; worst-case confusers |
| "INT8 quantization failure" | One model saturated after conversion | A general quantization law or a deployable alternative |

The reports are useful as an engineering diary. They are not yet a reliability
case for a public-safety system, and they should not be presented as one.

---

## 2. Reference-by-reference audit

Status legend:

- **KEEP** — real, relevant, correctly used.
- **KEEP AS METHOD** — real, but only supports a component, not the system claim.
- **REPLACE** — real but the wrong evidence for this claim; substitute a
  gunshot/acoustics reference.
- **REMOVE** — cannot be verified or is not a real publication.
- **FIX** — real, but metadata (DOI/authors/venue) is wrong.

| Key | What it is | Status | Why |
|---|---|---|---|
| `maher2007` | Maher, *Acoustical Characterization of Gunshots*, IEEE SAFE 2007 | **FIX / KEEP** | Foundational gunshot acoustics. The DOI in `references.bib` is wrong (Crossref 404). Correct DOI: `10.1109/IEEECONF12259.2007.4218954`. |
| `dib2023` | Kabealo et al., multi-firearm multi-orientation dataset, *Data in Brief* 2023 | **KEEP** | Real, open, time-synchronized, multi-mic, with firearm/orientation metadata. The author list in the bib is incomplete; fix it. |
| `saha2025` | "Automated gunshot detection in forest environments using spectrogram CNNs", *Applied Acoustics* 2025 | **REMOVE** | DOI `10.1016/j.apacoust.2024.110452` is not in Crossref; no matching article found. Closest is an SSRN preprint by Saha et al. with a different title/venue. Do not cite as a peer-reviewed Applied Acoustics paper. Replace with Katsis et al. 2022 or García-de-la-Puente et al. 2023. |
| `valero2020` | "Embedded acoustic sensor for gunshot detection using deep CNNs", *IEEE Sensors Journal* 2020 | **REMOVE** | DOI `10.1109/JSEN.2020.2994321` is not in Crossref and the title does not resolve. Replace with Morehead et al. 2019 (BigData), Svatos et al. 2021 (Acta IMEKO), or Salazar-García et al. 2025 (BIP). |
| `salamon2014` | UrbanSound8K dataset | **KEEP AS METHOD** | Real dataset; general urban sounds, not a calibrated gunshot corpus. |
| `piczak2015` | ESC-50 dataset | **KEEP AS METHOD** | Real; 50 environmental classes, tiny, not gunshot-specific. |
| `fonseca2021` | FSD50K dataset | **KEEP AS METHOD** | Real; useful for negative/confuser mining, but labels are weak and source audio is heterogeneous. |
| `gemmeke2017` | AudioSet ontology/dataset | **KEEP AS METHOD** | Real; YouTube audio, unknown mic/processing, label noise. Not a field reliability benchmark. |
| `lostanlen2019` | PCEN: Why and How, IEEE SPL 2019 | **KEEP** | Real and directly relevant to gain/background adaptation. It does **not** address gunshot clipping, AOP, N-wave, wind, or TDOA. |
| `lostanlen2019taslp` | PCEN for bioacoustic SED, IEEE/ACM TASLP 2019 | **KEEP** | Real; supports the bioacoustic frontend idea. The DOI should be checked against Crossref before submission. |
| `hershey2017` | CNN architectures for large-scale audio classification | **KEEP AS METHOD** | Real; ImageNet-style audio tagging, not impulsive-event reliability. |
| `dai2017` | Very deep CNNs for raw waveforms | **KEEP AS METHOD** | Real; architecture prior. Does not validate raw-waveform robustness to mic/codec/clipping. |
| `cho2014` | GRU / RNN encoder-decoder | **KEEP AS METHOD** | Real; the GRU citation. Overkill as a justification for a detector. |
| `zhang2018` | mixup | **KEEP AS METHOD** | Real; feature-space mixup may help, but it can blur transient onsets. Validate. |
| `park2019` | SpecAugment | **KEEP AS METHOD** | Real; speech-oriented. Time/frequency masks can delete the exact attack/N-wave you need. Use sparingly and ablate. |
| `ko2015` | Audio augmentation for ASR | **KEEP AS METHOD** | Real; speed/tempo perturbation can destroy gunshot transient physics. Not a default for this task. |
| `banbury2021` | MLPerf Tiny | **KEEP AS METHOD** | Real; benchmark methodology, not acoustic reliability. |
| `david2021` | TensorFlow Lite Micro | **KEEP AS METHOD** | Real; deployment framework. |
| `cerutti2021` | SED on microcontrollers | **KEEP AS METHOD** | Real; TinyML SED benchmark, not gunshot field performance. |

### What is missing from the current bibliography

The current paper cites generic ML and datasets but omits the actual gunshot
acoustics and microphone literature. Add at minimum:

- Maher 2006 (DSP Workshop), Maher 2007 (SAFE), Maher & Shaw 2008/2010/2011,
  Maher & Routh 2015/2016/2019.
- Beck, Nakasone & Marr 2011 (JASA) — the empirical variation study.
- Stoughton 1997 (JASA) — ballistic shock-wave measurements.
- Chacón-Rodríguez et al. 2011 (IEEE TCAS-I) — evaluation of detection algorithms.
- Ahmed, Uppal & Muhammad 2013 (ICASSP) — efficiency/reliability of gunshot
  detection.
- Katsis et al. 2022 (Ecological Indicators) — real tropical-forest field data.
- García-de-la-Puente et al. 2023 (EUSIPCO) — real natural-park deployment.
- Kabealo et al. 2023 (Data in Brief) — multi-mic, multi-orientation dataset.
- Singh & Zhuang 2021/2022 (Sensors) — gunshot vs gunshot-like confusers.
- Sigmund 2024 (Sensors) — weak gunshots in noise, energy entropy.
- UNS-ESSE 2024 (EUSIPCO) — spatial sound events with MEMS array.
- Calhoun et al. 2021 (ShotSpotter tech note / arXiv) — urban live-fire
  multilateration.
- Lyon Freire 2014 (JASA) — robust DOA for gunshots.
- López-Morillas et al. 2016 (IEEE SAM) — NMF + SRP-PHAT detection/localization.
- Mesaros et al. 2021 (IEEE SPM) — SED evaluation tutorial.
- Hromadová et al. 2022 (ELEKTRO) — smartphone microphone frequency response.
- Sant et al. 2022 (IEEE Sensors J.) — MEMS AOP/SNR limits.
- Faber 2017 (Acoustics Today) — smartphone measurement limitations.
- Brixen 2005 (AES) — microphones in wind and rain.
- Jones et al. 2021 (POMA) — windscreen/elevation effects on wind noise.
- Koyama et al. 2022 (ICASSP) — RIR-based spatial augmentation.
- Niu et al. 2023 (ICASSP) — simulated augmentation can fail under realistic
  mismatch.
- Wilkinghoff et al. 2025 (DCASE) — domain-shift review.

The corrected entries are in `references_foundational.bib`.

---

## 3. Reference-integrity problems

This is uncomfortable but necessary: a paper with two unverifiable citations is a
paper a reviewer can reject on integrity grounds alone.

### 3.1 `saha2025`

- Claimed: *Automated gunshot detection in forest environments using spectrogram
  CNNs*, Applied Acoustics 215 (2025) 110452.
- Crossref `10.1016/j.apacoust.2024.110452` → **404**.
- No matching article in Applied Acoustics was found.
- Closest real work: an SSRN preprint by Ranabir Saha, Aazmaine Abrar, M. Jahirul
  Islam, *Comparative Analysis of Deep Learning Architectures and Data
  Augmentation Strategies for Automated Gunshot Detection in Forest
  Environments* (SSRN 5510683, 2025). Different title, different venue, not
  peer-reviewed.
- **Action:** remove. If the SSRN preprint is useful, cite it honestly as a
  preprint. Better: cite Katsis et al. 2022 and García-de-la-Puente et al. 2023.

### 3.2 `valero2020`

- Claimed: *Embedded acoustic sensor for gunshot detection using deep
  convolutional neural networks*, IEEE Sensors Journal 20(18), 2020.
- Crossref `10.1109/JSEN.2020.2994321` → **404**.
- Title search does not resolve to an IEEE Sensors Journal article.
- **Action:** remove. Replace with real embedded/acoustic work: Morehead et al.
  2019, Svatos et al. 2021, Chacón-Rodríguez et al. 2011, or Salazar-García et
  al. 2025.

### 3.3 `maher2007`

- The paper is real; the DOI in the bib is not.
- Correct: `10.1109/IEEECONF12259.2007.4218954` (IEEE Xplore document 4218954).
- **Action:** fix the DOI and pages.

### 3.4 What to do about it

1. Freeze the bibliography for the next paper.
2. Re-verify every DOI with Crossref before submission.
3. Keep a `verified` column in the BibTeX notes.
4. Never cite a paper whose full text you have not opened. A title that "sounds
   right" is not evidence.

---

## 4. Why the current benchmark cannot show reliability

### 4.1 The test set is tiny in the only dimension that matters

Current split (clean files only):

| Split | Non-gun | Gunshot | Total |
|---|---:|---:|---:|
| train | 156 | 1,406 | 1,562 |
| val | 41 | 34 | 75 |
| test | 33 | 22 | 55 |

After 1:1 balancing, the test set is **44 clips** (22 / 22).

Consequences:

- The smallest non-zero false-positive rate is **1/22 = 4.55%**. You cannot
  measure 1% FAR, let alone 0.1%.
- With 22 positives, even 22/22 recall has a 95% lower confidence bound of about
  **86%** (rule of three: 1 − 3/22 ≈ 0.864). The point estimate is not the
  uncertainty.
- A single flipped clip moves recall by **4.5 percentage points**. Most reported
  differences between models are within noise.
- Overlapping sliding windows are not independent samples; the effective sample
  size is closer to the number of events/sources than the number of windows.

### 4.2 The 300-clip benchmark is better but still not enough

With 100 negatives:

- The smallest non-zero FPR is **1%** (one clip).
- A claim of "0.1% FAR" is unmeasurable.
- A claim of "1% FAR" is literally one negative clip; its confidence interval is
  enormous.
- 100 positives give a 95% lower bound of ~97% for perfect recall, but the
  per-confuser cells are tiny.

To measure an FPR of $p$ with 95% confidence and zero observed false positives,
the rule of three requires roughly $n \ge 3/p$ independent negative windows:

| Target FPR | Minimum negative windows (rule of three) |
|---:|---:|
| 5% | 60 |
| 1% | 300 |
| 0.1% | 3,000 |
| 0.01% | 30,000 |

And that is for a *single* site/condition. You need more for per-site,
per-weather, and per-confuser claims.

### 4.3 `source_group` is not a source group

Audit of `Data/SPLIT_DATASET_750MS/reports/split_manifest.csv`:

- 1,993 rows total.
- 301 rows are AppleDouble `._*` files (metadata, not audio).
- 1,692 clean audio files.
- 1,692 unique `source_group` values.

That means every clip is its own group. `GroupKFold` by this column is
indistinguishable from a random clip split. If two clips come from the same
original recording, YouTube video, or range session, they can land on opposite
sides of the split.

This is the most likely explanation for optimistic lab numbers that do not
transfer. Fix it before training anything else:

- Group by original recording/video/session, not by output filename.
- Keep a `source_id` and a `clip_id`; the split is on `source_id`.
- Verify that no `source_id` appears in more than one split.
- Hash the split and record it in the run directory.

### 4.4 Balanced prevalence is not field prevalence

A 1:1 test set answers "given one gunshot and one non-gunshot, can the model
rank them?" It does not answer "given a day of audio, how many false alarms per
hour?" The field prior is closer to 1 event per 10,000–1,000,000 windows.

Precision at prevalence $p$, recall $R$, false-positive rate $F$:

$$
\text{Precision} = \frac{Rp}{Rp + F(1-p)}.
$$

For $R = 0.9$:

| Prevalence | FPR 1% | FPR 0.1% | FPR 0.01% |
|---:|---:|---:|---:|
| 1 in 1,000 | 8.3% | 47.4% | 90.0% |
| 1 in 10,000 | 0.9% | 8.3% | 47.4% |
| 1 in 100,000 | 0.09% | 0.9% | 8.3% |

A 1% FPR is not a "good" number in the field. It is a machine that sends
responders to mostly nothing. This is why the system must be optimized and
reported at very low FAR.

### 4.5 Synthetic microphone distortion is not domain shift

The current simulation:

- bandpass 150–8,000 Hz,
- hard clip at 0.60–0.95,
- Gaussian noise at 15–30 dB SNR,
- gain 0.5–1.5.

What it omits:

- microphone acoustic overload point (AOP) and non-linear distortion,
- codec AGC, noise suppression, high-pass filtering, and compression,
- microphone frequency response and directivity,
- wind noise and rain,
- reverberation and distance-dependent low-pass,
- clock drift and multi-mic synchronization,
- sample-rate conversion and resampling artifacts,
- phone body shadowing and hand covering,
- speaker playback non-linearity.

It is a useful *sanity check*. It is not evidence of real-mic invariance.

### 4.6 The "edge latency" measurement is not an edge measurement

A VM on a laptop is not a Raspberry Pi 4, and neither is a Cortex-M4F. VM timing
includes host scheduling noise and excludes real memory bandwidth, cache,
thermal throttling, SD-card I/O, and power management. The 0.09 ms number should
not be used in a paper as an edge result. Measure on the actual board, with the
actual microphone interface, for a sustained run.

### 4.7 The accuracy headline is not the decision metric

The system's job is to decide whether to alert. The relevant operating curve is
recall vs false alarms per hour, with a calibrated threshold and a human-review
policy. Accuracy hides the only trade-off that matters.

---

## 5. What the current data pipeline actually measures

The models are trained on peak-normalized 750 ms clips at 22.05 kHz. That means:

- **Absolute level is discarded.** Peak normalization removes the very cue that
  a gunshot is loud. PCEN then removes more gain variation. This is fine for
  detection but fatal for distance/caliber claims.
- **The attack may be clipped.** If the source recording clipped, no model can
  recover the missing waveform. The 150–170 dB peak is far above a phone/laptop
  AOP.
- **The tail may be truncated.** 750 ms is enough for many close shots, but not
  for long urban reverberation or distant shots. The optimal window is a
  research question, not a constant.
- **The codec may have processed the audio.** Phone recordings often have AGC,
  noise suppression, and high-pass filtering before the app sees samples.
- **Resampling to 22.05 kHz removes high-frequency N-wave content.** At 22.05 kHz
  the Nyquist is 11.025 kHz; the N-wave fine structure is better preserved at
  48/96 kHz.
- **The negative class is not a confuser taxonomy.** "Non-gunshot" mixes speech,
  music, wind, traffic, and impulsive confusers. Aggregating them hides the
  failure modes.

---

## 6. Where the "bioacoustic" claim is currently unsupported

The current model uses PCEN + Bi-GRU, which is inspired by bioacoustic SED. That
is a reasonable engineering choice. But the paper's language sometimes implies
more than the implementation:

| Claim | Current implementation | What would support it |
|---|---|---|
| Cochlear frontend | Slaney mel + PCEN | Gammatone/ERB filterbank, or an explicit justification for the mel approximation |
| Transient physics | 2D conv + GRU | Explicit attack/decay/N-wave descriptors or a waveform stream |
| Adaptation | PCEN | Ablation vs log-mel, and a real-mic test |
| Bioacoustic mechanism | Borrowed from bird/chainsaw work | A gunshot-specific experiment, not a citation to another domain |
| Robustness | Synthetic mic transform | Real multi-mic, multi-site, multi-weather evaluation |

The fix is not more rhetoric. It is either implement the mechanism or soften the
claim.

---

## 7. What to keep, retire, and add

### Keep

- PCEN as one frontend, with a log-mel ablation.
- The CRNN backbone as a baseline.
- Synthetic augmentation as a sanity check, clearly labeled as such.
- The error-audit mindset and the 300-clip confuser suite as a starting point.
- The edge/TinyML direction, with real hardware measurements.

### Retire

- "99% accuracy" as a headline.
- "Zero leakage" until the split is source-grouped and hashed.
- "Domain-shift resilient" from synthetic-only evidence.
- "Bioacoustic" as a label without an explicit mechanism.
- VM latency as an edge result.
- Any citation that cannot be verified.

### Add

- A source-grouped, site-held-out split.
- A confuser taxonomy with sub-labels and hard negatives.
- Long negative recordings for false alarms/hour.
- A calibrated microphone/recorder protocol.
- Multi-mic recordings for TDOA/DOA.
- Real RIRs and multi-mic augmentation.
- Calibration (temperature scaling) and selective prediction.
- Bootstrap confidence intervals by source group.
- A pre-registered experiment ledger (`EXPERIMENTS.md`).

---

## 8. Concrete remediation plan

### Next 2 weeks

1. Rebuild the manifest with `source_id` and `clip_id`. Verify zero group leakage.
2. Freeze and clean the bibliography. Remove the two invalid entries; fix Maher's
   DOI.
3. Recompute all existing metrics with confidence intervals and per-confuser
   breakdowns. Mark them "exploratory, not confirmatory".
4. Write the confuser taxonomy and collect at least 20 clips per class from
   independent sources.

### Next 6 weeks

5. Record 2–4 hours of negative-only audio in the target environment(s), with the
   actual edge microphone. Measure false alarms/hour.
6. Build a calibrated reference set: one measurement mic, known gain, known
   distance, 24-bit/48–96 kHz.
7. Re-run the baseline with the new split and report recall@FAR, AUC-PR, ECE, and
   per-confuser FPR.
8. Add real RIR convolution and wind/codec simulation; validate against real
   recordings.

### Next 3 months

9. Multi-site, multi-mic evaluation. Hold out entire sites, not clips.
10. Add the waveform/N-wave stream and the physics descriptors as separate
    ablations.
11. Calibrate, quantize, and measure on the real edge board for a sustained run.
12. Only then write the reliability claims.

---

## 9. References used in this audit

The verified, corrected bibliography is in `references_foundational.bib`. Core
sources for the claims above:

- R. C. Maher, "Acoustical characterization of gunshots," *IEEE SAFE*, 2007.
- R. C. Maher, "Modeling and signal processing of acoustic gunshot recordings,"
  *IEEE DSP Workshop*, 2006.
- S. D. Beck, H. Nakasone, K. W. Marr, "Variations in recorded acoustic gunshot
  waveforms generated by small firearms," *JASA* 129(4), 2011.
- R. Stoughton, "Measurements of small-caliber ballistic shock waves in air,"
  *JASA* 102(2), 1997.
- A. Chacón-Rodríguez et al., "Evaluation of gunshot detection algorithms,"
  *IEEE TCAS-I* 58(2), 2011.
- A. Ahmed, M. Uppal, A. Muhammad, "Improving efficiency and reliability of
  gunshot detection systems," *ICASSP*, 2013.
- L. K. D. Katsis et al., "Automated detection of gunshots in tropical forests
  using convolutional neural networks," *Ecological Indicators* 141, 2022.
- N. P. García-de-la-Puente et al., "Deep learning models for gunshot detection
  in the Albufera Natural Park," *EUSIPCO*, 2023.
- R. Kabealo et al., "A multi-firearm, multi-orientation audio dataset of
  gunshots," *Data in Brief* 48, 2023.
- R. B. Calhoun et al., "Precision and accuracy of acoustic gunshot location in
  an urban environment," ShotSpotter Tech Note 098 / arXiv:2108.07377, 2021.
- V. Lostanlen et al., "Per-channel energy normalization: Why and how," *IEEE
  SPL* 26(1), 2019.
- A. Mesaros et al., "Sound event detection: A tutorial," *IEEE SPM* 38(5),
  2021.
- V. Hromadová et al., "Frequency response of smartphones at the upper limit of
  the audible range," *ELEKTRO*, 2022.
- L. Sant et al., "A 130 dB SPL 72 dB SNR MEMS microphone...," *IEEE Sensors J.*
  22(8), 2022.
- E. B. Brixen, "Microphones, high wind and rain," *AES Convention 119*, 2005.
- Z. Jones et al., "Examining wind noise reduction effects of windscreens and
  microphone elevation...," *POMA* 42, 2021.
- Y. Koyama et al., "Spatial data augmentation with simulated room impulse
  responses for SELD," *ICASSP*, 2022.
- S. Niu et al., "An experimental study on SELD under realistic testing
  conditions," *ICASSP*, 2023.
