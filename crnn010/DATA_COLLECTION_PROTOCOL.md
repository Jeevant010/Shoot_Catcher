# DATA COLLECTION PROTOCOL — Real Gunshot Audio for `crnn010`

**Goal:** produce a small, honest, calibrated, source-grouped dataset that can
support reliability claims — before scaling to thousands of clips.

This protocol is deliberately conservative. One well-run day at a range with
metadata is worth more than 100,000 random YouTube clips.

---

## 0. Non-negotiables

1. **Safety and law first.** Licensed range, qualified safety officer, legal
   permits, hearing protection, no modifications to firearms, no live fire in
   residential areas.
2. **Raw audio is immutable.** Never overwrite a raw file. All processing writes
   a new file and records the transformation.
3. **Calibrate or label "uncalibrated".** A dBFS number without a calibration
   offset is not SPL.
4. **One source ID per session/recording.** Splits are by source, not by clip.
5. **Record the confusers.** Negative-only hours are as important as gunshots.
6. **Log the chain.** Mic model, serial, gain, sample rate, bit depth, filters,
   firmware, app version, phone model.
7. **Do not use phone speakers as the source.** Use live fire or a measured
   high-SPL playback system.
8. **Human review of every claim.** Automated alerts in a public-safety system
   need a review policy and an audit trail.

---

## 1. Study design

### 1.1 What we are trying to estimate

- Recall at false-alarm rates of 5%, 1%, 0.1%, and (eventually) 0.01%.
- False alarms per hour on real ambient/confuser audio.
- Performance vs distance, angle, SNR, microphone, and environment.
- Calibration and selective prediction.
- Localization accuracy if multiple mics are used.

### 1.2 Minimum viable campaign (one day)

| Factor | Minimum | Better |
|---|---|---|
| Sites | 1 outdoor range + 1 indoor/urban | 2 outdoor + 1 indoor + 1 forest |
| Firearms | 1 pistol + 1 rifle | 2 pistols + 2 rifles + shotgun |
| Ammunition | 1 supersonic + 1 subsonic | multiple bullet weights/loads |
| Distances | 3, 10, 30 m | 3, 10, 30, 100, 200 m |
| Angles | 0°, 90°, 180° | 0, 45, 90, 135, 180° |
| Repetitions | 10 shots per condition | 20+ |
| Mics | 1 reference + 1 edge | 1 reference + 2 edge + 4–8 array |
| Sample rate | 48 kHz | 96–192 kHz for reference |
| Bit depth | 24-bit | 24-bit |
| Negatives | 10 min per site | 1–2 hours per site |
| Confusers | 5 classes | 15–20 classes |

A full factorial design explodes quickly. Start with a **core matrix**: 2 firearms
× 3 distances × 2 angles × 10 shots = 120 events per site. Add conditions after
the pipeline works.

### 1.3 What to record

**Positives**

- Live fire, one shot per file where possible, plus multi-shot strings.
- Keep 2–5 s before and after each shot.
- Record the event time (sample index) for event-level labels.
- Note whether the shot is supersonic/subsonic and whether the N-wave is visible.

**Negatives**

- Ambient at each site (wind, traffic, birds, rain, HVAC).
- Hard confusers: fireworks, firecracker, balloon pop, backfire, car exhaust,
  hammer, nail gun, door slam, metal impact, thunder, construction, crowd,
  music, engine, chainsaw, siren, drone, helicopter, gunshot in media.
- Long continuous recordings (30–60 min) for false alarms/hour.

**Metadata**

- Everything in the schema below. If it is not logged, it did not happen.

### 1.4 Existing public datasets and how to use them

| Dataset | What it is | Good for | Not good for |
|---|---|---|---|
| **Kabealo et al. 2023** (Data in Brief; Zenodo `10.5281/zenodo.7004819`) | 2,148 clips, 4 firearms, 8-channel arrays, multi-orientation, time-synchronized | DoA, multi-mic robustness, real range audio | Close-range AOP study; long negatives |
| **ShotSpotter live-fire sample** (GitHub `ShotSpotter/research.accuracy-of-gunshot-location`; IEEE DataPort `10.21227/a4vg-7e81`) | Urban live-fire recordings from deployed sensors, with metadata | Real urban propagation, multilateration, sensor audio | Controlled mic comparison; confuser taxonomy |
| **UNS-ESSE 2024** (EUSIPCO; Zenodo `10.5281/zenodo.10792703`) | 8-channel MEMS array, gunshot/boom/shatter, urban | Spatial events, MEMS array realism | Long-duration false alarms |
| **MAD 2024** (Scientific Data, `10.1038/s41597-024-03511-w`) | ~12 h military hazard audio (gunshots, shelling, explosions, jets) | Hard negatives, military domain | Calibrated SPL; consumer-mic domain |
| **FSD50K / AudioSet** | General audio with a gunshot class | Confuser mining, pretraining, negative diversity | Field reliability; known mic/geometry; clean labels |
| **Katsis et al. 2022** (Ecological Indicators, `10.1016/j.ecolind.2022.109128`) | Annotated tropical-forest recordings, gunshots vs background | Real forest negatives, two-stage pipeline | Urban/indoor; close-range transients |
| **Your own campaign** | Calibrated live fire + confusers + long negatives | The only set that supports field claims | Nothing — this is the one you need |

Rules:

- Never train on one public corpus and test on another split of the same corpus
  without checking source/video overlap.
- Public web audio is a **domain**, not a reference. It has unknown AGC, codec,
  mic, distance, and editing.
- Use public data to pretrain/mine confusers; use your own calibrated campaign to
  make claims.

---

## 2. Equipment

### 2.1 Reference chain (ground truth)

| Item | Specification | Why |
|---|---|---|
| Measurement microphone | 1/4" or 1/2" condenser, high-SPL capable, calibrated | Known response and SPL |
| Calibrator | Pistonphone 94 or 114 dB SPL, 1 kHz | Absolute calibration |
| Preamp / recorder | 24-bit, 96–192 kHz, no AGC | Raw capture |
| Windscreen | Outdoor foam/porous, sized for the mic | Wind noise |
| SPL meter | Class 1 or 2, calibrated | Independent check |
| Tripod/stand | Stable, measured height | Geometry |
| Cabling | Balanced, short, strain-relieved | Noise/hum |
| Notes | Paper/tablet form | Metadata |

If a high-SPL measurement mic is not available, use the best calibrated mic with
a known pad/attenuator, and record the attenuator value. Do not guess.

### 2.2 Edge chain (the actual product)

| Item | Specification | Why |
|---|---|---|
| MEMS/electret mic | AOP ≥ 130 dB SPL, SNR ≥ 65 dB(A) | Survive close shots |
| Interface | I2S/PDM/analog, known clock | Deterministic capture |
| ADC | 24-bit, 48 kHz | Headroom/bandwidth |
| Windscreen/port | Outdoor-rated | Wind/rain |
| Storage | Raw WAV/FLAC, enough for hours | No compression |
| Power | Battery/solar, logged | Field realism |
| Enclosure | Known acoustic port, no rattles | Avoid self-noise |

Record the edge chain simultaneously with the reference chain. The difference
between them is the domain gap you need to model.

### 2.3 Multi-mic array (optional but recommended)

- 4–8 omnidirectional mics on a rigid frame.
- Inter-mic spacing: 10–50 cm for a compact array; larger for better angular
  resolution.
- Shared clock or GPS PPS; measure positions to millimeter accuracy.
- Record all channels in one file (or synchronized files) with a common trigger.
- Measure the array response and any shadowing from the frame.

### 2.4 Representative hardware (verify current specs before buying)

These are example *families*, not endorsements. Check AOP, SNR, frequency
response, and interface on the current datasheet.

| Role | Example families | Check |
|---|---|---|
| Reference mic | GRAS 46AE/40DP, Brüel & Kjær 4189, Earthworks M30 | Calibration certificate, high-SPL option |
| Calibrator | Brüel & Kjær 4231, GRAS 42AP | 94/114 dB, 1 kHz |
| Recorder | Zoom F6/F3, Sound Devices MixPre-6 II, RME Fireface | 24-bit, 96–192 kHz, no AGC |
| SPL meter | Brüel & Kjær 2250, NTI XL2, Class 2 meter | Calibration date |
| Edge MEMS | Infineon IM69D130, Knowles SPH series, InvenSense ICS series | AOP, SNR, port, PDM/I2S |
| Array | MiniDSP UMA-8, ReSpeaker 4/6-mic, custom PCB | Geometry, sync, channel count |
| Windscreen | Rycote/foam/porous metal | Wind speed rating, acoustic effect |
| Edge compute | Raspberry Pi 4/5, ESP32-S3, Arduino Nano 33 BLE Sense | Real-board timing, I2S, power |

A consumer phone or laptop is a **domain to test**, not the reference chain. If
the only available microphone is a phone, record that fact and do not claim
calibrated SPL or N-wave analysis.

### 2.5 Playback (only if live fire is impossible)

- High-SPL compression driver/horn or a line array, not a phone.
- Measured SPL at the mic; characterize the speaker response and distortion.
- Use only for controlled robustness sweeps, clearly labeled as playback.
- Do not claim N-wave or absolute-SPL realism from playback.

---

## 3. Calibration procedure

1. Warm up the recorder and mic for the manufacturer's recommended time.
2. Attach the pistonphone to the reference mic; set the calibrator to 94 or
   114 dB SPL at 1 kHz.
3. Record 30 s of the calibration tone with the exact gain used in the field.
4. Compute the RMS dBFS of the tone (excluding transients).
5. Compute $K = L_{\text{cal}} - L_{\text{dBFS}}$.
6. Repeat at the end of the session. If $K$ drifts by more than ~0.5 dB,
   investigate.
7. For the edge mic, compare its response to the reference with a swept sine or
   pink noise at several levels. Save the measured frequency response and any
   equalization filter.
8. Record the mic serial, gain, and calibration in the metadata.

**Do not** change gain mid-session without logging it. If you must, record a new
calibration tone and a new `gain_id`.

---

## 4. Metadata schema

Use one row per file in `manifest.csv`, plus one row per event in
`events.csv` if a file contains multiple shots.

### `manifest.csv`

```csv
file,source_id,clip_id,site_id,session_id,recorded_at,microphone,mic_serial,mic_aop_db,mic_sensitivity_mv_pa,gain_db,calibration_k_db,sample_rate_hz,bit_depth,channels,height_m,azimuth_deg,distance_m,environment,weather,wind_mps,temperature_c,recorder,app_version,notes
```

### `events.csv`

```csv
file,event_id,label,subtype,start_sample,end_sample,start_time_s,distance_m,azimuth_deg,supersonic,clip_ratio,snr_db,annotator,confidence,notes
```

Labels:

- `gunshot` / `ambient` / `confuser` / `unknown`
- Subtypes: `pistol`, `rifle`, `shotgun`, `firework`, `backfire`, `hammer`,
  `door_slam`, `thunder`, `balloon`, `music`, `speech`, `vehicle`, `wind`,
  `rain`, `animal`, etc.

Do not force an uncertain event into a binary label. Use `unknown` and exclude it
from training or handle it as an open-set class.

---

## 5. Recording procedure (step by step)

### Before the session

- Confirm permits, range rules, safety officer, and hearing protection.
- Charge batteries; format storage; check clocks.
- Test the full chain at home: mic → preamp → recorder → file → analysis.
- Print the metadata form and the shot log.
- Label files with a session prefix, e.g. `S20261114_rangeA`.

### At the site

1. Set up the reference mic at the primary distance/angle. Measure height and
   distance with a tape/laser.
2. Set up the edge node(s) at the same or known positions. Record orientation.
3. Record 60 s of silence/ambient before any shots.
4. Record the calibration tone.
5. Fire the planned shots. Announce each shot; log the shot number.
6. After each block, record 60 s of ambient.
7. Move to the next distance/angle; repeat.
8. At the end, record the calibration tone again and 5–10 min of ambient.
9. Photograph the setup, including mic positions and obstacles.
10. Export raw files; do not edit in the field.

### After the session

- Copy raw files to two locations; verify checksums.
- Back up the paper log and photographs.
- Run the quality-control script (below).
- Annotate events; do not rely on the peak detector alone.
- Freeze the manifest and compute a hash.

---

## 6. Quality control

Run these checks on every file before it enters the dataset:

| Check | Pass criterion | Action if fail |
|---|---|---|
| Readable / correct duration | Matches log | Reject |
| Sample rate / bit depth | As configured | Reject or resample with record |
| Channels | Expected | Reject |
| DC offset | Small relative to RMS | High-pass with record |
| Clipping | Clip ratio < threshold | Flag; keep but mark |
| SNR | Above task threshold | Flag; keep for hard set |
| Wind | Low-frequency coherence/slope | Flag; exclude from clean set |
| Duplicate | Hash/perceptual similarity | Remove duplicate |
| Label | Event present at logged time | Re-annotate |
| Metadata | All required fields | Reject until fixed |

A useful rule: **never delete a hard example.** Mark it. The hard examples are the
dataset.

### Duplicate and leakage detection

- Hash exact files.
- Compute perceptual/spectral fingerprints for near-duplicates.
- Check for the same `source_id` across splits.
- Check for the same video/audio source split into clips.
- Check for resampled/re-encoded copies of the same event.

If in doubt, group conservatively. A slightly smaller clean set is better than a
leaky large one.

---

## 7. Splits

### 7.1 Grouping hierarchy

```
site_id
  └── session_id
        └── source_id (recording/event)
              └── clip_id
```

Split on `source_id` and, for the final evaluation, on `site_id`.

- **Train:** some sources/sites.
- **Val:** different sources; same sites is acceptable for early stopping.
- **Test:** held-out sources and, for the final claim, held-out sites.
- **External:** a completely different corpus/microphone/environment.

### 7.2 Split rules

- No source appears in two splits.
- No near-duplicate crosses the boundary.
- The test set is opened once per experiment.
- Thresholds are selected on validation.
- Report confidence intervals by source group, not by window.

### 7.3 Dataset versions

- `v0.1`: 1 site, 2 firearms, 3 distances, 10 shots each, 1 h negatives.
- `v0.2`: + confusers, + 1 site, + array.
- `v1.0`: multi-site, multi-mic, multi-season, external corpus.

Version the manifest and hash it. A dataset without a version is not a dataset.

---

## 8. Ethics, privacy, and law

- Record only in lawful settings with permission.
- Do not record bystanders' conversations; minimize and delete irrelevant audio.
- Do not deploy surveillance without community consent and a governance policy.
- Keep raw audio access-controlled; publish only derived features or consented
  samples.
- Document false-alarm consequences; a wrong alert can endanger people.
- Human review and an appeal process are part of the system, not an add-on.
- Follow local firearms, noise, privacy, and data-protection law.

---

## 9. Minimal first campaign checklist

### Hardware

- [ ] Reference mic + calibrator + recorder
- [ ] Edge node with characterized mic
- [ ] Windscreens, stands, cables
- [ ] SPL meter
- [ ] Storage, batteries, backup
- [ ] Tape/laser, thermometer, anemometer

### Paperwork

- [ ] Range permit / safety plan
- [ ] Metadata form
- [ ] Shot log
- [ ] Consent/privacy note if anyone is visible/audible
- [ ] Data management plan

### Capture

- [ ] Calibration tone (start)
- [ ] Ambient (60 s)
- [ ] Shots per condition (10+)
- [ ] Ambient after each block
- [ ] Confusers (if safe/legal)
- [ ] Calibration tone (end)
- [ ] Photos and notes

### Post

- [ ] Two copies + checksums
- [ ] QC report
- [ ] Event annotation
- [ ] Manifest + hash
- [ ] Split audit
- [ ] Run directory for the first baseline

---

## 10. Budget tiers

| Tier | Reference mic | Recorder | Edge node | Approx. capability |
|---|---|---|---|---|
| **Minimum** | Used 1/2" measurement mic + calibrator | 24-bit handheld/interface | Dev board + I2S MEMS | Calibrated reference, one edge domain |
| **Good** | 1/4" high-SPL measurement mic + calibrator | 24-bit/96 kHz multi-channel | Custom node + characterized MEMS | Multi-distance, multi-angle, array |
| **Best** | Calibrated 1/2" free-field mic set | 24-bit/192 kHz multichannel | Rugged node + 4–8 mic array | Publication-grade, multi-site |

Do not spend the budget on GPUs before the microphone and calibration are solved.
A $300 calibration setup will improve the science more than a $3,000 GPU.

---

## 11. Common failure modes

| Failure | Symptom | Fix |
|---|---|---|
| Clipped reference | Flat-topped waveform | Pad/attenuate; re-record |
| AGC enabled | Level changes between shots | Disable AGC; verify raw |
| Wrong gain metadata | SPL offset | Calibration tone + log |
| Mic covered | Muffled, low HF | Reposition; photograph |
| Wind | Low-frequency rumble | Windscreen; flag; re-record |
| Ground reflection | Comb filtering | Raise mic; measure height |
| Clock drift | TDOA bias | Shared clock/GPS |
| Same source in train/test | Inflated metrics | Source grouping |
| Phone playback | Unrealistic spectrum/SPL | Live fire/high-SPL source |
| Balanced test only | Fake precision | Long negatives; FAR/hour |

---

## 12. What "done" looks like

A first campaign is done when:

1. Every file has a source ID and a complete metadata row.
2. The calibration offset is known and stable.
3. The split has zero source/site leakage.
4. The negative set is measured in hours, not clips.
5. The confuser taxonomy has at least 10 subclasses.
6. The baseline reports recall@FAR with confidence intervals.
7. The error audit has been listened to by a human.
8. The raw data, manifest, and split hash are archived.

Then, and only then, train the next model.
