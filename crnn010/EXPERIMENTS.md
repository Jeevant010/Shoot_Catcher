# EXPERIMENTS — Ledger and Protocol

Every claim in `crnn010` must trace to a run directory. This file is the single
source of truth for what was tried, what it cost, and what it proved.

---

## 1. Non-negotiables

1. **Baseline first.** No result is interpretable without a Model 04 reproduction
   (E0) on the same split, frontend statistics, and metrics.
2. **One factor per experiment.** If two things change, the result explains
   neither.
3. **Source-grouped splits.** No event, recording, or source video may appear in
   more than one split. Hash the manifest and record it.
4. **Thresholds on validation only.** Test is opened once per experiment.
5. **Report the bad numbers.** Per-confuser failures and worst-case SNR belong in
   every report.
6. **Run directory or it did not happen.** Config, commit, seed, metrics, and
   artifacts are mandatory.
7. **Report the measurement floor.** A FAR claim is meaningless if the test set
   cannot resolve it. See §2.
8. **Reference integrity.** No citation enters a report unless its DOI/full text
   has been verified. See `references_foundational.bib`.

---

## 2. Measurement floor

The smallest non-zero false-positive rate a test set can resolve is `1 / N_neg`
for independent negative windows. For a 95% upper bound with zero observed false
positives, the rule of three requires roughly `N_neg >= 3 / target_FAR`.

| Target FAR | Minimum independent negatives |
|---:|---:|
| 5% | 60 |
| 1% | 300 |
| 0.1% | 3,000 |
| 0.01% | 30,000 |

The current cleaned test split has **22 negative clips** → minimum non-zero FPR
**4.55%**. A 300-clip balanced benchmark with 100 negatives → minimum FPR **1%**.
Neither can support a 0.1% claim, and the 1% claim is one clip.

Before E0, run **E-1: data audit**:

- rebuild the manifest with `source_id` (original recording/session), not the
  filename;
- verify zero source/site leakage;
- count independent negatives and compute the achievable FAR floor;
- hash the split;
- if the floor is above the target, stop and collect more negatives.

Overlapping sliding windows do not increase independent sample size. Confidence
intervals are computed by source group, not by window.

---

## 3. Reference integrity

The prior bibliography contains two unverifiable entries (`saha2025`,
`valero2020`) and one wrong DOI (`maher2007`). See `PRIOR_WORK_AUDIT.md` §3.

Rules:

- Remove the two invalid entries from any manuscript or report.
- Use `references_foundational.bib` for acoustics, microphones, and DSP.
- Verify every DOI with Crossref before submission.
- Do not cite a paper you have not opened.

---

## 4. Split protocol

```
train / val / test          fixed, source-grouped
confuser suite              held-out hard negatives
long recordings             held-out, hours of negative audio
cross-corpus                leave-one-corpus-out
```

Rules:

- Group ID is derived from the source recording, not the filename stem alone.
  Verify against the manifest before trusting a split.
- Never oversample a group across the split boundary.
- Keep a `reports/split_manifest.csv` with group IDs and a SHA-256 of the split.
- Any new data added after a run invalidates the comparison; start a new epoch of
  experiments.

---

## 5. Metrics (primary → secondary)

| Metric | Role |
|---|---|
| Recall @ 0.1% / 1% / 5% FAR | primary decision metric |
| AUC-PR | ranking quality under imbalance |
| Per-confuser FPR | reliability |
| Cross-corpus recall | generalization |
| ECE / Brier | calibration |
| Latency / size / MACs | deployability |
| AUC-ROC, accuracy | continuity with prior reports only |

Event-level (sliding window) metrics are required for any deployment claim.
Clip-level metrics alone are insufficient.

---

## 6. Run naming

```
E<id>_<slug>__<YYYYMMDD>__<git-sha7>
```

Example: `E2_hardneg__20261026__a1b2c3d`

Every run writes:

```
outputs/runs/<run_id>/
├── config.yaml
├── split_hash.txt
├── metrics.json
├── history.csv
├── confusion.png
├── pr_curve.png
├── reliability.png
├── attention_examples/
├── model.keras
└── model_int8.tflite
```

The notebook can load a run directory and re-print metrics without retraining.

---

## 7. Planned ledger

| ID | Experiment | Factor under test | Gate to pass |
|---|---|---|---|
| E-1 | Source-grouped data audit | split integrity + FAR floor | zero source/site leakage; FAR floor below target |
| E0 | Model 04 reproduction | — | reproducible on the audited split (not a truth claim) |
| E1 | + physics descriptors | descriptor stream | recall@1% FAR +2 pp |
| E2 | + hard-negative curriculum | negative mining | confuser FPR −30% relative |
| E3 | + multi-resolution frontend | fine + coarse views | distant-shot recall +3 pp |
| E4 | + waveform stream | raw-waveform branch | impulsive confuser FPR −20% relative |
| E5 | + auxiliary heads | multi-task supervision | AUC-PR +1 pp, ECE −0.02 |
| E6 | + QAT / INT8 | deployable precision | < 1 pp drop, < 300 KB |
| E7 | − PCEN (log-mel) | frontend contribution | expected drop, quantifies H1 |
| E8 | − augmentation | augmentation contribution | expected drop, quantifies robustness |
| E9 | cross-corpus evaluation | generalization | report gap honestly |
| E10 | ensemble + selective prediction | uncertainty | error capture at 90% coverage |
| E11 | real microphone / field validation | domain gap | recall@1% FAR within 2 pp of lab |

Status values: `planned`, `running`, `passed`, `failed`, `inconclusive`.

Update the **Status** column below as work happens:

| ID | Status | Run ID | One-line result |
|---|---|---|---|
| E-1 | passed | `build_manifest.py` | 0 leaking sources; test has 397 negatives from 308 sources (was 22). Old split: negatives came from 9 recordings, 6 of them in more than one split |
| E0 | planned | — | — |
| E1 | planned | — | — |
| E2 | planned | — | — |
| E3 | planned | — | — |
| E4 | planned | — | — |
| E5 | planned | — | — |
| E6 | planned | — | — |
| E7 | planned | — | — |
| E8 | planned | — | — |
| E9 | planned | — | — |
| E10 | planned | — | — |
| E11 | planned | — | — |

### Model 04 on the source-grouped split

Scored with `train.py --eval-04`: 750 ms windows every 250 ms, file score = highest
window. Model 04 was trained on clips from the `val` and `test` firearms, so those
two rows flatter it; `edge` and `freesound` are new to it.

| Split | Recall, threshold 0.5 | Files falsely flagged | Recall at 1% val FAR | Files falsely flagged |
|---|---:|---:|---:|---:|
| test | 98.6% | 12.3% | 47.1% | 0.0% |
| edge (other corpus) | 98.7% | — | 32.8% | — |
| freesound (300-clip set) | 65.0% | 30.8% | 4.0% | 1.5% |

---

## 8. Acceptance gates for replacing Model 04

A candidate may replace Model 04 in deployment only if **all** hold:

1. Recall@1% FAR is at least equal on the primary test split.
2. Recall@1% FAR is strictly better on the confuser suite.
3. Cross-corpus recall is not worse by more than 2 pp.
4. INT8 size < 300 KB and latency < 50 ms/window on the target device.
5. ECE < 0.05 after calibration.
6. No new failure mode in the error audit.
7. The run is reproducible from a clean environment.

If any gate fails, the candidate is an ablation, not a replacement.

---

## 9. Error audit checklist

For each run, listen to at least 20 errors per category and record:

- True positive with low confidence — why?
- False positive — which confuser, what did attention focus on?
- False negative — distance, SNR, overlap, clipping?
- Boundary error — event at the edge of the 750 ms window?
- Domain error — microphone, environment, corpus?

Tag each error with one of: `confuser`, `snr`, `distance`, `window`, `label`,
`domain`, `unknown`. The tag distribution drives the next experiment.

---

## 10. Report template

```markdown
## E<id> — <title>

- **Date / commit / seed:**
- **Change:** one sentence.
- **Data / split hash:**
- **Training:** epochs, batch, LR, augmentation, class weights.
- **Results:**
  - recall@0.1% FAR: x% (baseline y%)
  - recall@1% FAR: x% (baseline y%)
  - AUC-PR: x (baseline y)
  - confuser FPR: x% (baseline y%)
  - ECE: x (baseline y)
- **Error audit:** dominant tag and examples.
- **Verdict:** passed / failed / inconclusive.
- **Next action:** one concrete step.
```

---

## 11. Compute and cost log

| Run | Hardware | Wall time | Notes |
|---|---|---|---|
| E0 | — | — | — |

Record this. It prevents "just train it again" from becoming the default answer.

---

## 12. Versioning

- `configs/` holds frozen configurations for reported runs.
- `requirements.txt` is the environment contract. Pin versions for reported runs.
- The notebook is the narrative; scripts may be extracted later, but the notebook
  must always remain runnable from a clean checkout.
- Do not edit a reported run in place. Create a new run ID.
