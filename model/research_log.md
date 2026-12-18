# Research Log: Pose-Based Form-Check Model Autoresearch

Goal: Raise form accuracy on unseen people (baseline: 62.4% CV form accuracy for CNN, 60.0% for StatsNet; 48% majority baseline).
Budget: $1.50 total across all runs, T4 GPU only ($0.5904/hr).
Constraints: Do not modify `posefeat.py`. Keep person-grouped cross-validation evaluation.

---

## Baseline
- **Dataset:** 382 videos, 25 people (Side, Front, Diagonal views).
- **Evaluation:** 5-fold cross-validation grouped by person.
- **Baseline Models:**
  - `stats`: Logistic regression on summary statistics -> **60.0% CV form accuracy** (98.6% exercise).
  - `cnn`: 1D-CNN over 96 frames x 14 pose features -> **62.4% CV form accuracy** (98.3% exercise).
- **Chosen Baseline:** `cnn` (62.4% form accuracy).
- **Ivy same-setup baseline (unchanged):** Run `4adbf977e6774618b92390a76caee9f1` on T4 (251s, actual cost $0.0935). Form accuracy **61.85% mean** across person folds (fold means 65.82%, 60.08%, 62.30%, 57.69%, 63.37%; **spread 8.13 pp**, std 2.78 pp), exercise accuracy 98.25%. This is the fair same-setup reference for Experiment 4. Total spent: $0.4075.

---

## Experiments

### Experiment 1: Form Loss Class Weighting / BCE Pos Weight
- **Hypothesis:** Form classification suffers from threshold calibration or decision bias between good and bad form. Applying loss scaling to the binary form loss will improve generalization on unseen subjects.
- **Estimated Cost:** ~$0.05 (~5 mins on T4); Ivy full-timeout ceiling $0.3577 (900s T4).
- **Actual Outcome:** Rerun on Ivy T4 (run `7823ddb6b4c7417badde4e5929c32cdb`, 247s, actual cost $0.0913). Form accuracy **63.04% mean** across person folds (fold means 66.67%, 58.91%, 62.70%, 60.26%, 66.67%; **spread 7.75 pp**, std 3.20 pp), exercise accuracy 98.57%. Baseline 62.4%; delta +0.64 pp, less than the 7.75 pp fold spread. Did not beat the baseline by more than the spread.
- **Status:** Reverted / not kept. Experiment lived in the Ivy program only; `scripts/pose_train.py` confirmed at baseline with `git restore`. Total spent: $0.0913.

### Experiment 2: Increased Regularization & Dropout (Dropout 0.5, Weight Decay 0.05)
- **Hypothesis:** Person-grouped CV shows potential overfitting to training subjects' movement quirks. Higher dropout (0.5) and weight decay (5e-2) in the 1D-CNN will force the model to learn more robust, invariant temporal form features across unseen people.
- **Estimated Cost:** ~$0.05 (~5 mins on T4); Ivy full-timeout ceiling $0.2504 (600s T4).
- **Actual Outcome:** Run on Ivy T4 (run `7e3fa0a5404e4cf28d3b73dc225b7ef7`, 257s, actual cost $0.0934). Form accuracy **60.11% mean** across person folds (fold means 64.56%, 58.91%, 60.32%, 52.56%, 64.20%; **spread 11.99 pp**, std 4.36 pp), exercise accuracy 98.26%. Baseline 62.4%; delta -2.29 pp. Worse than baseline and did not beat it by more than the spread.
- **Status:** Reverted / not kept. Experiment lived in the Ivy program only; `scripts/pose_train.py` confirmed at baseline with `git restore`. Total spent: $0.1847.

### Experiment 3: Expanded CNN Capacity (Width 64 Channels)
- **Hypothesis:** 32 channels may underfit subtle temporal form deviations (e.g. slight knee cave or incomplete range of motion). Widening the CNN to 64 channels with residual connections will increase modeling capacity for form breakdown.
- **Estimated Cost:** ~$0.06 (~6 mins on T4); Ivy full-timeout ceiling $0.2933 (720s T4).
- **Actual Outcome:** Run on Ivy T4 (run `005b07a3e6ec4f9daa7b6a0217e67e06`, 348s, actual cost $0.1293). Form accuracy **63.09% mean** across person folds (fold means 69.20%, 58.91%, 61.51%, 58.33%, 67.49%; **spread 10.86 pp**, std 4.45 pp), exercise accuracy 97.94%. Baseline 62.4%; delta +0.69 pp, less than the 10.86 pp fold spread. Did not beat the baseline by more than the spread.
- **Status:** Reverted / not kept. Experiment lived in the Ivy program only; `scripts/pose_train.py` confirmed at baseline with `git restore`. Total spent across Experiments 1–3: $0.3140.

### Experiment 4: Training-Only Augmentation (Time-Stretch 0.8–1.2× + Gaussian Jitter)
- **Hypothesis:** The baseline augmentation only crops 80–100% of the clip, so the model may overfit temporal speed and subject-specific quirks. Training-only random time-stretch 0.8–1.2× plus Gaussian feature jitter should improve generalization on unseen people versus the same-setup Ivy baseline.
- **Mirroring note:** Left-right mirroring is not applicable to this feature set: all 14 features (joint angles, torso lean, hip/wrist heights and their deltas) are left-right invariant, so mirroring would produce identical feature vectors. It was not applied as fake duplicate data.
- **Estimated Cost:** ~$0.05 (~5 mins on T4); Ivy full-timeout ceiling $0.2504 (600s T4).
- **Actual Outcome:** Run on Ivy T4 (run `3632f2e1fcb344de87bcb2a34f661e5f`, 412s, actual cost $0.1507). Form accuracy **63.90% mean** across person folds (fold means 70.04%, 64.73%, 61.90%, 55.77%, 67.08%; **spread 14.27 pp**, std 4.87 pp), exercise accuracy 98.17%. Ivy baseline 61.85%; delta **+2.05 pp**, less than the 14.27 pp fold spread (vs 62.4% reference: +1.50 pp, also less than the spread). Did not beat the Ivy baseline by more than the spread.
- **Status:** Reverted / not kept. Experiment lived in the Ivy program only; `scripts/pose_train.py` confirmed at baseline with `git restore`. Total spent across all runs: $0.5582.

#### Experiment 4 vs Ivy baseline, fold by fold
Same fold assignment (`fold_seed=0`, 5 person-grouped folds, same 25 people) and same 3 training seeds per fold.

| Fold | Clips | Ivy baseline | Experiment 4 | Difference | Exp 4 better? |
|---|---:|---:|---:|---:|---|
| 0 | 79 | 65.82% | 70.04% | +4.22 pp | Yes |
| 1 | 86 | 60.08% | 64.73% | +4.65 pp | Yes |
| 2 | 84 | 62.30% | 61.90% | -0.40 pp | No |
| 3 | 52 | 57.69% | 55.77% | -1.92 pp | No |
| 4 | 81 | 63.37% | 67.08% | +3.70 pp | Yes |
| **Mean** | **382** | **61.85%** | **63.90%** | **+2.05 pp** | **3 of 5 folds** |

Experiment 4 was better in **3 of 5 folds** (folds 0, 1, and 4) and worse in folds 2 and 3. The +2.05 pp mean gain is smaller than the 14.27 pp spread across folds, so it was reverted.

---

## Baseline Rerun with Per-Clip OOF Predictions (`ecac5075…`)

- **Run:** `ecac507547424edf8cd80a0f599a3eb8` (`baseline-oof-predictions`), T4, 332 s, actual cost **$0.1213**. Unchanged baseline CNN, same data, same person-grouped 5-fold × 3-seed protocol. Evaluation additionally saved per-clip out-of-fold predictions (`model/ivy_results/predictions.json`, `most_missed.json`, `evaluation.json`).
- **Per-seed metrics:** form accuracy **63.65% mean** (fold means 67.09%, 62.40%, 62.30%, 58.97%, 67.49%; spread 8.52 pp, std 3.22 pp), exercise accuracy 98.25%.
- **3-seed averaged form accuracy:** **64.66%** (247/382), exercise accuracy 98.17%; fold means 68.35%, 61.63%, 60.71%, 57.69%, 72.84%.
- **By exercise (3-seed avg, predicted exercise):** squat 64.89% (n=131), push_up 65.89% (n=129), bicep_curl 63.11% (n=122).

#### Baseline rerun vs prior Ivy baseline, fold by fold
Same fold assignment (`fold_seed=0`, 5 person-grouped folds, same 25 people) and same 3 training seeds per fold.

| Fold | Clips | Prior Ivy baseline (`4adb…`) | Rerun (`ecac…`) | Difference | Rerun better? |
|---|---:|---:|---:|---:|---|
| 0 | 79 | 65.82% | 67.09% | +1.27 pp | Yes |
| 1 | 86 | 60.08% | 62.40% | +2.33 pp | Yes |
| 2 | 84 | 62.30% | 62.30% | 0.00 pp | Tie |
| 3 | 52 | 57.69% | 58.97% | +1.28 pp | Yes |
| 4 | 81 | 63.37% | 67.49% | +4.12 pp | Yes |
| **Mean** | **382** | **61.85%** | **63.65%** | **+1.80 pp** | **4 better, 1 tie** |

### Per-exercise best form cutoff (3-seed averaged OOF probabilities)
Cutoffs selected by sweeping thresholds 0.01–0.99 on the same out-of-fold predictions; these are descriptive/optimistic and not an independent held-out validation result.

| Grouping | Exercise | Best cutoff | Accuracy at cutoff | Accuracy at 0.5 |
|---|---|---:|---:|---:|
| Predicted exercise (deployment-consistent) | squat | 0.60 | 67.94% | 64.89% |
| Predicted exercise | push_up | 0.60 | 68.22% | 65.89% |
| Predicted exercise | bicep_curl | 0.38 | 64.75% | 63.11% |
| True exercise | squat | 0.63 | 69.23% | 66.15% |
| True exercise | push_up | 0.60 | 68.46% | 65.38% |
| True exercise | bicep_curl | 0.38 | 64.75% | 62.30% |

- **Overall with per-exercise cutoffs (predicted exercise): 67.02%** (256/382), +2.36 pp over the 0.5 cutoff.
- **Overall with per-exercise cutoffs (true exercise): 67.54%** (258/382).

### Nested-CV validation of per-exercise cutoffs (honest estimate)
Procedure: for each held-out fold, choose per-exercise cutoffs on the other 4 folds' OOF predictions (3-seed averaged `p_bad`, threshold grid 0.01–0.99, maximize accuracy, tie-break closest to 0.5), then score the held-out fold; rotate over all 5 folds. Computed locally from `model/ivy_results/predictions.json`; no new Ivy runs.

| Held-out fold | n | Chosen cutoffs (squat / push_up / bicep_curl) | Held-out form accuracy |
|---|---:|---|---:|
| 0 | 79 | 0.66 / 0.04 / 0.59 | 62.03% |
| 1 | 86 | 0.63 / 0.06 / 0.27 | 55.81% |
| 2 | 84 | 0.60 / 0.60 / 0.38 | 60.71% |
| 3 | 52 | 0.60 / 0.06 / 0.38 | 57.69% |
| 4 | 81 | 0.32 / 0.81 / 0.38 | 66.67% |
| **Overall** | **382** | — | **60.73% (232/382)** |

- **Honest form accuracy with per-exercise cutoffs (predicted exercise): 60.73%** (232/382), **lower** than the 3-seed averaged 0.5 threshold (64.66%, 247/382).
- True-exercise grouping nested CV: **62.83%** (240/382; fold accuracies 69.62%, 56.98%, 60.71%, 59.62%, 66.67%).
- Nested single global cutoff: **63.87%** (244/382), also below 0.5.
- Conclusion: the in-sample 67.02% / 67.54% per-exercise cutoff gains do not generalize; chosen cutoffs swing widely across outer folds (e.g., push_up 0.04–0.81). **Keep the 0.5 threshold.**

### Most-missed clips (3-seed averaged OOF predictions)
- **83 clips** were missed by all 3 seeds; the 3-seed average misclassified **135 clips** (70 bad→good, 65 good→bad).
- Full top-40 list: `model/ivy_results/most_missed.json`; full per-clip predictions: `model/ivy_results/predictions.json`.

| # | Clip | True | p_bad (3-seed avg) | Predicted | Seeds wrong |
|---:|---|---|---:|---|---:|
| 1 | `push_up/bad/subject_003_push_up_bad_diagonal.mp4` | bad | 0.000 | good | 3/3 |
| 2 | `squat/bad/subject_020_squat_bad_side.mp4` | bad | 0.000 | good | 3/3 |
| 3 | `push_up/bad/subject_024_push_up_bad_side.mp4` | bad | 0.000 | good | 3/3 |
| 4 | `bicep_curl/bad/subject_011_bicep_curl_bad_side.mp4` | bad | 0.000 | good | 3/3 |
| 5 | `squat/bad/subject_020_squat_bad_front.mp4` | bad | 0.000 | good | 3/3 |
| 6 | `squat/good/subject_014_squat_good_front.mp4` | good | 1.000 | bad | 3/3 |
| 7 | `push_up/good/subject_005_push_up_good_diagonal.mp4` | good | 1.000 | bad | 3/3 |
| 8 | `squat/good/subject_026_squat_good_side.mp4` | good | 1.000 | bad | 3/3 |
| 9 | `push_up/good/subject_017_push_up_good_front.mp4` | good | 1.000 | bad | 3/3 |
| 10 | `squat/good/subject_019_squat_good_front.mp4` | good | 1.000 | bad | 3/3 |

### Frame-check notes on 4 most-missed clips (`view_frames`, 5 sampled frames each)
Clips were imported to Ivy project `spotter-most-missed-clips` (`82ed7e3fefbd`) for inspection; no checkpoints or videos were downloaded to the repo.

- **`subject_020_squat_bad_side`** (labeled bad; model p_bad 0.000, predicted good): side-view squat shows noticeable forward torso lean through the rep. **Label bad is plausible**, not obviously wrong.
- **`subject_005_push_up_good_diagonal`** (labeled good; model p_bad 1.000, predicted bad): diagonal push-ups look controlled with a fairly straight body and no obvious hip sag. **Label good looks right**; model likely wrong.
- **`subject_011_bicep_curl_bad_side`** (labeled bad; model p_bad 0.000, predicted good): side-view curls show torso lean/elbow travel and some swing. **Label bad is plausible.**
- **`subject_014_squat_good_front`** (labeled good; model p_bad 1.000, predicted bad): front-view deep squats show upright torso and knees tracking outward. **Label good looks right**; model likely wrong.
- **Caveat:** judgments are from 5 sampled frames per clip; subtle form issues could be missed.

---

## Summary Table

| Run | Change | Form acc mean | Fold spread | Exercise acc | Delta vs baseline | Cost | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| Original baseline (`model/pose_metrics.json`) | unchanged CNN | 62.40% | 55.8–70.9% (fold×seed) | 98.25% | — | — | Reference |
| Ivy baseline (`4adbf977…`) | unchanged CNN, same setup | 61.85% | 8.13 pp | 98.25% | -0.55 pp vs 62.4% | $0.0935 | Reference |
| Experiment 1 (`7823ddb6…`) | form loss weight 1.5 | 63.04% | 7.75 pp | 98.57% | +0.64 pp vs 62.4% | $0.0913 | Reverted |
| Experiment 2 (`7e3fa0a5…`) | dropout 0.5 + weight decay 0.05 | 60.11% | 11.99 pp | 98.26% | -2.29 pp vs 62.4% | $0.0934 | Reverted |
| Experiment 3 (`005b07a3…`) | CNN width 64 | 63.09% | 10.86 pp | 97.94% | +0.69 pp vs 62.4% | $0.1293 | Reverted |
| Experiment 4 (`3632f2e1…`) | time-stretch 0.8–1.2× + Gaussian jitter (mirroring no-op) | 63.90% | 14.27 pp | 98.17% | +2.05 pp vs Ivy baseline | $0.1507 | Reverted |
| Baseline rerun with OOF predictions (`ecac5075…`) | unchanged CNN; per-clip OOF predictions saved | 63.65% (3-seed avg 64.66%) | 8.52 pp | 98.25% | +1.25 pp vs 62.4% (+1.80 pp vs Ivy baseline) | $0.1213 | Reference / analysis |

**Total spent:** $0.6795 of $1.50 (remaining: $0.8205).

---

## Post-run Analysis

### Latest baseline rerun (`ecac5075…`)
- Per-clip OOF predictions are saved in `model/ivy_results/predictions.json`, `most_missed.json` and `evaluation.json`; summary metrics for all earlier runs are in `model/ivy_results/run_*_metrics.json`, `earlier_runs_summary.json` and `all_runs_summary.json`.
- 3-seed averaged form accuracy: **64.66%** (247/382). In-sample per-exercise cutoffs (squat 0.60, push_up 0.60, bicep_curl 0.38) gave 67.02% by predicted exercise (67.54% by true exercise), but nested CV (cutoff chosen on 4 folds, scored on the 5th) gives only **60.73%** (232/382) by predicted exercise (62.83% by true exercise), worse than the 0.5 cutoff; keep 0.5.
- **83 clips** missed by all 3 seeds; **135 clips** misclassified by the 3-seed average (70 bad→good, 65 good→bad). Top misses and frame-check notes are above; full top-40 in `most_missed.json`.
- **Fold 3 composition (computed locally from `slice/labels_allviews.csv`, same `fold_seed=0`):** subjects `004, 014, 019, 023, 026` (52 clips, the smallest fold; other folds have 79, 86, 84, 81 clips). Fold 3 contains the only two single-exercise people — subject `023` (4 clips, push_up only, no front view) and subject `026` (3 clips, squat only, all good) — and four of the five people (`014, 019, 023, 026`) had clips removed during data cleaning. Fold 3 was the hardest fold for the Ivy baseline (57.69%), Experiment 4 (55.77%) and the rerun (58.97%).
- **Total spent:** $0.6795 of $1.50 (remaining: $0.8205). Latest run actual cost $0.1213.
