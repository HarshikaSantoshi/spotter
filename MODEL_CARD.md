# Model card: Spotter pose model

**File:** `web/model/pose_model.onnx` (53 KB, ONNX opset 17)

**What it does:** Reads 96 time steps of 14 pose features from a short exercise video. It returns:
- `exercise_probs`: probabilities for squat, push-up and bicep curl
- `bad_form_probs`: for each exercise, the chance that the form needs work. Read the one for the predicted exercise.

**Inputs:** `features`, float32 `[batch, 96, 14]`. Built from MediaPipe Pose Landmarker (full) world landmarks, sampled at 5 fps, on the side of the body facing the camera. The 7 features are knee, hip, elbow and shoulder angles (divided by 180), torso lean from vertical (divided by 90), hip height and wrist height (in torso lengths). Each is resampled to 96 steps, and its step-to-step change is added. Missing frames copy the nearest frame where the person was found. Reference code: `scripts/posefeat.py`, with a matching browser port in `web/posefeat.js`.

**Architecture:** 3-layer dilated 1D-CNN with residual connections, average and max pooling, and two heads. Input normalization is built into the model.

**Training data:** 382 videos from 25 people (side 130, front 127, diagonal 125), 190 good and 192 bad. Source: Mendeley Data DOI 10.17632/kgbb3yn47p.3, CC BY 4.0. Duplicate clips and clips labeled both good and bad were removed. See `model/data_cleaning.md`.

**Training:** AdamW, 250 epochs, batch 16. Augmentation: random time crop (80–100%) and small noise and scaling.

**Evaluation (people never seen in training):**

| | Exercise | Form | Always guess |
|---|---|---|---|
| 5-fold by person, 3 seeds | 98.3% | 62.4% (folds 56–71%) | 47.9% |
| Held-out split (5 people, 79 videos) | 100% | 58.6% | 48.1% |
| Form by angle (5-fold) | | side 62.4%, front 58.3%, diagonal 66.3% | |

The shipped model was retrained on all 382 videos after evaluation. Full numbers: `model/pose_metrics.json`.

**Limits:**
- Only 25 people, all from one dataset and one set of recording conditions. Expect worse results on other gyms, cameras, clothing and body types.
- Form labels are a single good or bad per clip, with no reason given. The model can't tell you what is wrong.
- The model knows only these three exercises. Other movements will still be forced into one of them. The site warns when it's less than 60% sure of the exercise.
- Form accuracy is about 6 in 10. Use it as a second opinion.

**Not for:** medical, injury-risk or rehab decisions.
