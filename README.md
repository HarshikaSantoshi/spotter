# Spotter

**A second pair of eyes on your squat, push-up and curl.** Upload a video and get a form check in your browser. Your video never leaves your device.

[Try it](https://spotter-form.vercel.app) · 

Day 11 of my 31-day build challenge · Built with [Ivy by Interlatent](https://interlatent.com) for the first experiment

![Spotter demo](docs/demo.gif)

## The problem

Most people lifting alone never find out their squat is shallow or their hips sag in a push-up. Form-check apps exist, but they upload your workout video to a server. I wanted to see how far a small, open model could get when it runs fully in the browser, trained only on a public dataset.

## How it works

```mermaid
flowchart LR
  A[Your video] --> B[MediaPipe Pose<br/>33 body points, 5x per second]
  B --> C[7 joint features per moment<br/>knee, hip, elbow, shoulder angles,<br/>torso lean, hip and wrist height]
  C --> D[1D-CNN, 53 KB ONNX<br/>runs in ONNX Runtime Web]
  D --> E[Exercise + chance form needs work]
```

Everything in that diagram runs in the browser. The site is static: `web/index.html`, `web/app.js`, and `web/posefeat.js` (a line-for-line port of `scripts/posefeat.py`, checked to match within 1e-5).

## Results

Every number below is on **people the model never saw in training**. "Always guess" means giving every video the same answer.

| Approach | Exercise | Form (5-fold by person) | Form (held-out split, 5 people) | Always guess |
|---|---|---|---|---|
| Run 1: image features (frozen MobileNetV3, 16 frames), trained with Ivy on a T4 | 92.6% | | 40.7% | 51.9% |
| Same image features, 1D-CNN head (5 seeds) | 83.0% | | 45.9% | 51.9% |
| Pose, side view only, logistic regression on summary stats | 97.5% | 58.5% | 55.6% | 48.1% |
| Pose, side view only, 1D-CNN | 98.2% | 62.4% (44–75%) | 51.9% | 48.1% |
| Pose, all 3 camera angles, logistic regression | 98.6% | 60.0% (48–67%) | 53.2% | 47.9% |
| **Pose, all 3 camera angles, 1D-CNN (on the site)** | **98.3%** | **62.4% (56–71%)** | **58.6%** | **47.9%** |

Form accuracy for the shipped model, by camera angle: side 62.4%, front 58.3%, diagonal 66.3%.

**What I learned**

1. **Image features learned *what* you're doing, not *how well*.** Run 1 named the exercise 92.6% of the time but judged form worse than always guessing. A frozen image model describes the scene and the movement; it doesn't measure a 10-degree difference at the knee.
2. **Pose fixed exercise detection and gave form a real signal.** Switching to joint angles took exercise to about 98% and form to about 14 points above guessing.
3. **Three camera angles made the model steadier, not smarter.** Adding front and diagonal views tripled the videos (130 to 382), narrowed the spread across folds (44–75% to 56–71%) and made the site work from any angle. But average form accuracy stayed at 62.4%. Three views of the same rep are not three new reps. The limit is the number of people (25), not the number of videos.

## Data

[A Multi-View Raw Video Dataset of Seven Fitness Exercises with Good/Bad Form Labels](https://data.mendeley.com/datasets/kgbb3yn47p/3), Mendeley Data, DOI 10.17632/kgbb3yn47p.3, CC BY 4.0. 26 people, 7 exercises, 3 camera angles. I used squat, push-up and bicep curl.

Cleaning (details in `model/data_cleaning.md`):
- Found 18 side-view clips that were exact duplicates, some saved under **both** the good and the bad label. Removed all of them, leaving 130 side videos from 25 people.
- Kept the same 130 clips for the front and diagonal views, then removed 6 more that were identical files labeled both good and bad, and 2 that had no matching file. That left 382 videos.
- Shrank every video to 480 px on the long side at 15 fps.
- In 12 videos the person was visible in under 80% of frames (lowest 50%). For those frames, the features copy the nearest frame where the person was found.

Splits are always **by person**: nobody's videos appear in both training and testing, across all camera angles.

## What I'd change

- **More people, not more angles.** The biggest gain would come from new people doing new reps.
- **Labels that say why.** The dataset only says good or bad. Labels like "knees cave in" or "hips sag" would let the model point at the problem, and probably learn it faster.
- **Count reps.** The model scores a whole clip. Splitting it into reps would let it say which rep went wrong.
- **Calibrate the score.** The "chance it needs work" number is the model's raw output. With more data I'd calibrate it so 70% really means 7 in 10.

## Run it yourself

```bash
pip install --user mediapipe "numpy<2" onnxruntime torch opencv-contrib-python
python scripts/make_allviews.py   # front and diagonal clips (needs ffmpeg and the dataset in data/)
python scripts/pose_extract.py    # MediaPipe landmarks for every clip
python scripts/pose_train.py      # cross-validation, then exports model/pose_model.onnx
python scripts/build_web.py       # copies the model and sample clips into web/
python -m http.server 8000 -d web # open http://localhost:8000
```

The site deploys to Vercel as a static site with `web` as the root directory.

## Credits

Pose: [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker). In-browser inference: [ONNX Runtime Web](https://onnxruntime.ai/). First experiment: [Ivy by Interlatent](https://interlatent.com). Sample clips on the site are shrunk copies of dataset videos (CC BY 4.0).

**Not medical or training advice.** Treat the verdict as a second opinion, not a coach.

Made by [Harshika](https://www.linkedin.com/in/harshika-santoshi).
