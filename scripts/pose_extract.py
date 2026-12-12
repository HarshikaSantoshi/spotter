"""
Step 1: run MediaPipe Pose on every video in the slice, at 5 fps, and save the
landmarks to pose_cache/<file>.npz. Runs on your laptop's CPU (about 10 minutes).

  python scripts/pose_extract.py
"""
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from posefeat import FPS  # noqa: E402
from labels import load_labels  # noqa: E402

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
MODEL_PATH = os.path.join("model", "pose_landmarker_full.task")
OUT = "pose_cache"


def get_landmarker():
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if not os.path.exists(MODEL_PATH):
        os.makedirs("model", exist_ok=True)
        print("Downloading the MediaPipe pose model…")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp, vision.PoseLandmarker.create_from_options(opts)


def extract(path):
    """Returns (world [N,33,4], image [N,33,4], found [N]) sampled at FPS."""
    mp_, lmk = get_landmarker()  # a fresh landmarker per video: timestamps restart at 0
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    step = max(1, round(src_fps / FPS))
    world, image, found = [], [], []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp_.Image(image_format=mp_.ImageFormat.SRGB, data=rgb)
            res = lmk.detect_for_video(img, int(i * 1000 / src_fps))
            if res.pose_world_landmarks:
                w = res.pose_world_landmarks[0]
                n = res.pose_landmarks[0]
                world.append([[p.x, p.y, p.z, p.visibility] for p in w])
                image.append([[p.x, p.y, p.z, p.visibility] for p in n])
                found.append(True)
            else:
                world.append(np.zeros((33, 4)))
                image.append(np.zeros((33, 4)))
                found.append(False)
        i += 1
    cap.release()
    lmk.close()
    return np.array(world, np.float32), np.array(image, np.float32), np.array(found, bool)


def main():
    rows = load_labels()
    os.makedirs(OUT, exist_ok=True)
    _, first = get_landmarker()  # downloads the model once
    first.close()
    t0 = time.time()
    misses = []
    for k, r in enumerate(rows, 1):
        out = os.path.join(OUT, r["file"].replace("/", "__").replace("\\", "__") + ".npz")
        if os.path.exists(out):
            continue
        world, image, found = extract(os.path.join("slice", r["file"]))
        np.savez_compressed(out, world=world, image=image, found=found)
        rate = found.mean() if len(found) else 0
        if rate < 0.8:
            misses.append((r["file"], round(float(rate), 2)))
        print(f"[{k}/{len(rows)}] {r['file']}: {len(found)} frames, person found in {rate:.0%}  ({time.time() - t0:.0f}s)")
    print(f"\nDone in {time.time() - t0:.0f}s. Landmarks are in {OUT}/")
    if misses:
        print("Videos where the person was found in under 80% of frames:")
        for f, r in misses:
            print("  ", f, r)


if __name__ == "__main__":
    main()
