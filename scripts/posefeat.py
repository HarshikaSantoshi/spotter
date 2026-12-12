"""
Pose features shared by training and (ported 1:1 to JavaScript) the website.

Input per video: MediaPipe Pose Landmarker *world* landmarks, sampled at FPS,
shape [N, 33, 4] = (x, y, z, visibility), metres, origin at the hips, y down.
Output: [T, 14] = 7 per-frame features resampled to T steps, plus their deltas.
Keep this file and web/posefeat.js identical in behaviour.
"""
import numpy as np

FPS = 5          # frames per second we sample from each video
T = 96           # every clip is resampled to this many steps
# MediaPipe landmark indices: (shoulder, elbow, wrist, hip, knee, ankle)
LEFT = (11, 13, 15, 23, 25, 27)
RIGHT = (12, 14, 16, 24, 26, 28)
FEATURES = ["knee_angle", "hip_angle", "elbow_angle", "shoulder_angle",
            "torso_lean", "hip_height", "wrist_height"]


def angle(a, b, c):
    """Angle at b (degrees) between b->a and b->c, per frame. a, b, c: [N, 3]."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-6)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def pick_side(lm):
    """The side facing the camera: higher mean visibility over the clip."""
    vis = lm[:, :, 3]
    left = vis[:, list(LEFT)].mean()
    right = vis[:, list(RIGHT)].mean()
    return LEFT if left >= right else RIGHT


def fill_missing(lm, found):
    """Frames with no person detected copy the nearest detected frame."""
    if not found.any():
        return None
    idx = np.where(found)[0]
    out = lm.copy()
    for i in range(len(lm)):
        if not found[i]:
            j = idx[np.argmin(np.abs(idx - i))]
            out[i] = lm[j]
    return out


def resample(x, n=T):
    """Linear resampling of [N, F] to [n, F] along time."""
    if len(x) == 1:
        return np.repeat(x, n, axis=0)
    src = np.linspace(0, len(x) - 1, n)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, len(x) - 1)
    w = (src - lo)[:, None]
    return x[lo] * (1 - w) + x[hi] * w


def frame_features(lm):
    """[N, 33, 4] world landmarks (missing already filled) -> [N, 7]."""
    s, e, w, h, k, a = (lm[:, i, :3] for i in pick_side(lm))
    torso = np.linalg.norm(s - h, axis=-1).mean() + 1e-6
    up = np.array([0.0, -1.0])  # y points down in MediaPipe coordinates
    th = (s - h)[:, :2]
    lean = np.degrees(np.arccos(np.clip((th @ up) / (np.linalg.norm(th, axis=-1) + 1e-6), -1, 1)))
    f = np.stack([
        angle(h, k, a) / 180.0,        # knee
        angle(s, h, k) / 180.0,        # hip
        angle(s, e, w) / 180.0,        # elbow
        angle(e, s, h) / 180.0,        # shoulder
        lean / 90.0,                   # torso lean from vertical
        (a[:, 1] - h[:, 1]) / torso,   # hip height above ankle, in torso lengths
        (s[:, 1] - w[:, 1]) / torso,   # wrist height above shoulder, in torso lengths
    ], axis=-1)
    return f.astype(np.float32)


def clip_features(lm, found):
    """Whole clip -> [T, 14] (features + deltas), or None if nobody was found."""
    lm = fill_missing(lm, found)
    if lm is None:
        return None
    f = resample(frame_features(lm))
    d = np.diff(f, axis=0, prepend=f[:1])
    return np.concatenate([f, d], axis=-1).astype(np.float32)
