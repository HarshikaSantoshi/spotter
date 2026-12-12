"""
Step 2: train the form-check model on pose features, evaluate it honestly, and
export it for the browser.

  python scripts/pose_train.py

Compares two models with 5-fold cross-validation by person (nobody is in both
training and testing) plus the fixed val split used by the Ivy runs:
  - "stats": logistic regression on summary statistics of each joint angle
  - "cnn":   a small 1D-CNN over the joint-angle sequence
Then trains the better one on all videos and writes model/pose_model.onnx,
model/pose_config.json and model/pose_metrics.json.
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from labels import load_labels  # noqa: E402
from posefeat import FEATURES, FPS, LEFT, RIGHT, T, clip_features  # noqa: E402

EXERCISES = ["squat", "push_up", "bicep_curl"]
N_FEAT = 14
CACHE = "pose_cache"
Q10, Q90 = round(0.1 * (T - 1)), round(0.9 * (T - 1))


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


# ---------- data ----------

def load():
    X, ex, bad, subj, split, files, views = [], [], [], [], [], [], []
    skipped = []
    for r in load_labels():
        path = os.path.join(CACHE, r["file"].replace("/", "__").replace("\\", "__") + ".npz")
        if not os.path.exists(path):
            skipped.append((r["file"], "no landmarks file; run pose_extract.py"))
            continue
        z = np.load(path)
        feats = clip_features(z["world"], z["found"])
        if feats is None:
            skipped.append((r["file"], "no person found"))
            continue
        X.append(feats)
        ex.append(EXERCISES.index(r["exercise"]))
        bad.append(1 if r["quality"] == "bad" else 0)
        subj.append(str(r["subject"]))
        split.append(r.get("split", "train"))
        files.append(r["file"])
        views.append(r.get("view") or "side")
    if skipped:
        print(f"Skipped {len(skipped)} videos:")
        for f, why in skipped:
            print("  ", f, "-", why)
    return (np.stack(X), np.array(ex, np.int64), np.array(bad, np.float32), np.array(subj), np.array(split), files,
            np.array(views))


def stats(X):
    """Summary of each per-frame feature over the clip (only the 7 base features)."""
    b = X[:, :, :7]
    srt = np.sort(b, axis=1)  # 10th and 90th percentile by position, same as the exported model
    parts = [b.mean(1), b.std(1), b.min(1), b.max(1), srt[:, Q10], srt[:, Q90],
             np.abs(X[:, :, 7:]).mean(1)]
    return np.concatenate(parts, axis=1).astype(np.float32)


# ---------- models ----------

class Norm(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def forward(self, x):
        return (x - self.mean) / self.std


class StatsNet(nn.Module):
    """Logistic regression: exercise (3) + 'bad form' per exercise (3)."""

    def __init__(self, d, mean, std):
        super().__init__()
        self.norm = Norm(mean, std)
        self.ex = nn.Linear(d, 3)
        self.form = nn.Linear(d, 3)

    def forward(self, x):
        x = self.norm(x)
        return self.ex(x), self.form(x)


class CNN(nn.Module):
    def __init__(self, mean, std, width=32, drop=0.3):
        super().__init__()
        self.norm = Norm(mean, std)
        self.c1 = nn.Conv1d(N_FEAT, width, 5, padding=2)
        self.c2 = nn.Conv1d(width, width, 5, padding=4, dilation=2)
        self.c3 = nn.Conv1d(width, width, 5, padding=8, dilation=4)
        self.drop = nn.Dropout(drop)
        self.ex = nn.Linear(2 * width, 3)
        self.form = nn.Linear(2 * width, 3)

    def forward(self, x):  # x: [B, T, 14]
        x = self.norm(x).transpose(1, 2)
        x = F.relu(self.c1(x))
        x = F.relu(self.c2(x)) + x
        x = F.relu(self.c3(x)) + x
        h = torch.cat([x.mean(-1), x.amax(-1)], dim=-1)
        h = self.drop(h)
        return self.ex(h), self.form(h)


class Exported(nn.Module):
    """What the browser runs: probabilities, with the bad-form score picked for the predicted exercise."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        ex_logits, form_logits = self.net(x)
        ex_p = torch.softmax(ex_logits, -1)
        bad_p = torch.sigmoid(form_logits)  # P(bad form) for each exercise
        return ex_p, bad_p


def augment(x):
    """Random time crop + resample, small noise and scale (training only)."""
    B, Tn, Fd = x.shape
    out = torch.empty_like(x)
    for i in range(B):
        L = random.randint(int(0.8 * Tn), Tn)
        s = random.randint(0, Tn - L)
        seg = x[i, s:s + L].T.unsqueeze(0)
        out[i] = F.interpolate(seg, size=Tn, mode="linear", align_corners=True)[0].T
    out = out * (1 + 0.05 * torch.randn(B, 1, Fd)) + 0.01 * torch.randn_like(out)
    return out


def loss_fn(ex_logits, form_logits, ex, bad):
    l_ex = F.cross_entropy(ex_logits, ex)
    picked = form_logits.gather(1, ex[:, None])[:, 0]
    l_form = F.binary_cross_entropy_with_logits(picked, bad)
    return l_ex + l_form


def train(kind, Xtr, extr, badtr, seed, epochs=None):
    set_seed(seed)
    epochs = epochs or int(os.environ.get("FC_EPOCHS", "0")) or None  # quick test runs only
    xt = torch.tensor(Xtr)
    et = torch.tensor(extr, dtype=torch.long)
    bt = torch.tensor(badtr)
    if kind == "stats":
        mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
        net = StatsNet(Xtr.shape[1], mean, std)
        opt = torch.optim.Adam(net.parameters(), lr=0.03, weight_decay=0.01)
        epochs = epochs or 300
    else:
        flat = Xtr.reshape(-1, N_FEAT)
        mean, std = flat.mean(0), flat.std(0) + 1e-6
        net = CNN(mean, std)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        epochs = epochs or 250
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 16):
            b = perm[i:i + 16]
            xb = augment(xt[b]) if kind == "cnn" else xt[b] + 0.02 * torch.randn_like(xt[b])
            opt.zero_grad()
            loss = loss_fn(*net(xb), et[b], bt[b])
            loss.backward()
            opt.step()
    net.eval()
    return net


@torch.no_grad()
def evaluate(net, X, ex, bad):
    el, fl = net(torch.tensor(X))
    pred_ex = el.argmax(-1).numpy()
    # form is judged on the exercise the model predicted, like the website does
    p_bad = torch.sigmoid(fl).numpy()[np.arange(len(X)), pred_ex]
    pred_bad = (p_bad >= 0.5).astype(int)
    ex_acc = float((pred_ex == ex).mean())
    form_acc = float((pred_bad == bad).mean())
    per = {}
    for k, name in enumerate(EXERCISES):
        m = ex == k
        if m.any():
            per[name] = {"n": int(m.sum()), "exercise_acc": float((pred_ex[m] == k).mean()),
                         "form_acc": float((pred_bad[m] == bad[m]).mean())}
    cm = np.zeros((2, 2), int)  # rows: true good/bad, cols: predicted good/bad
    for t, p in zip(bad.astype(int), pred_bad):
        cm[t, p] += 1
    return {"exercise_acc": ex_acc, "form_acc": form_acc, "per_exercise": per, "form_confusion_good_bad": cm.tolist()}


def folds_by_subject(subj, k=5, seed=0):
    people = sorted(set(subj))
    rng = random.Random(seed)
    rng.shuffle(people)
    groups = [people[i::k] for i in range(k)]
    return [np.isin(subj, g) for g in groups]


def majority_form(bad_train, bad_test):
    guess = 1 if bad_train.mean() > 0.5 else 0
    return float((bad_test == guess).mean())


def backup_previous_model():
    """Keep the previous run's model files in model/previous/ before overwriting."""
    import shutil
    names = ["pose_model.onnx", "pose_config.json", "pose_metrics.json"]
    if all(os.path.exists(os.path.join("model", n)) for n in names):
        dst = os.path.join("model", "previous")
        os.makedirs(dst, exist_ok=True)
        for n in names:
            shutil.copy2(os.path.join("model", n), os.path.join(dst, n))
        print("Copied the previous model files to model/previous/")


def main():
    t0 = time.time()
    X, ex, bad, subj, split, files, views = load()
    view_names = [v for v in ("side", "front", "diagonal") if v in set(views)]
    print(f"\n{len(X)} videos, {len(set(subj))} people. Good {int((bad == 0).sum())}, bad {int(bad.sum())}. "
          f"Views: " + ", ".join(f"{v} {int((views == v).sum())}" for v in view_names))
    backup_previous_model()
    S = stats(X)
    data = {"stats": S, "cnn": X}
    results = {}
    seeds = [0, 1, 2]

    for kind in ("stats", "cnn"):
        D = data[kind]
        cv_ex, cv_form, cv_base = [], [], []
        cv_view = {v: [] for v in view_names}
        for test in folds_by_subject(subj):
            tr = ~test
            for s in seeds:
                net = train(kind, D[tr], ex[tr], bad[tr], s)
                r = evaluate(net, D[test], ex[test], bad[test])
                cv_ex.append(r["exercise_acc"])
                cv_form.append(r["form_acc"])
                for v in view_names:
                    m = test & (views == v)
                    if m.any():
                        cv_view[v].append(evaluate(net, D[m], ex[m], bad[m])["form_acc"])
            cv_base.append(majority_form(bad[tr], bad[test]))
        tr, va = split == "train", split == "val"
        val_runs = [evaluate(train(kind, D[tr], ex[tr], bad[tr], s), D[va], ex[va], bad[va]) for s in seeds]
        results[kind] = {
            "cv_5fold_by_person": {
                "exercise_acc_mean": float(np.mean(cv_ex)), "exercise_acc_range": [float(min(cv_ex)), float(max(cv_ex))],
                "form_acc_mean": float(np.mean(cv_form)), "form_acc_range": [float(min(cv_form)), float(max(cv_form))],
                "form_majority_baseline_mean": float(np.mean(cv_base)),
                "form_acc_by_view": {v: float(np.mean(a)) for v, a in cv_view.items() if a},
            },
            "fixed_val_split": {
                "n": int(va.sum()),
                "exercise_acc_mean": float(np.mean([v["exercise_acc"] for v in val_runs])),
                "form_acc_mean": float(np.mean([v["form_acc"] for v in val_runs])),
                "form_majority_baseline": majority_form(bad[tr], bad[va]),
                "seed0_detail": val_runs[0],
            },
        }
        cv = results[kind]["cv_5fold_by_person"]
        fv = results[kind]["fixed_val_split"]
        print(f"\n[{kind}] 5-fold CV by person: exercise {cv['exercise_acc_mean']:.1%}, form {cv['form_acc_mean']:.1%} "
              f"(range {cv['form_acc_range'][0]:.0%}-{cv['form_acc_range'][1]:.0%}; always-guess baseline {cv['form_majority_baseline_mean']:.1%})")
        print(f"[{kind}] fixed val split (n={fv['n']}): exercise {fv['exercise_acc_mean']:.1%}, form {fv['form_acc_mean']:.1%} "
              f"(baseline {fv['form_majority_baseline']:.1%})")
        print(f"[{kind}] per exercise on val (seed 0): " + ", ".join(
            f"{k} form {v['form_acc']:.0%} (n={v['n']})" for k, v in fv["seed0_detail"]["per_exercise"].items()))
        if len(view_names) > 1:
            print(f"[{kind}] 5-fold form by camera angle: " + ", ".join(
                f"{v} {a:.1%}" for v, a in cv["form_acc_by_view"].items()))

    best = max(results, key=lambda k: results[k]["cv_5fold_by_person"]["form_acc_mean"]
               + 0.25 * results[k]["cv_5fold_by_person"]["exercise_acc_mean"])
    print(f"\nBest by cross-validation: {best}. Training it on all {len(X)} videos for the website…")

    # The browser runs the CNN on the [T, 14] sequence. If "stats" won, export it
    # with the summary step built in so the browser input stays the same.
    final = train(best, data[best], ex, bad, 0)
    os.makedirs("model", exist_ok=True)
    if best == "stats":
        class WithStats(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, x):
                b = x[:, :, :7]
                srt = torch.sort(b, dim=1).values
                q10 = srt[:, Q10]
                q90 = srt[:, Q90]
                feats = torch.cat([b.mean(1), b.std(1, unbiased=False), b.amin(1), b.amax(1), q10, q90,
                                   x[:, :, 7:].abs().mean(1)], dim=1)
                return self.net(feats)
        exported = Exported(WithStats(final))
    else:
        exported = Exported(final)
    exported.eval()

    dummy = torch.tensor(X[:1])
    path = os.path.join("model", "pose_model.onnx")
    kwargs = dict(input_names=["features"], output_names=["exercise_probs", "bad_form_probs"],
                  dynamic_axes={"features": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(exported, dummy, path, dynamo=False, **kwargs)
    except TypeError:  # older PyTorch has no dynamo argument
        torch.onnx.export(exported, dummy, path, **kwargs)

    # Check the ONNX file gives the same answers as PyTorch.
    check = "onnxruntime not installed"
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        o = sess.run(None, {"features": X[:8]})
        with torch.no_grad():
            p = exported(torch.tensor(X[:8]))
        diff = max(float(np.abs(o[0] - p[0].numpy()).max()), float(np.abs(o[1] - p[1].numpy()).max()))
        check = f"max difference vs PyTorch {diff:.2e}"
    except ImportError:
        pass

    size_kb = os.path.getsize(path) / 1024
    config = {
        "model": "pose_model.onnx",
        "pose_model": "MediaPipe Pose Landmarker (full), world landmarks",
        "pose_model_url": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
        "sample_fps": FPS, "sequence_length": T, "features": FEATURES + [f"d_{f}" for f in FEATURES],
        "landmarks_left": list(LEFT), "landmarks_right": list(RIGHT),
        "side_rule": "use the side with higher mean visibility over the clip",
        "missing_frames": "copy the nearest frame where a person was found",
        "input": "features: float32 [batch, 96, 14]",
        "outputs": {"exercise_probs": EXERCISES, "bad_form_probs": "P(bad form) for each exercise, same order; read the one for the predicted exercise"},
        "threshold_bad": 0.5,
        "chosen": best,
    }
    json.dump(config, open("model/pose_config.json", "w"), indent=2)
    metrics = {"videos": len(X), "people": len(set(subj)), "views": {v: int((views == v).sum()) for v in view_names}, "results": results, "chosen": best,
               "onnx_size_kb": round(size_kb, 1), "onnx_check": check, "train_time_s": round(time.time() - t0, 1)}
    json.dump(metrics, open("model/pose_metrics.json", "w"), indent=2)
    print(f"\nSaved model/pose_model.onnx ({size_kb:.0f} KB; {check}), model/pose_config.json, model/pose_metrics.json")
    print(f"Total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
