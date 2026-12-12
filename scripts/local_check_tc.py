import os, time, csv, random
import numpy as np
import torch
import torch.nn as nn
import torchvision
import cv2

T, S = 16, 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
EXS = ["squat", "push_up", "bicep_curl"]
FORMS = ["bad", "good"]

exclude = set([
    "bicep_curl/bad/subject_021_bicep_curl_bad_side.mp4",
    "bicep_curl/bad/subject_023_bicep_curl_bad_side.mp4",
    "bicep_curl/bad/subject_024_bicep_curl_bad_side.mp4",
    "bicep_curl/bad/subject_026_bicep_curl_bad_side.mp4",
    "bicep_curl/good/subject_021_bicep_curl_good_side.mp4",
    "bicep_curl/good/subject_023_bicep_curl_good_side.mp4",
    "bicep_curl/good/subject_024_bicep_curl_good_side.mp4",
    "bicep_curl/good/subject_026_bicep_curl_good_side.mp4",
    "push_up/bad/subject_014_push_up_bad_side.mp4",
    "push_up/bad/subject_019_push_up_bad_side.mp4",
    "push_up/good/subject_013_push_up_good_side.mp4",
    "push_up/good/subject_019_push_up_good_side.mp4",
    "squat/bad/subject_006_squat_bad_side.mp4",
    "squat/bad/subject_023_squat_bad_side.mp4",
    "squat/bad/subject_026_squat_bad_side.mp4",
    "squat/good/subject_006_squat_good_side.mp4",
    "squat/good/subject_015_squat_good_side.mp4",
    "squat/good/subject_023_squat_good_side.mp4"
])

def read_frames(path):
    cap = cv2.VideoCapture(path)
    fr = []
    while True:
        ok, im = cap.read()
        if not ok: break
        fr.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (S, S), interpolation=cv2.INTER_AREA))
    cap.release()
    return np.stack(fr)

def pick(n, rng=None):
    e = np.linspace(0, n, T + 1)
    if rng is None:
        return np.clip(((e[:-1] + e[1:]) / 2).astype(int), 0, n - 1)
    return np.array([min(n - 1, int(rng.integers(int(e[i]), max(int(e[i]) + 1, int(e[i + 1]))))) for i in range(T)])

def to_tensor(frames):
    x = torch.from_numpy(frames).float().div(255).permute(0, 3, 1, 2)
    m = torch.tensor(MEAN).view(1, 3, 1, 1)
    s = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - m) / s

class Backbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        w = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = torchvision.models.mobilenet_v3_small(weights=w)
        self.features, self.pool = m.features, nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)

class Head(nn.Module):
    def __init__(self, kind="pool", d=576, h=128, p=0.3):
        super().__init__()
        self.kind = kind
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        if kind == "pool":
            self.body = nn.Sequential(nn.Linear(3 * d, h), nn.ReLU(), nn.Dropout(p))
        else:
            self.tc = nn.Sequential(
                nn.Conv1d(d, h, 3, padding=1), nn.ReLU(), nn.Dropout(p),
                nn.Conv1d(h, h, 3, padding=1), nn.ReLU()
            )
            self.body = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(p))
        self.ex = nn.Linear(h, len(EXS))
        self.fm = nn.Linear(h, len(FORMS))

    def forward(self, f):
        f = (f - self.mu) / self.sd
        if self.kind == "pool":
            m = f.mean(1)
            z = torch.cat([m, f.max(1)[0], ((f - m.unsqueeze(1)) ** 2).mean(1).add(1e-6).sqrt()], -1)
        else:
            y = self.tc(f.transpose(1, 2))
            z = torch.cat([y.mean(2), y.max(2)[0]], -1)
        z = self.body(z)
        return self.ex(z), self.fm(z)

def train_and_eval(Ftr, ytr_e, ytr_f, Fva, yva_e, yva_f, head_kind="tc", seed=0):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    head = Head(head_kind, h=128, p=0.3)
    flat = Ftr.reshape(-1, Ftr.shape[-1])
    head.mu.copy_(flat.mean(0))
    head.sd.copy_(flat.std(0) + 1e-3)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    K = Ftr.shape[1]
    n_tr = len(Ftr)
    
    best_res = None
    for ep in range(150):
        head.train()
        perm = torch.randperm(n_tr)
        tot = 0
        for i in range(0, n_tr, 16):
            ix = perm[i:i + 16]
            s = torch.randint(0, K, (len(ix),))
            f = Ftr[ix, s]
            oe, of = head(f)
            loss = ce(oe, ytr_e[ix]) + ce(of, ytr_f[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(ix)
        
        if ep % 10 == 9 or ep == 149:
            head.eval()
            with torch.no_grad():
                oe, of = head(Fva[:, 0])
                ex_acc = (oe.argmax(1) == yva_e).float().mean().item()
                fm_acc = (of.argmax(1) == yva_f).float().mean().item()
            best_res = {
                "epoch": ep + 1,
                "train_loss": tot / n_tr,
                "val_ex_acc": ex_acc,
                "val_form_acc": fm_acc,
                "val_score": (ex_acc + fm_acc) / 2
            }
    return best_res, head

def main():
    base = "slice"
    cache_path = os.path.join(base, "features_cache.pt")
    
    rows = [r for r in csv.DictReader(open(os.path.join(base, "labels.csv")))]
    rows = [r for r in rows if r["file"] not in exclude and os.path.exists(os.path.join(base, r["file"]))]
    tr = [r for r in rows if r["split"] == "train"]
    va = [r for r in rows if r["split"] == "val"]
    print(f"train {len(tr)} val {len(va)}")

    lab = lambda rs: (torch.tensor([EXS.index(r["exercise"]) for r in rs]), torch.tensor([FORMS.index(r["quality"]) for r in rs]))
    ytr_e, ytr_f = lab(tr)
    yva_e, yva_f = lab(va)

    if os.path.exists(cache_path):
        print(f"Loading cached features from {cache_path}...")
        data = torch.load(cache_path, map_location="cpu")
        Ftr, Fva = data["Ftr"], data["Fva"]
    else:
        print("Extracting features with MobileNetV3-Small on CPU...")
        t0 = time.time()
        bb = Backbone(pretrained=True).eval()
        for p in bb.parameters(): p.requires_grad = False

        @torch.no_grad()
        def feats(frames):
            x = to_tensor(frames)
            return bb(x).float().cpu()

        K = 6
        rng = np.random.default_rng(0)
        def build(rs, train):
            F = []
            for idx, r in enumerate(rs):
                fr = read_frames(os.path.join(base, r["file"]))
                n = len(fr)
                sets = [pick(n)] + ([pick(n, rng) for _ in range(K - 1)] if train else [])
                F.append(torch.stack([feats(fr[ix]) for ix in sets]))
                if (idx + 1) % 20 == 0 or idx == len(rs) - 1:
                    print(f"  Processed {idx + 1}/{len(rs)} ({'train' if train else 'val'}) in {time.time()-t0:.1f}s")
            return torch.stack(F)

        Ftr = build(tr, True)
        Fva = build(va, False)
        print(f"Extracted features in {time.time()-t0:.1f}s: Ftr={Ftr.shape}, Fva={Fva.shape}")
        torch.save({"Ftr": Ftr, "Fva": Fva}, cache_path)
        print(f"Saved feature cache to {cache_path}")

    # 1. First test pool head to check exact parity with Run 1
    print("\n--- Training POOL head (reproducing Run 1) ---")
    res_pool, _ = train_and_eval(Ftr, ytr_e, ytr_f, Fva, yva_e, yva_f, head_kind="pool", seed=0)
    print("Pool result:", res_pool)

    # 2. Test temporal 1D-CNN head
    print("\n--- Training TEMPORAL 1D-CNN head (tc) ---")
    res_tc, _ = train_and_eval(Ftr, ytr_e, ytr_f, Fva, yva_e, yva_f, head_kind="tc", seed=0)
    print("Temporal 1D-CNN result:", res_tc)

    # Try a few seeds for tc to see stability
    print("\n--- Testing TC head across seeds 0..4 ---")
    tc_scores = []
    for s in range(5):
        r, _ = train_and_eval(Ftr, ytr_e, ytr_f, Fva, yva_e, yva_f, head_kind="tc", seed=s)
        tc_scores.append(r)
        print(f"  Seed {s}: ex_acc={r['val_ex_acc']:.4f}, form_acc={r['val_form_acc']:.4f}, score={r['val_score']:.4f}")

    mean_ex = np.mean([r['val_ex_acc'] for r in tc_scores])
    mean_fm = np.mean([r['val_form_acc'] for r in tc_scores])
    print(f"\nTC Mean over 5 seeds: ex_acc={mean_ex:.4f}, form_acc={mean_fm:.4f}")

if __name__ == "__main__":
    main()
