import os, json, csv, hashlib
import numpy as np, torch, torch.nn as nn, torchvision, cv2
T, S = 16, 224
MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]
EXS = ["squat", "push_up", "bicep_curl"]; FORMS = ["bad", "good"]

def find_data(root):
    for r, _, fs in os.walk(root):
        if "labels.csv" in fs:
            return r
    raise SystemExit("labels.csv not found under " + root)

def load_rows(base, exclude=()):
    rows = [r for r in csv.DictReader(open(os.path.join(base, "labels.csv")))]
    return [r for r in rows if r["file"] not in set(exclude) and os.path.exists(os.path.join(base, r["file"]))]

def read_frames(path):
    cap = cv2.VideoCapture(path); fr = []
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

def to_tensor(frames):  # (T,S,S,3) uint8 -> (T,3,S,S) normalized float
    x = torch.from_numpy(frames).float().div(255).permute(0, 3, 1, 2)
    m = torch.tensor(MEAN).view(1, 3, 1, 1); s = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - m) / s

class Backbone(nn.Module):
    def __init__(self, pretrained):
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
        self.register_buffer("mu", torch.zeros(d)); self.register_buffer("sd", torch.ones(d))
        if kind == "pool":
            self.body = nn.Sequential(nn.Linear(3 * d, h), nn.ReLU(), nn.Dropout(p))
        else:
            self.tc = nn.Sequential(nn.Conv1d(d, h, 3, padding=1), nn.ReLU(), nn.Dropout(p), nn.Conv1d(h, h, 3, padding=1), nn.ReLU())
            self.body = nn.Sequential(nn.Linear(2 * h, h), nn.ReLU(), nn.Dropout(p))
        self.ex = nn.Linear(h, len(EXS)); self.fm = nn.Linear(h, len(FORMS))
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

class Full(nn.Module):
    def __init__(self, backbone, head):
        super().__init__(); self.backbone, self.head = backbone, head
    def forward(self, x):  # x: (B,T,3,S,S) normalized
        B = x.shape[0]
        f = self.backbone(x.reshape(B * T, 3, S, S)).reshape(B, T, -1)
        return self.head(f)

def fingerprint(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
