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
import argparse, time, yaml, random
ap = argparse.ArgumentParser(); ap.add_argument("--config"); ap.add_argument("--data"); ap.add_argument("--output")
a = ap.parse_args(); cfg = yaml.safe_load(open(a.config))
t0 = time.time(); dev = "cuda" if torch.cuda.is_available() else "cpu"
seed = cfg.get("seed", 0); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
base = find_data(a.data); rows = load_rows(base, cfg.get("exclude", []))
tr = [r for r in rows if r["split"] == "train"]; va = [r for r in rows if r["split"] == "val"]
print("train", len(tr), "val", len(va), flush=True)
bb = Backbone(cfg.get("pretrained", True)).to(dev).eval()
for p in bb.parameters(): p.requires_grad = False

@torch.no_grad()
def feats(frames):
    x = to_tensor(frames).to(dev)
    return bb(x).float().cpu()
K = cfg.get("jitter_sets", 6); rng = np.random.default_rng(seed)
def build(rs, train):
    F = []; 
    for r in rs:
        fr = read_frames(os.path.join(base, r["file"])); n = len(fr)
        sets = [pick(n)] + ([pick(n, rng) for _ in range(K - 1)] if train else [])
        F.append(torch.stack([feats(fr[ix]) for ix in sets]))  # (sets,T,d)
    return torch.stack(F)  # (N,sets,T,d)
Ftr, Fva = build(tr, True), build(va, False)
print("features", tuple(Ftr.shape), tuple(Fva.shape), "t=%.0fs" % (time.time() - t0), flush=True)
lab = lambda rs: (torch.tensor([EXS.index(r["exercise"]) for r in rs]), torch.tensor([FORMS.index(r["quality"]) for r in rs]))
ytr_e, ytr_f = lab(tr); yva_e, yva_f = lab(va)
head = Head(cfg.get("head", "pool"), h=cfg.get("hidden", 128), p=cfg.get("dropout", 0.3)).to(dev)
flat = Ftr.reshape(-1, Ftr.shape[-1]); head.mu.copy_(flat.mean(0)); head.sd.copy_(flat.std(0) + 1e-3)
opt = torch.optim.AdamW(head.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 1e-2))
E_ = cfg.get("epochs", 150); ce = nn.CrossEntropyLoss(label_smoothing=0.1); hist = []
for ep in range(E_):
    head.train(); perm = torch.randperm(len(tr)); tot = 0
    for i in range(0, len(tr), 16):
        ix = perm[i:i + 16]; s = torch.randint(0, K, (len(ix),))
        f = Ftr[ix, s].to(dev)
        oe, of = head(f)
        loss = ce(oe, ytr_e[ix].to(dev)) + ce(of, ytr_f[ix].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(ix)
    if ep % 10 == 9 or ep == E_ - 1:
        head.eval()
        with torch.no_grad(): oe, of = head(Fva[:, 0].to(dev))
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(tr), val_ex_acc=(oe.argmax(1).cpu() == yva_e).float().mean().item(), val_form_acc=(of.argmax(1).cpu() == yva_f).float().mean().item()))
        print(hist[-1], flush=True)
full = Full(bb, head).to(dev).eval()
os.makedirs(os.path.join(a.output, "model"), exist_ok=True)
torch.save({"state": full.state_dict(), "head": cfg.get("head", "pool"), "hidden": cfg.get("hidden", 128)}, os.path.join(a.output, "model/best.pt"))
json.dump(hist, open(os.path.join(a.output, "history.json"), "w"))
# ONNX export + parity check
x = to_tensor(read_frames(os.path.join(base, va[0]["file"]))[pick(len(read_frames(os.path.join(base, va[0]["file"]))))]).unsqueeze(0)
cpu = Full(Backbone(False), Head(cfg.get("head", "pool"), h=cfg.get("hidden", 128))); cpu.load_state_dict(full.state_dict()); cpu.eval()
op = os.path.join(a.output, "model/model.onnx"); info = {}
try:
    torch.onnx.export(cpu, x, op, opset_version=17, input_names=["frames"], output_names=["exercise_logits", "form_logits"],
                      dynamic_axes={"frames": {0: "batch"}, "exercise_logits": {0: "batch"}, "form_logits": {0: "batch"}}, **({"dynamo": False} if "dynamo" in __import__("inspect").signature(torch.onnx.export).parameters else {}))
    import onnxruntime as ort
    sess = ort.InferenceSession(op, providers=["CPUExecutionProvider"])
    oo = sess.run(None, {"frames": x.numpy()})
    with torch.no_grad(): ref = cpu(x)
    info = {"ok": True, "size_mb": os.path.getsize(op) / 1e6, "max_abs_diff": float(max(np.abs(oo[0] - ref[0].numpy()).max(), np.abs(oo[1] - ref[1].numpy()).max()))}
except Exception as e:
    info = {"ok": False, "error": repr(e)}
print("onnx", info, flush=True)
json.dump(info, open(os.path.join(a.output, "onnx_check.json"), "w"))
json.dump({"labels": {"exercise": EXS, "form": FORMS}, "frames": T, "frame_size": S, "sampling": "16 equal segments over the clip, middle frame of each; frames squashed to 224x224 (no crop)", "normalization": {"scale": 1 / 255, "mean": MEAN, "std": STD, "layout": "float32 [batch,16,3,224,224], RGB"}, "source_fps": 15, "clip_seconds_typical": 30, "input": "frames", "outputs": ["exercise_logits", "form_logits"]}, open(os.path.join(a.output, "model/config.json"), "w"), indent=1)
json.dump({"train_seconds": time.time() - t0}, open(os.path.join(a.output, "train_time.json"), "w"))
