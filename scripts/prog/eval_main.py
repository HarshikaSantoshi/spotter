import argparse, time, yaml
ap = argparse.ArgumentParser()
for k in ("--config", "--data", "--output", "--checkpoint", "--protocol"): ap.add_argument(k)
a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); proto = json.load(open(a.protocol))
base = find_data(a.data); rows = [r for r in load_rows(base, cfg.get("exclude", [])) if r["split"] == "val"]
ck = torch.load(a.checkpoint, map_location="cpu")
m = Full(Backbone(False), Head(ck["head"], h=ck["hidden"])); m.load_state_dict(ck["state"]); m.eval()
pe, pf = [], []
with torch.no_grad():
    for r in rows:
        fr = read_frames(os.path.join(base, r["file"]))
        oe, of = m(to_tensor(fr[pick(len(fr))]).unsqueeze(0))
        pe.append(int(oe.argmax(1))); pf.append(int(of.argmax(1)))
te = [EXS.index(r["exercise"]) for r in rows]; tf = [FORMS.index(r["quality"]) for r in rows]
acc = lambda p, t: float(np.mean([x == y for x, y in zip(p, t)])) if t else None
cm = lambda p, t, n: [[sum(1 for x, y in zip(p, t) if y == i and x == j) for j in range(n)] for i in range(n)]
per = {}
for i, e in enumerate(EXS):
    ix = [k for k, r in enumerate(rows) if r["exercise"] == e]
    per[e] = {"n": len(ix), "exercise_acc": acc([pe[k] for k in ix], [te[k] for k in ix]), "form_acc": acc([pf[k] for k in ix], [tf[k] for k in ix])}
maj = lambda t: max(t.count(c) for c in set(t)) / len(t)
res = {"val_score": (acc(pe, te) + acc(pf, tf)) / 2, "exercise_acc": acc(pe, te), "form_acc": acc(pf, tf), "n_val": len(rows), "per_exercise": per,
       "confusion_exercise": {"labels": EXS, "rows_true_cols_pred": cm(pe, te, 3)}, "confusion_form": {"labels": FORMS, "rows_true_cols_pred": cm(pf, tf, 2)},
       "majority_baseline": {"exercise_acc": maj(te), "form_acc": maj(tf)},
       "form_acc_by_true_exercise_majority": float(np.mean([max(sum(1 for r in rows if r["exercise"] == e and r["quality"] == q) for q in FORMS) for e in EXS]) / (len(rows) / 3)),
       "model_size_mb_pt": os.path.getsize(a.checkpoint) / 1e6, "val_ids": [r["file"] for r in rows]}
json.dump(res, open(os.path.join(a.output, "evaluation.json"), "w"), indent=1)
json.dump({"split": {"role": proto.get("evaluation_role", "validation"), "group_by": "subject", "membership_fingerprint": {"validation": fingerprint([r["file"] for r in rows])}}}, open(os.path.join(a.output, "data-report.json"), "w"))
print(res["val_score"], flush=True)
