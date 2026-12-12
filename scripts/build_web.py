"""
Copies what the website needs into web/:
  web/model/  pose_model.onnx, pose_metrics.json, pose_config.json, pose_landmarker_full.task
  web/samples/  6 side-view clips (good and bad for each exercise) + samples.json

  python scripts/build_web.py

Sample clips come from the fixed val people, so a visitor sees real dataset clips.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(__file__))
from labels import load_labels  # noqa: E402

EXERCISES = ["squat", "push_up", "bicep_curl"]


def main():
    os.makedirs("web/model", exist_ok=True)
    os.makedirs("web/samples", exist_ok=True)
    for name in ["pose_model.onnx", "pose_metrics.json", "pose_config.json", "pose_landmarker_full.task"]:
        src = os.path.join("model", name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join("web/model", name))
            print("copied", src)
        else:
            print("missing", src, "(run pose_extract.py and pose_train.py first)")

    rows = [r for r in load_labels() if r.get("view", "side") == "side"]
    rows.sort(key=lambda r: (r.get("split") != "val", r["subject"]))  # val people first
    samples = []
    for ex in EXERCISES:
        for q in ("good", "bad"):
            for r in rows:
                if r["exercise"] == ex and r["quality"] == q:
                    src = os.path.join("slice", r["file"])
                    if not os.path.exists(src):
                        continue
                    name = f"{ex}_{q}.mp4"
                    shutil.copy2(src, os.path.join("web/samples", name))
                    samples.append({"file": name, "exercise": ex, "quality": q, "source": os.path.basename(r["file"])})
                    print(f"sample {name} <- {r['file']}")
                    break
    json.dump(samples, open("web/samples/samples.json", "w"), indent=2)
    print(f"Wrote web/samples/samples.json ({len(samples)} clips)")


if __name__ == "__main__":
    main()
