"""
Run 2 data: add the front and diagonal videos for every clip we kept.

  python scripts/make_allviews.py

For each of the 130 cleaned side clips, finds the matching front and diagonal
videos under data/, shrinks them exactly like the side slice (longer side 480px,
15 fps, CRF 28, no audio) into slice/, and writes slice/labels_allviews.csv.
Clips dropped during cleaning stay dropped in every view. Exact duplicate files
are dropped too. Needs ffmpeg (same one you used for the side slice).
"""
import csv
import hashlib
import os
import subprocess
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
from labels import load_labels  # noqa: E402

DATA = "data"
OUT_CSV = "slice/labels_allviews.csv"
VF = "scale='if(gt(iw,ih),480,-2)':'if(gt(iw,ih),-2,480)',fps=15"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    side_rows = [r for r in load_labels(verbose=True, allviews=False)]
    index = {}
    for root, _, names in os.walk(DATA):
        for n in names:
            if n.lower().endswith(".mp4"):
                index[n.lower()] = os.path.join(root, n)
    print(f"Found {len(index)} videos under {DATA}/")

    rows, missing = [], []
    for r in side_rows:
        rows.append({**r, "view": "side"})
        base = os.path.basename(r["file"])
        for view in ("front", "diagonal"):
            name = base.replace("_side.mp4", f"_{view}.mp4")
            src = index.get(name.lower())
            if not src:
                missing.append(name)
                continue
            rows.append({**r, "file": os.path.dirname(r["file"]).replace("\\", "/") + "/" + name,
                         "view": view, "_src": src})

    # Exact duplicate source files in the new views: drop every copy.
    by_hash = defaultdict(list)
    for r in rows:
        if "_src" in r:
            by_hash[md5(r["_src"])].append(r)
    dupes = {id(r) for group in by_hash.values() if len(group) > 1 for r in group}
    if dupes:
        print(f"Dropping {len(dupes)} front/diagonal videos that are exact duplicates of each other:")
        for group in by_hash.values():
            if len(group) > 1:
                print("   " + " = ".join(os.path.basename(r["file"]) for r in group))
    rows = [r for r in rows if id(r) not in dupes]

    new = [r for r in rows if "_src" in r]
    for k, r in enumerate(new, 1):
        out = os.path.join("slice", r["file"])
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", r["_src"], "-vf", VF,
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-an", out], check=True)
        if k % 20 == 0 or k == len(new):
            print(f"  resized {k}/{len(new)}")

    cols = ["file", "exercise", "quality", "subject", "split", "view"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    count = defaultdict(int)
    for r in rows:
        count[r["view"]] += 1
    print(f"\nWrote {OUT_CSV}: {len(rows)} videos ({', '.join(f'{v} {n}' for v, n in count.items())}), "
          f"{len(set(r['subject'] for r in rows))} people")
    if missing:
        print(f"No matching file for {len(missing)} videos (skipped), e.g. {missing[:3]}")


if __name__ == "__main__":
    main()
