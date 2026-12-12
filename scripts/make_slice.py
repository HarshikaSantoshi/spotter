import subprocess, json, csv, random, re, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root = Path(r"D:/Dec_projects/form_check")
src = root/"data"/"Dataset Exercise-wise"
dst = root/"slice"
EX = ["squat", "push_up", "bicep_curl"]
files = sorted(p for e in EX for q in ("good","bad") for p in (src/e/q/"side").glob("*.mp4"))
def dur(p):
    o = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","json",str(p)],capture_output=True,text=True).stdout
    return float(json.loads(o)["format"]["duration"])
with ThreadPoolExecutor(8) as ex: durs = list(ex.map(dur, files))
skipped = [(p, d) for p, d in zip(files, durs) if d < 5]
print("skipped:", [(str(p.relative_to(src)), d) for p, d in skipped])
keep = [p for p, d in zip(files, durs) if d >= 5]
def conv(p):
    out = dst/p.relative_to(src).parent.parent/p.name   # <exercise>/<quality>/<file>
    out.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["ffmpeg","-y","-v","error","-i",str(p),"-an",
        "-vf","scale='if(gt(iw,ih),480,-2)':'if(gt(iw,ih),-2,480)'","-r","15",
        "-c:v","libx264","-crf","28","-pix_fmt","yuv420p",str(out)],capture_output=True,text=True)
    return p.name, r.returncode, r.stderr[-300:]
with ThreadPoolExecutor(4) as ex: res = list(ex.map(conv, keep))
bad = [r for r in res if r[1]]
print("converted", len(res)-len(bad), "failed", bad)
rows = []
for p in keep:
    m = re.match(r"subject_(\d+)_(.+)_(good|bad)_side\.mp4", p.name)
    rows.append((f"{p.parent.parent.name}/{p.parent.name}/{p.name}", m.group(2), m.group(3), m.group(1)))
subs = sorted({r[3] for r in rows})
random.Random(42).shuffle(subs)
val = set(subs[:round(len(subs)*0.2)])
with open(dst/"labels.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["file","exercise","quality","subject","split"])
    for r in sorted(rows): w.writerow([*r, "val" if r[3] in val else "train"])
print("subjects", len(subs), "val", sorted(val))
