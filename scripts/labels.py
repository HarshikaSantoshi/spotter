"""
Loads slice/labels.csv and drops the clips removed during cleaning, so we train
on the same 130 videos as the Ivy runs. Looks for a cleaned labels file first,
then falls back to the filenames listed as removed in model/data_cleaning.md.
"""
import csv
import os
import re

CANDIDATES = ["slice/labels_clean.csv", "slice/labels_cleaned.csv", "model/labels_clean.csv", "slice/labels_dedup.csv"]


def _removed_from_notes(path="model/data_cleaning.md"):
    if not os.path.exists(path):
        return set()
    removed, in_removed = set(), False
    for line in open(path, encoding="utf-8"):
        low = line.lower()
        if line.startswith("#"):
            in_removed = any(w in low for w in ("remov", "drop", "exclud"))
        names = re.findall(r"[\w\-./\\]+\.mp4", line)
        if names and (in_removed or any(w in low for w in ("remov", "drop", "exclud", "deleted"))) and "kept" not in low and "keep" not in low:
            removed.update(os.path.basename(n) for n in names)
    return removed


ALLVIEWS = "slice/labels_allviews.csv"


def load_labels(verbose=True, allviews=True):
    """Uses slice/labels_allviews.csv (run 2, all camera angles) when it exists,
    otherwise the cleaned side-view labels. Every row gets a "view" column."""
    for c in ([ALLVIEWS] if allviews else []) + CANDIDATES:
        if os.path.exists(c):
            rows = list(csv.DictReader(open(c, encoding="utf-8")))
            for r in rows:
                r.setdefault("view", "side")
                if not r["view"]:
                    r["view"] = "side"
            if verbose:
                print(f"Using {c}: {len(rows)} videos")
            return rows
    rows = list(csv.DictReader(open("slice/labels.csv", encoding="utf-8")))
    removed = _removed_from_notes()
    kept = [dict(r, view="side") for r in rows if os.path.basename(r["file"]) not in removed]
    if verbose:
        print(f"Using slice/labels.csv minus {len(rows) - len(kept)} clips listed as removed in model/data_cleaning.md: {len(kept)} videos")
        if len(kept) != 130:
            print("  Heads up: expected 130 videos after cleaning. Tell Harshika's helper the number above.")
    return kept
