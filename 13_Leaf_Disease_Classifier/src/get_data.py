"""Download a balanced sample of PlantVillage tomato leaves and split it.

    python src/get_data.py      (needs git; downloads about 50 MB)

PlantVillage contains several photos of the same leaf. The split is made by
LEAF, not by photo, so no leaf appears in both training and test data.
Source: github.com/spMohanty/PlantVillage-Dataset (CC BY-SA 3.0)
"""
import csv
import json
import random
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = ROOT / "dataset" / "PlantVillage"
URL = "https://github.com/spMohanty/PlantVillage-Dataset"
PER_CLASS = 250


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout


def leaf_id(path, leaf_map):
    """Leaf identity from the dataset's own map; unknown photos get their own id."""
    label = path.split("/")[2]
    key = path.split("___")[-1].rsplit(".", 1)[0].lower().strip()
    for value in leaf_map.get(key, []):
        if value.startswith(label):
            return value
    return None


def choose():
    """Pick PER_CLASS photos of each tomato class, whole leaves at a time."""
    leaf_map = json.loads(git("show", "HEAD:leaf-map.json"))
    by_class = defaultdict(lambda: defaultdict(list))
    for p in git("ls-tree", "-r", "--name-only", "-z", "HEAD", "raw/color").split("\0"):
        if "/Tomato___" in p:
            leaf = leaf_id(p, leaf_map)
            if leaf:                       # skip photos whose leaf is unknown
                by_class[p.split("/")[2]][leaf].append(p)
    rows, rng = [], random.Random(381)
    for label, leaves in sorted(by_class.items()):
        ids = sorted(leaves)
        rng.shuffle(ids)
        picked = []
        for i in ids:
            if len(picked) >= PER_CLASS:
                break
            picked += [(p, i) for p in leaves[i]]
        used = list(dict.fromkeys(i for _, i in picked))
        a, b = int(.70 * len(used)), int(.85 * len(used))
        part = {i: "train" if n < a else "val" if n < b else "test" for n, i in enumerate(used)}
        rows += [(p, label.split("___")[1], i.split(":::")[1], part[i]) for p, i in picked]
    return rows


def main():
    if not (REPO / ".git").exists():
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", URL, str(REPO)], check=True)
    split = ROOT / "dataset" / "splits.csv"
    if not split.exists():
        with open(split, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label", "leaf", "split"])
            w.writerows(choose())
    with open(split, newline="") as f:
        paths = [r["path"] for r in csv.DictReader(f)]
    missing = [p for p in paths if not (REPO / p).exists()]
    if missing:
        # Fetch all photo contents in one request; a plain checkout would ask for them one by one.
        ids = dict((e.split("\t")[1], e.split("\t")[0].split()[2])
                   for e in git("ls-tree", "-r", "-z", "HEAD", "raw/color").split("\0") if e)
        subprocess.run(["git", "-C", str(REPO), "-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin", "--no-tags",
                        "--no-write-fetch-head", "--recurse-submodules=no", "--filter=blob:none", "--stdin"], input="\n".join(ids[p] for p in missing).encode(), check=True)
        subprocess.run(["git", "-C", str(REPO), "checkout", "HEAD", "--pathspec-from-file=-", "--pathspec-file-nul"],
                       input="\0".join(missing).encode(), check=True)
    print(f"{len(paths)} images ready")


if __name__ == "__main__":
    main()
