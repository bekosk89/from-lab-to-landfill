"""Build one manifest CSV (path, dataset, source label, unified label, location)
from every available dataset folder.

Own photos: put them in data/own/<class>/ where <class> is one of
plastic, glass, paper, metal, food. Start each file name with the place it
was taken, e.g. data/own/glass/kbtu-canteen_014.jpg, so results can be broken
down by location. Optional data/own/metadata.csv (filename,location) overrides.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def rel(f):
    """Store paths relative to the project root so results/ is portable."""
    try:
        return str(Path(f).relative_to(C.ROOT))
    except ValueError:
        return str(f)


def scan(dataset):
    root = C.DATASET_DIRS[dataset]
    if not root.exists():
        return []
    rows = []
    meta = {}
    if dataset == "own" and (root / "metadata.csv").exists():
        m = pd.read_csv(root / "metadata.csv")
        meta = dict(zip(m["filename"], m["location"]))
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        target = C.LABEL_MAP[dataset].get(sub.name)
        if target is None:
            continue
        for f in sorted(sub.rglob("*")):
            if f.suffix.lower() not in IMG_EXT:
                continue
            loc = ""
            if dataset == "own":
                loc = meta.get(f.name, f.stem.split("_")[0])
            rows.append(dict(path=rel(f), dataset=dataset, source_label=sub.name,
                             label=target, location=loc))
    return rows


def main():
    rows = []
    for ds in C.DATASET_DIRS:
        r = scan(ds)
        print(f"{ds:10s}: {len(r)} images")
        rows += r
    df = pd.DataFrame(rows)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.RESULTS / "manifest_all.csv", index=False)
    # drop near-duplicates found by tools/find_duplicates.py (copies across datasets, repeats inside one)
    excl = C.RESULTS / "excluded.csv"
    if excl.exists():
        bad = set(pd.read_csv(excl).path)
        print(f"excluding {df.path.isin(bad).sum()} duplicate images listed in {excl.name}")
        df = df[~df.path.isin(bad)].reset_index(drop=True)
    df.to_csv(C.RESULTS / "manifest.csv", index=False)
    summary = df.pivot_table(index="label", columns="dataset", values="path",
                             aggfunc="count", fill_value=0).reindex(C.CLASSES).fillna(0).astype(int)
    summary.loc["total"] = summary.sum()
    summary.to_csv(C.RESULTS / "dataset_summary.csv")
    print(summary)


if __name__ == "__main__":
    main()
