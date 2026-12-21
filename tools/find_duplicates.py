"""Find near-duplicate images within and across datasets with a perceptual
difference hash (dHash, 16x16 = 256 bits). Robust to resizing/re-encoding.

    python tools/find_duplicates.py            -> results/duplicates.csv
Used to remove Garbage-12 images that are copies of TrashNet photos (the
Kaggle set re-uses part of TrashNet) and exact repeats inside a dataset.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

THRESH = 20       # pairs up to this distance are logged for inspection
COPY_THRESH = 4   # pairs up to this distance are treated as the same photo and de-duplicated


def dhash(path, n=16):
    p = Path(path)
    if not p.is_absolute():
        p = C.ROOT / p
    im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return None
    small = cv2.resize(im, (n + 1, n), interpolation=cv2.INTER_AREA).astype(np.int16)
    return (small[:, 1:] > small[:, :-1]).ravel()


def main(manifest=C.RESULTS / "manifest_all.csv"):
    df = pd.read_csv(manifest)
    H = np.zeros((len(df), 256), bool)
    ok = np.ones(len(df), bool)
    for i, p in enumerate(df.path):
        h = dhash(p)
        if h is None:
            ok[i] = False
        else:
            H[i] = h
    Hp = np.packbits(H, axis=1)
    # popcount table for fast Hamming distance
    pc = np.array([bin(i).count("1") for i in range(256)], np.uint8)
    rows = []
    for i in range(len(df)):
        if not ok[i]:
            continue
        d = pc[np.bitwise_xor(Hp[i + 1:], Hp[i])].sum(1)
        for j in np.where(d <= THRESH)[0] + i + 1:
            rows.append(dict(i=i, j=int(j), dist=int(d[j - i - 1]),
                             ds_i=df.dataset[i], ds_j=df.dataset[j],
                             label_i=df.label[i], label_j=df.label[j],
                             path_i=df.path[i], path_j=df.path[j]))
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "duplicates.csv", index=False)
    # keep the first occurrence (earlier dataset / earlier file), drop the later copy
    same = out[out.dist <= COPY_THRESH] if len(out) else out
    drop = sorted(set(same.j)) if len(same) else []
    ex = df.loc[drop, ["path", "dataset", "label"]].copy()
    first = same.groupby("j").first() if len(same) else None
    ex["copy_of_dataset"] = [first.loc[j, "ds_i"] for j in drop] if drop else []
    ex["copy_of"] = [first.loc[j, "path_i"] for j in drop] if drop else []
    ex.to_csv(C.RESULTS / "excluded.csv", index=False)
    print(f"\nnear-identical pairs (<= {COPY_THRESH} of 256 bits):")
    print(same.groupby(["ds_i", "ds_j"]).size().to_string() if len(same) else "none")
    print(f"excluded {len(ex)} images ->", ex.groupby(["dataset", "copy_of_dataset"]).size().to_dict())
    return out


if __name__ == "__main__":
    main()
