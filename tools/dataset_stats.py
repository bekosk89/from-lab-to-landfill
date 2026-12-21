"""Measurable differences between the datasets (to explain why results differ).

    python tools/dataset_stats.py  -> results/dataset_stats.csv

Per image:
  resolution       original width x height (megapixels)
  border texture   mean |Laplacian| in the outer 10% frame: low = plain background, high = busy floor/scene
  brightness       mean grey value (0-255)
  colourfulness    Hasler & Suesstrunk (2003) metric: higher = more saturated, varied colours
  sharpness        variance of the Laplacian on a 256-px resize: higher = more fine detail / texture
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def stats(path):
    p = Path(path)
    im = cv2.imread(str(p if p.is_absolute() else C.ROOT / p))
    h, w = im.shape[:2]
    small = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = 26
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F))
    border = np.concatenate([lap[:b].ravel(), lap[-b:].ravel(), lap[b:-b, :b].ravel(), lap[b:-b, -b:].ravel()])
    B, G, R = [small[..., i].astype(np.float32) for i in range(3)]
    rg, yb = R - G, 0.5 * (R + G) - B
    colourful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return dict(megapixels=h * w / 1e6, border_texture=border.mean(), brightness=g.mean(),
                colourfulness=colourful, sharpness=cv2.Laplacian(g, cv2.CV_32F).var())


def main():
    df = pd.read_csv(C.RESULTS / "manifest.csv")
    rows = [dict(dataset=d, **stats(p)) for d, p in zip(df.dataset, df.path)]
    st = pd.DataFrame(rows).groupby("dataset").median().round(2)
    n = df.groupby("dataset").size()
    imb = df.groupby("dataset").label.value_counts().groupby(level=0).agg(lambda s: s.max() / s.min())
    st["images"] = n
    st["classes"] = df.groupby("dataset").label.nunique()
    st["imbalance_max_min"] = imb.round(1)
    st.to_csv(C.RESULTS / "dataset_stats.csv")
    print(st.to_string())


if __name__ == "__main__":
    main()
