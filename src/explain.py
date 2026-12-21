"""Unique experiment 3 - what does the model look at? (occlusion sensitivity)

For each test image we slide a grey square over it and measure how much the
probability of the predicted class drops. Big drop = important region.
Works with any black-box model (no gradients needed), so it also works for
the handcrafted pipelines. Also measures per-backbone latency.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import features as F  # noqa: E402
from predict import WasteSorter  # noqa: E402

PATCH, STRIDE, SIZE = 48, 16, 224


def square(im):
    h, w = im.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return cv2.resize(im[y0:y0 + s, x0:x0 + s], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def occlusion_map(sorter, im):
    im = square(im)
    base = sorter.pipe.predict_proba(sorter.features([im]))[0]
    k = base.argmax()
    fill = im.reshape(-1, 3).mean(0)
    pos = list(range(0, SIZE - PATCH + 1, STRIDE))
    batch, coords = [], []
    for y in pos:
        for x in pos:
            o = im.copy()
            o[y:y + PATCH, x:x + PATCH] = fill
            batch.append(o)
            coords.append((y, x))
    probs = np.concatenate([sorter.pipe.predict_proba(sorter.features(batch[i:i + 64]))
                            for i in range(0, len(batch), 64)])
    heat = np.zeros((SIZE, SIZE))
    cnt = np.zeros((SIZE, SIZE))
    for (y, x), p in zip(coords, probs[:, k]):
        heat[y:y + PATCH, x:x + PATCH] += base[k] - p
        cnt[y:y + PATCH, x:x + PATCH] += 1
    heat = np.clip(heat / np.maximum(cnt, 1), 0, None)
    return im, heat, sorter.classes[k], base[k]


def latency():
    """ms per single image (batch=1), mean of 30 runs after warm-up."""
    im = np.random.randint(0, 255, (384, 512, 3), np.uint8)
    rows = []
    for name, cfg in C.BACKBONES.items():
        bb = F.Backbone(name)
        b = bb.blob([im])
        for _ in range(5):
            bb.run(b)
        t0 = time.time()
        for _ in range(30):
            bb.run(b)
        ort_ms = (time.time() - t0) / 30 * 1000
        net = cv2.dnn.readNetFromONNX(str(C.MODELS / cfg["file"]))
        for _ in range(3):
            net.setInput(b)
            net.forward()
        t0 = time.time()
        for _ in range(15):
            net.setInput(b)
            net.forward()
        cv_ms = (time.time() - t0) / 15 * 1000
        size_mb = (C.MODELS / cfg["file"]).stat().st_size / 1e6
        rows.append(dict(backbone=name, input=cfg["size"], size_mb=size_mb,
                         ms_onnxruntime=ort_ms, ms_opencv_dnn=cv_ms))
    t0 = time.time()
    for _ in range(30):
        F.handcrafted(im)
    rows.append(dict(backbone="handcrafted (HSV+HOG+LBP+GLCM)", input=128, size_mb=0,
                     ms_onnxruntime=(time.time() - t0) / 30 * 1000, ms_opencv_dnn=np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "latency.csv", index=False)
    print(df.round(2).to_string())


def main(skip_latency=False):
    """Occlusion maps on HELD-OUT images (fold 0 of the stratified split), so the
    model has never seen them: 3 correct + 1 wrong prediction per dataset."""
    from sklearn.model_selection import StratifiedKFold
    from models import METHODS, feature_matrix
    if not skip_latency:
        latency()
    df = pd.read_csv(C.RESULTS / "manifest.csv")
    pub = df["dataset"].isin(["trashnet", "realwaste", "garbage12"]).values
    feats, _, factory = METHODS["Fusion (3 CNNs) + SVM"]
    X = feature_matrix(feats, F.load)
    strata = (df.dataset + "|" + df.label).values
    idx = np.where(pub)[0]
    tr, te = next(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(idx, strata[idx]))
    tr, te = idx[tr], idx[te]
    sorter = WasteSorter(C.MODELS / "waste_classifier.joblib", use_gate=False, use_memory=False)
    sorter.pipe = factory().fit(X[tr], df.label.values[tr])
    sorter.classes = sorter.pipe.classes_
    pred = sorter.pipe.predict(X[te])
    rng = np.random.default_rng(7)
    picks = []
    for ds, classes in [("trashnet", ["glass", "metal", "plastic"]), ("realwaste", ["food", "metal", "paper"])]:
        for c in classes:
            cand = te[(df.dataset.values[te] == ds) & (df.label.values[te] == c) & (pred == df.label.values[te])]
            picks.append(int(rng.choice(cand)))
        wrong = te[(df.dataset.values[te] == ds) & (pred != df.label.values[te])]
        picks.append(int(rng.choice(wrong)))
    out = []
    for i in picks:
        im, heat, p_lab, p = occlusion_map(sorter, F.load_bgr(df.path[i]))
        out.append(dict(idx=i, dataset=df.dataset[i], true=df.label[i], pred=p_lab, p=p))
        np.savez_compressed(C.RESULTS / "oof" / f"occlusion_{i}.npz", im=im, heat=heat)
        print(out[-1], flush=True)
    pd.DataFrame(out).to_csv(C.RESULTS / "occlusion_samples.csv", index=False)


if __name__ == "__main__":
    main(skip_latency="--skip-latency" in sys.argv)
