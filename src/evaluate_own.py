"""Evaluate on YOUR OWN photos (the brief's 150-200 images per class).

Folder layout (class folder names must be exactly these 5):
    data/own/plastic/kbtu-canteen_001.jpg
    data/own/glass/dostyk-mall_014.jpg
    data/own/paper/home_003.jpg
    data/own/metal/...
    data/own/food/...
The text before the first "_" is treated as the LOCATION (or provide
data/own/metadata.csv with columns filename,location).

Three experiments:
  A. zero-shot   : model trained only on public data -> your photos
                   (true test of generalisation to Almaty bins)
  B. own-only    : 5-fold CV using only your photos
  C. public + own: 5-fold CV on your photos, public data added to every
                   training fold (does public data still help?)
Also: accuracy per location, and the cost-aware MANUAL CHECK rate.

    python src/evaluate_own.py                 # uses data/own
    python src/evaluate_own.py --own-dir path  # any other folder
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import features as F  # noqa: E402
import prepare_data  # noqa: E402
from models import METHODS, feature_matrix, no_proba  # noqa: E402
from reject_option import DEFAULT_R, decide  # noqa: E402

COMPARE = ["HC + SVM (RBF)", "MobileNetV2 + LogReg", "Fusion (3 CNNs) + SVM"]


def own_features(paths, names):
    out = {}
    ims = None
    for n in names:
        if n == "handcrafted":
            out[n] = np.stack([F.handcrafted(F.load_bgr(p)) for p in paths])
        else:
            bb = F.Backbone(n)
            out[n] = np.concatenate([bb.embed([F.load_bgr(p) for p in paths[i:i + 32]])
                                     for i in range(0, len(paths), 32)])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--own-dir", default=str(C.DATA_OWN))
    ap.add_argument("--tag", default="own")
    a = ap.parse_args()
    C.DATASET_DIRS["own"] = Path(a.own_dir)
    own = pd.DataFrame(prepare_data.scan("own"))
    if own.empty:
        print("No photos found in", a.own_dir, "- see the docstring for the folder layout.")
        return
    print(own.groupby(["label"]).size().to_string(), "\nlocations:", own.location.nunique())

    pub = pd.read_csv(C.RESULTS / "manifest.csv")
    pub_mask = pub["dataset"].isin(["trashnet", "realwaste", "garbage12", "trashbox"]).values
    names = sorted({n for m in COMPARE for n in METHODS[m][0]})
    Fown = own_features(own.path.tolist(), names)
    y_own, y_pub = own.label.values, pub.label.values[pub_mask]
    rows, per_loc = [], []
    for m in COMPARE:
        feats, _, factory = METHODS[m]
        Xo = np.hstack([Fown[n] for n in feats])
        Xp = feature_matrix(feats, F.load)[pub_mask]
        # A. zero-shot
        clf = factory().fit(Xp, y_pub)
        proba = clf.predict_proba(Xo)
        pred = clf.classes_[proba.argmax(1)]
        dec = decide(proba, clf.classes_, DEFAULT_R)
        auto = dec >= 0
        rows.append(dict(method=m, setting="A. zero-shot (public -> own)", acc=accuracy_score(y_own, pred),
                         f1=f1_score(y_own, pred, average="macro"), manual_rate=1 - auto.mean(),
                         acc_auto=accuracy_score(y_own[auto], clf.classes_[dec[auto]]) if auto.any() else np.nan))
        for loc, g in own.assign(pred=pred).groupby("location"):
            per_loc.append(dict(method=m, location=loc, n=len(g), acc=(g.pred == g.label).mean()))
        if m == COMPARE[-1]:
            cm = confusion_matrix(y_own, pred, labels=C.CLASSES)
            pd.DataFrame(cm, index=C.CLASSES, columns=C.CLASSES).to_csv(C.RESULTS / f"{a.tag}_zero_shot_confusion.csv")
        # B / C. cross-validation on own photos
        if pd.Series(y_own).value_counts().min() >= 5:
            skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
            pb, pc = np.empty(len(y_own), object), np.empty(len(y_own), object)
            fast = no_proba(factory)
            for tr, te in skf.split(Xo, y_own):
                pb[te] = fast().fit(Xo[tr], y_own[tr]).predict(Xo[te])
                pc[te] = fast().fit(np.vstack([Xp, Xo[tr]]), np.concatenate([y_pub, y_own[tr]])).predict(Xo[te])
            rows.append(dict(method=m, setting="B. own photos only (5-fold CV)", acc=accuracy_score(y_own, pb),
                             f1=f1_score(y_own, pb, average="macro")))
            rows.append(dict(method=m, setting="C. public + own (5-fold CV)", acc=accuracy_score(y_own, pc),
                             f1=f1_score(y_own, pc, average="macro")))
        print(pd.DataFrame(rows).tail(3).round(3).to_string(header=False))
    pd.DataFrame(rows).to_csv(C.RESULTS / f"{a.tag}_results.csv", index=False)
    pd.DataFrame(per_loc).to_csv(C.RESULTS / f"{a.tag}_per_location.csv", index=False)
    print("\nsaved", C.RESULTS / f"{a.tag}_results.csv")


if __name__ == "__main__":
    main()
