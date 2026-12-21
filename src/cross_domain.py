"""Unique experiment 1 - "Lab to landfill" domain shift.

(a) Cross-dataset matrix: train on dataset A, test on dataset B using the 4
    classes both share (plastic, glass, paper, metal). Diagonal = 5-fold CV.
(b) Domain fingerprint: can a classifier tell WHICH dataset an image came
    from? Near-100% means the datasets look very different (background,
    lighting, camera) - a warning that a model can learn the setting
    instead of the material.
(c) Adaptation curve: train on all TrashNet + k RealWaste images per class,
    test on held-out RealWaste. Answers "how many local photos do we need?"
    - the same question as the brief's 150-200 own photos per class.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import features as F  # noqa: E402
from models import METHODS, feature_matrix, no_proba  # noqa: E402

SHARED = ["plastic", "glass", "paper", "metal"]
CROSS_METHODS = ["HC + SVM (RBF)", "MobileNetV2 + LogReg", "Fusion (3 CNNs) + SVM"]


def main():
    df = pd.read_csv(C.RESULTS / "manifest.csv")
    domains = [d for d in ["trashnet", "realwaste", "garbage12", "trashbox", "own"]
               if (df["dataset"] == d).sum() > 0]
    rows = []
    # ---------------- (a) cross-dataset matrix
    for mname in CROSS_METHODS:
        feats, _, factory = METHODS[mname]
        factory = no_proba(factory)
        X_all = feature_matrix(feats, F.load)
        for a in domains:
            ma = ((df["dataset"] == a) & df["label"].isin(SHARED)).values
            for b in domains:
                mb = ((df["dataset"] == b) & df["label"].isin(SHARED)).values
                if a == b:
                    skf = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
                    pred = cross_val_predict(factory(), X_all[ma], df["label"].values[ma], cv=skf)
                    yt = df["label"].values[ma]
                else:
                    clf = factory().fit(X_all[ma], df["label"].values[ma])
                    pred = clf.predict(X_all[mb])
                    yt = df["label"].values[mb]
                rows.append(dict(method=mname, train=a, test=b,
                                 acc=accuracy_score(yt, pred),
                                 f1=f1_score(yt, pred, average="macro")))
                print(f"{mname:26s} {a:>10s} -> {b:<10s} acc={rows[-1]['acc']:.3f}", flush=True)
        # train on all OTHER datasets + test on each (leave-one-domain-out)
        if len(domains) > 2:
            for b in domains:
                ma = (df["dataset"].isin([d for d in domains if d != b]) & df["label"].isin(SHARED)).values
                mb = ((df["dataset"] == b) & df["label"].isin(SHARED)).values
                clf = factory().fit(X_all[ma], df["label"].values[ma])
                pred = clf.predict(X_all[mb])
                rows.append(dict(method=mname, train="all others", test=b,
                                 acc=accuracy_score(df["label"].values[mb], pred),
                                 f1=f1_score(df["label"].values[mb], pred, average="macro")))
    pd.DataFrame(rows).to_csv(C.RESULTS / "cross_domain.csv", index=False)

    # ---------------- (b) domain fingerprint
    fp = []
    for mname in ["HC + SVM (RBF)", "MobileNetV2 + LogReg"]:
        feats, _, factory = METHODS[mname]
        factory = no_proba(factory)
        X = feature_matrix(feats, F.load)
        m = df["dataset"].isin(domains).values
        d = df["dataset"].values[m]
        skf = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
        pred = cross_val_predict(factory(), X[m], d, cv=skf)
        fp.append(dict(method=mname, task="which dataset?", acc=accuracy_score(d, pred),
                       chance=pd.Series(d).value_counts(normalize=True).max()))
        print("fingerprint", fp[-1])
    pd.DataFrame(fp).to_csv(C.RESULTS / "domain_fingerprint.csv", index=False)

    # ---------------- (c) adaptation curve TrashNet -> RealWaste
    if {"trashnet", "realwaste"} <= set(domains):
        rng = np.random.default_rng(C.SEED)
        curve = []
        for mname in ["HC + SVM (RBF)", "MobileNetV2 + LogReg", "Fusion (3 CNNs) + LogReg"]:
            feats, _, factory = METHODS[mname]
            factory = no_proba(factory)
            X = feature_matrix(feats, F.load)
            src = ((df["dataset"] == "trashnet") & df["label"].isin(SHARED)).values
            tgt_idx = np.where(((df["dataset"] == "realwaste") & df["label"].isin(SHARED)).values)[0]
            for k in [0, 5, 10, 25, 50, 100, 150, 200]:
                for rep in range(3):
                    picked = []
                    for c in SHARED:
                        ci = tgt_idx[df["label"].values[tgt_idx] == c]
                        picked += list(rng.choice(ci, size=min(k, len(ci) - 50), replace=False)) if k else []
                    picked = np.array(picked, int)
                    test = np.setdiff1d(tgt_idx, picked)
                    tr = np.concatenate([np.where(src)[0], picked])
                    clf = factory().fit(X[tr], df["label"].values[tr])
                    pred = clf.predict(X[test])
                    # same k local photos alone, no TrashNet
                    if k >= 10:
                        clf2 = factory().fit(X[picked], df["label"].values[picked])
                        pred2 = clf2.predict(X[test])
                        acc_local = accuracy_score(df["label"].values[test], pred2)
                    else:
                        acc_local = np.nan
                    curve.append(dict(method=mname, k=k, rep=rep,
                                      acc=accuracy_score(df["label"].values[test], pred),
                                      acc_local_only=acc_local))
                print(mname, k, np.mean([c["acc"] for c in curve if c["k"] == k and c["method"] == mname]), flush=True)
        pd.DataFrame(curve).to_csv(C.RESULTS / "adaptation_curve.csv", index=False)


if __name__ == "__main__":
    main()
