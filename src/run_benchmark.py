"""Main benchmark: every method on every dataset, stratified 5-fold CV.

Outputs
  results/benchmark.csv        mean/std of accuracy, macro precision/recall/F1
  results/oof/<ds>__<method>.npz  out-of-fold probabilities (for later analysis)
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=FutureWarning)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import features as F  # noqa: E402
from models import METHODS, feature_matrix  # noqa: E402


def dataset_index(df):
    """Return {dataset name: boolean mask} for every evaluable dataset."""
    out = {}
    for ds in ["trashnet", "realwaste", "garbage12", "trashbox", "own"]:
        m = (df["dataset"] == ds).values
        if m.sum() and df.loc[m, "label"].value_counts().min() >= 10:
            out[ds] = m
    if "--combined" in sys.argv:  # optional: all public datasets pooled
        out["combined"] = df["dataset"].isin(["trashnet", "realwaste", "garbage12", "trashbox"]).values
    return out


def cv_eval(X, y, factory, n_folds=C.N_FOLDS, seed=C.SEED, strata=None):
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    classes = np.unique(y)
    proba = np.zeros((len(y), len(classes)), np.float32)
    rows = []
    t_fit = 0.0
    for tr, te in skf.split(X, strata if strata is not None else y):
        clf = factory()
        t0 = time.time()
        clf.fit(X[tr], y[tr])
        t_fit += time.time() - t0
        p = clf.predict_proba(X[te])
        proba[te] = p
        pred = classes[p.argmax(1)]
        pr, rc, f1, _ = precision_recall_fscore_support(y[te], pred, average="macro", zero_division=0)
        rows.append([accuracy_score(y[te], pred), pr, rc, f1])
    r = np.array(rows)
    return r.mean(0), r.std(0), proba, classes, t_fit / n_folds


def main(only=None):
    df = pd.read_csv(C.RESULTS / "manifest.csv")
    y_all = df["label"].values
    oof_dir = C.RESULTS / "oof"
    oof_dir.mkdir(exist_ok=True, parents=True)
    out_csv = C.RESULTS / "benchmark.csv"
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    records = done.to_dict("records")
    have = {(r["dataset"], r["method"]) for r in records}
    for ds, mask in dataset_index(df).items():
        y = y_all[mask]
        # in "combined", stratify on dataset+label so each fold has both domains
        strata = (df.loc[mask, "dataset"] + "|" + df.loc[mask, "label"]).values if ds == "combined" else None
        for name, (feats, family, factory) in METHODS.items():
            if only and name not in only:
                continue
            if (ds, name) in have:
                continue
            X = feature_matrix(feats, F.load)[mask]
            t0 = time.time()
            mean, std, proba, classes, t_fit = cv_eval(X, y, factory, strata=strata)
            np.savez_compressed(oof_dir / f"{ds}__{name.replace(' ', '_').replace('/', '-')}.npz",
                                proba=proba, classes=classes.astype(str), y=y.astype(str), idx=np.where(mask)[0])
            rec = dict(dataset=ds, method=name, family=family, n=len(y), n_classes=len(classes),
                       acc=mean[0], prec=mean[1], rec=mean[2], f1=mean[3],
                       acc_std=std[0], f1_std=std[3], fit_s=t_fit, total_s=time.time() - t0)
            records.append(rec)
            pd.DataFrame(records).to_csv(out_csv, index=False)
            print(f"{ds:10s} {name:28s} acc={mean[0]:.3f}±{std[0]:.3f} F1={mean[3]:.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(only=[a for a in sys.argv[1:] if not a.startswith("--")] or None)
