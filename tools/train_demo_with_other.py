"""Demo-only model with a 6th bin, "other" (general waste / not recyclable here).

The 5-bin experiments in the report are unchanged. This adds negative examples so that
objects that are not one of the five materials (electronics, batteries, clothes,
shoes, mixed trash) are no longer forced into plastic/glass/paper/metal/food.

Sources for "other" (all unused by the 5-bin benchmark):
  Garbage-12: battery, clothes, shoes, trash  (up to 600 random images each)
  RealWaste : Miscellaneous Trash, Textile Trash (all)

    python tools/train_demo_with_other.py
-> models/waste_classifier_6bin.npz, models/waste_classifier_6bin_fast.npz
   results/demo_6bin_cv.csv  (5-fold CV accuracy of the 6-bin models)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
import features as F  # noqa: E402

OTHER = [("garbage12", "battery"), ("garbage12", "clothes"), ("garbage12", "shoes"), ("garbage12", "trash"),
         ("realwaste", "Miscellaneous Trash"), ("realwaste", "Textile Trash")]
CAP = 600
# TrashBox (web images, 7 classes): e-waste + medical -> other; recyclables add variety to the 5 bins
TB = C.DATA_RAW / "trashbox_sub"
TB_OTHER = {"e-waste": None, "medical": 600}           # None = all except the held-out test images
TB_BINS = {"plastic": "plastic", "glass": "glass", "metal": "metal", "paper": "paper", "cardboard": "paper"}
TB_CAP = 500                                         # per TrashBox folder for the recyclable bins
N_EWASTE_TEST = 200
FUSION = ("squeezenet", "mobilenet_v1", "mobilenet_v2")


def tb_files(folder):
    return sorted(str(p.relative_to(C.ROOT)) for p in (TB / folder).rglob("*")
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def trashbox_paths():
    """Returns (training rows, held-out e-waste test paths)."""
    rng = np.random.default_rng(C.SEED)
    rows, test = [], []
    if not TB.exists():
        return pd.DataFrame(rows), test
    for folder, cap in TB_OTHER.items():
        files = tb_files(folder)
        if folder == "e-waste":
            idx = rng.permutation(len(files))
            test = [files[i] for i in idx[:N_EWASTE_TEST]]
            files = [files[i] for i in idx[N_EWASTE_TEST:]]
        elif cap and len(files) > cap:
            files = list(rng.choice(files, cap, replace=False))
        rows += [dict(path=f, dataset="trashbox", source_label=folder, label="other") for f in files]
    for folder, label in TB_BINS.items():
        files = tb_files(folder)
        if len(files) > TB_CAP:
            files = list(rng.choice(files, TB_CAP, replace=False))
        rows += [dict(path=f, dataset="trashbox", source_label=folder, label=label) for f in files]
    return pd.DataFrame(rows), test


def other_paths():
    rng = np.random.default_rng(C.SEED)
    rows = []
    for ds, folder in OTHER:
        files = sorted(p for p in (C.DATASET_DIRS[ds] / folder).iterdir()
                       if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(files) > CAP:
            files = list(rng.choice(files, CAP, replace=False))
        rows += [dict(path=str(Path(f).relative_to(C.ROOT)), dataset=ds, source_label=folder, label="other")
                 for f in files]
    return pd.DataFrame(rows)


def embed_other(df, tag="other"):
    cache = C.CACHE / tag
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in FUSION:
        f = cache / f"{name}.npy"
        if f.exists() and np.load(f).shape[0] == len(df):
            out[name] = np.load(f)
            continue
        bb = F.Backbone(name)
        X = np.concatenate([bb.embed([F.load_bgr(p) for p in df.path[i:i + 32]])
                            for i in range(0, len(df), 32)])
        np.save(f, X)
        out[name] = X
        print(name, X.shape)
    return out


def lr():
    return make_pipeline(Normalizer(), StandardScaler(), LogisticRegression(C=0.5, max_iter=4000, class_weight="balanced"))


def export(pipe, feats, path):
    sc, m = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
    np.savez(path, mean=sc.mean_, scale=sc.scale_, coef=m.coef_, intercept=m.intercept_,
             classes=np.array(m.classes_, dtype="U16"), feats=np.array(feats, dtype="U32"),
             method=np.array("6-bin demo model", dtype="U64"))
    print("saved", path)


def main():
    man = pd.read_csv(C.RESULTS / "manifest.csv")
    oth = other_paths()
    tb, ewaste_test = trashbox_paths()
    print("other images:", oth.groupby(["dataset", "source_label"]).size().to_dict())
    print("trashbox images:", tb.groupby(["source_label", "label"]).size().to_dict() if len(tb) else 0)
    Fo = embed_other(oth)
    if len(tb):
        Ft = embed_other(tb, "trashbox_demo")
        Fo = {n: np.vstack([Fo[n], Ft[n]]) for n in Fo}
        oth = pd.concat([oth, tb], ignore_index=True)
    Fe = embed_other(pd.DataFrame({"path": ewaste_test}), "trashbox_ewaste_test") if ewaste_test else None
    y = np.concatenate([man.label.values, oth.label.values])
    rows = []
    for tag, feats in [("6bin", FUSION), ("6bin_fast", ("mobilenet_v2",))]:
        X = np.vstack([np.hstack([F.load(n) for n in feats]), np.hstack([Fo[n] for n in feats])])
        pred = cross_val_predict(lr(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=C.SEED))
        labels = sorted(set(y))
        cm = pd.DataFrame(confusion_matrix(y, pred, labels=labels, normalize="true"), index=labels, columns=labels)
        rows.append(dict(model=tag, acc=accuracy_score(y, pred), f1=f1_score(y, pred, average="macro"),
                         other_recall=cm.loc["other", "other"],
                         recyclable_sent_to_other=(pred[y != "other"] == "other").mean()))
        print(tag, rows[-1])
        print(cm.round(2).to_string())
        final = lr().fit(X, y)
        if Fe is not None:
            pe = final.predict(np.hstack([Fe[n] for n in feats]))
            rows[-1]["heldout_ewaste_to_other"] = (pe == "other").mean()
            print(tag, "held-out e-waste ->", pd.Series(pe).value_counts(normalize=True).round(3).to_dict())
        export(final, feats, C.MODELS / f"waste_classifier_{tag}.npz")
    pd.DataFrame(rows).to_csv(C.RESULTS / "demo_6bin_cv.csv", index=False)


if __name__ == "__main__":
    main()
