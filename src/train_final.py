"""Train the deployable model on ALL available data and save it.

Default method = "Fusion (3 CNNs) + SVM" (main benchmark comparison);
pass another method name from models.METHODS to change it, e.g.
    python src/train_final.py "MobileNetV2 + LogReg"
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import features as F  # noqa: E402
from models import METHODS, feature_matrix  # noqa: E402


def main(method="Fusion (3 CNNs) + SVM", out_name="waste_classifier.joblib"):
    df = pd.read_csv(C.RESULTS / "manifest.csv")
    feats, _, factory = METHODS[method]
    X = feature_matrix(feats, F.load)
    y = df["label"].values
    clf = factory().fit(X, y)
    bundle = dict(method=method, feats=feats, pipeline=clf, classes=clf.classes_,
                  trained_on=df["dataset"].value_counts().to_dict())
    out = C.MODELS / out_name
    joblib.dump(bundle, out)
    print(f"saved {out} ({method}, {len(y)} images, classes={list(clf.classes_)})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
