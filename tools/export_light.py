"""Export a Normalizer -> StandardScaler -> LogisticRegression pipeline to a plain .npz
(no scikit-learn / pickle needed to load it; works with any Python version).

    python tools/export_light.py models/waste_classifier_lr.joblib models/waste_classifier.npz
"""
import sys

import joblib
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
b = joblib.load(src)
pipe = b["pipeline"]
names = [n for n, _ in pipe.steps]
assert names == ["normalizer", "standardscaler", "logisticregression"], names
sc, lr = pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
np.savez(dst, mean=sc.mean_, scale=sc.scale_, coef=lr.coef_, intercept=lr.intercept_,
         classes=np.array(lr.classes_, dtype="U16"), feats=np.array(b["feats"], dtype="U32"), method=np.array(b["method"], dtype="U64"))
print("saved", dst)
