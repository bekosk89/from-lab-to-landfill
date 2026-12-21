"""Sort waste from an image, a folder of images, or a live webcam.

    python src/predict.py photo.jpg                 # one image -> prints decision, saves overlay
    python src/predict.py some_folder/ --out preds.csv
    python src/predict.py --webcam                  # live demo (press q to quit)

Defaults to the six-class NPZ logistic model and uses the cost-aware
reject rule from src/reject_option.py: if the cheapest bin is still more
expensive than a manual check, the item is flagged MANUAL CHECK.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import features as F  # noqa: E402
from reject_option import DEFAULT_R, decide  # noqa: E402


class LightPipe:
    """L2-normalise -> standardise -> softmax(logistic regression), from a plain .npz
    (made by tools/export_light.py). No scikit-learn or pickle needed."""

    def __init__(self, path):
        z = np.load(path)
        self.mean, self.scale = z["mean"], z["scale"]
        self.coef, self.intercept = z["coef"], z["intercept"]
        self.classes_ = z["classes"].astype(str)
        self.feats = tuple(str(f) for f in z["feats"])

    def predict_proba(self, X):
        X = np.asarray(X, np.float64)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        z = ((X - self.mean) / self.scale) @ self.coef.T + self.intercept
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


def find_model(fast=False, five_bins=False):
    """Demo default: the 6-bin model (with "other") if present; else the 5-bin joblib
    (after run_all.sh); else the light 5-bin .npz."""
    suffix = "_fast" if fast else ""
    cands = [] if five_bins else [f"waste_classifier_6bin{suffix}.npz"]
    cands += [f"waste_classifier{suffix}.joblib", f"waste_classifier{suffix}.npz"]
    for name in cands:
        if (C.MODELS / name).exists():
            return C.MODELS / name
    raise SystemExit(f"no model found in {C.MODELS} (looked for {', '.join(cands)})")


class WasteSorter:
    """Model + two demo safety nets:
    * gadget gate: the CNNs' ImageNet heads recognise electronics -> "other"
      (only for models that have an "other" bin; tools/gadget_gate.py)
    * feedback memory: user corrections override similar photos (src/feedback.py)"""

    def __init__(self, model_path=None, R=DEFAULT_R, use_gate=True, use_memory=True, reset_memory=False):
        model_path = Path(model_path) if model_path else find_model()
        if model_path.suffix == ".npz":
            self.pipe = LightPipe(model_path)
            self.classes, self.feats = self.pipe.classes_, self.pipe.feats
        else:
            import joblib
            b = joblib.load(model_path)
            self.pipe, self.classes, self.feats = b["pipeline"], b["classes"], b["feats"]
        self.classes = np.array([str(c) for c in self.classes])
        self.backbones = {n: F.Backbone(n) for n in self.feats if n != "handcrafted"}
        self.R = R
        self.gate = None
        gp = C.MODELS / "gadget_gate.npz"
        if use_gate and "other" in self.classes and gp.exists():
            z = np.load(gp)
            names = [n for n in self.backbones if n in set(z["backbones"].astype(str))]
            thr = float(z["threshold_mobilenet_v2"]) if names == ["mobilenet_v2"] else float(z["threshold_all"])
            if names:
                self.gate = dict(classes=z["classes"], names=names, thr=thr)
        self.memory = None
        if use_memory:
            from feedback import FeedbackMemory
            dim = len(self.pipe.mean) if isinstance(self.pipe, LightPipe) else \
                sum({"mobilenet_v2": 1280, "mobilenet_v1": 1024, "squeezenet": 512}.get(n, 2330) for n in self.feats)
            self.memory = FeedbackMemory(dim, model_path.stem, reset=reset_memory,
                                         embed=lambda im: self.memory_vec(self._embed([im])[0])[0])

    def _embed(self, ims):
        """Feature matrix + gadget score (or None)."""
        parts, gate = [], np.zeros(len(ims))
        for n in self.feats:
            if n == "handcrafted":
                parts.append(np.stack([F.handcrafted(im) for im in ims]))
                continue
            bb = self.backbones[n]
            if self.gate and n in self.gate["names"]:
                f, p = bb.run(bb.blob(ims), outputs=("feat", "prob"))
                gate += p[:, self.gate["classes"]].sum(1) / len(self.gate["names"])
            else:
                f = bb.run(bb.blob(ims))[0]
            parts.append(f)
        return np.hstack(parts), (gate if self.gate else None)

    def memory_vec(self, X):
        """Vectors used for similarity: the model's own standardised features when available."""
        if isinstance(self.pipe, LightPipe):
            Z = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
            return (Z - self.pipe.mean) / self.pipe.scale
        return X

    def features(self, ims):
        return self._embed(ims)[0]

    def analyse(self, ims):
        """Returns dict(labels, proba, X, why) with gate + memory applied."""
        X, gate = self._embed(ims)
        proba = self.pipe.predict_proba(X).copy()
        why = [""] * len(ims)
        k_other = int(np.where(self.classes == "other")[0][0]) if "other" in self.classes else None
        if gate is not None and k_other is not None:
            for i in np.where(gate > self.gate["thr"])[0]:
                proba[i] = 0.1 * proba[i]
                proba[i, k_other] += 0.9
                why[i] = "looks like a gadget"
        if self.memory is not None and len(self.memory):
            for i, (lab, sim) in enumerate(self.memory.lookup(self.memory_vec(X))):
                if lab and lab in self.classes:
                    w = min(1.0, 0.7 + 0.3 * sim)
                    proba[i] *= (1 - w)
                    proba[i, int(np.where(self.classes == lab)[0][0])] += w
                    why[i] = f"learned from a correction (similarity {sim:.2f})"
        dec = decide(proba, self.classes, self.R)
        labels = [self.classes[d] if d >= 0 else "MANUAL CHECK" for d in dec]
        return dict(labels=labels, proba=proba, X=X, why=why)

    def predict(self, ims):
        r = self.analyse(ims)
        return r["labels"], r["proba"]

    def learn(self, X_row, label, image=None):
        """Store a user correction (feature row of one photo + the right bin)."""
        if self.memory is None or label not in self.classes:
            return False
        self.memory.add(self.memory_vec(X_row[None])[0], label, image)
        return True


def draw(im, label, proba, classes, ms=None):
    im = im.copy()
    col = C.BIN_COLORS.get(label, (255, 255, 255))
    h, w = im.shape[:2]
    cv2.rectangle(im, (0, 0), (w, 44), col, -1)
    txt = f"{label.upper()}  ({proba.max():.0%})" + (f"  {ms:.0f} ms" if ms else "")
    cv2.putText(im, txt, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    panel = im[50:50 + 24 * len(classes) + 10, 0:260]
    im[50:50 + 24 * len(classes) + 10, 0:260] = (panel * 0.35).astype(im.dtype)  # dark backdrop for legibility
    for i, (c, p) in enumerate(sorted(zip(classes, proba), key=lambda t: -t[1])):
        y = 70 + 24 * i
        cv2.rectangle(im, (10, y - 14), (10 + int(150 * p), y + 4), C.BIN_COLORS[c], -1)
        cv2.putText(im, f"{c} {p:.2f}", (170, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--webcam", action="store_true")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default=None, help="CSV for folder mode / image for single mode")
    ap.add_argument("--R", type=float, default=DEFAULT_R, help="cost of a manual check (0..1.5)")
    a = ap.parse_args()
    sorter = WasteSorter(R=a.R)

    if a.webcam:
        cap = cv2.VideoCapture(a.camera)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.time()
            labels, proba = sorter.predict([frame])
            ms = (time.time() - t0) * 1000
            cv2.imshow("Automatic waste sorting (q = quit)", draw(frame, labels[0], proba[0], sorter.classes, ms))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    p = Path(a.path)
    files = sorted(f for f in p.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png"}) if p.is_dir() else [p]
    rows = []
    for i in range(0, len(files), 32):
        chunk = files[i:i + 32]
        ims = [F.load_bgr(f) for f in chunk]
        labels, proba = sorter.predict(ims)
        for f, im, lab, pr in zip(chunk, ims, labels, proba):
            rows.append((str(f), lab, float(pr.max())))
            print(f"{f.name:40s} -> {lab:13s} (p={pr.max():.2f})")
            if len(files) == 1:
                out = a.out or f"{f.stem}_sorted.jpg"
                cv2.imwrite(out, draw(im, lab, pr, sorter.classes))
                print("overlay saved to", out)
    if p.is_dir() and a.out:
        import pandas as pd
        pd.DataFrame(rows, columns=["file", "decision", "confidence"]).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
