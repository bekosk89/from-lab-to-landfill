"""Learning from user corrections in real time ("feedback memory").

When a user says "wrong, this is <bin>", we store the photo's CNN feature vector
with the correct bin. For every new photo we look for the most similar stored
correction (cosine similarity of standardised features). If it is similar enough,
the stored bin overrides / blends into the model's answer. No retraining is
needed, so the effect is immediate; the photos are also saved so the model can be
retrained properly later (tools/train_demo_with_other.py).

Files (shared by live_demo.py and web_demo.py):
    feedback/memory_<model>.npz    feature vectors + bins (one per model)
    feedback/<bin>/<time>.jpg      the corrected photos
"""
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "feedback"
SIM_THRESHOLD = 0.60   # cosine similarity above which a stored correction applies (calibrated on repeat photos)


class FeedbackMemory:
    """One memory file per model (the fast and accurate models use different features).
    The saved photos are the ground truth: if a model's memory is missing photos (e.g. they
    were corrected while the other model was active), they are re-embedded on start-up."""

    def __init__(self, dim, name="model", embed=None, reset=False):
        self.path = DIR / f"memory_{name}.npz"
        self.dim = dim
        self.V = np.zeros((0, dim), np.float32)
        self.y = np.zeros(0, dtype="U16")
        self.files = np.zeros(0, dtype="U200")
        if reset and DIR.exists():  # keep old corrections aside instead of deleting them
            DIR.rename(DIR.parent / f"feedback_old_{time.strftime('%Y%m%d_%H%M%S')}")
        if self.path.exists():
            z = np.load(self.path)
            if z["V"].shape[1] == dim:
                self.V, self.y, self.files = z["V"], z["y"], z["files"]
        if embed is not None and DIR.exists():
            known = set(self.files)
            new = [(f, f.parent.name) for f in sorted(DIR.glob("*/*.jpg"))
                   if f.relative_to(DIR).as_posix() not in known]
            for f, lab in new:
                im = cv2.imread(str(f))
                if im is not None:
                    self.add(embed(im), lab, None, f.relative_to(DIR).as_posix())

    def __len__(self):
        return len(self.y)

    def add(self, vec, label, image=None, rel=""):
        if image is not None:
            d = DIR / label
            d.mkdir(parents=True, exist_ok=True)
            f = d / f"{time.strftime('%Y%m%d_%H%M%S')}_{len(self.y) + 1:03d}.jpg"
            cv2.imwrite(str(f), image)
            rel = f.relative_to(DIR).as_posix()
        v = (vec / (np.linalg.norm(vec) + 1e-9)).astype(np.float32)
        self.V = np.vstack([self.V, v[None]])
        self.y = np.append(self.y, np.array([label], dtype="U16"))
        self.files = np.append(self.files, np.array([rel], dtype="U200"))
        DIR.mkdir(parents=True, exist_ok=True)
        np.savez(self.path, V=self.V, y=self.y, files=self.files)

    def lookup(self, vecs):
        """For each vector: (best label or '', similarity)."""
        if not len(self.y):
            return [("", 0.0)] * len(vecs)
        U = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
        S = U @ self.V.T
        j = S.argmax(1)
        return [(self.y[k], float(S[i, k])) if S[i, k] >= SIM_THRESHOLD else ("", float(S[i, k]))
                for i, k in enumerate(j)]
