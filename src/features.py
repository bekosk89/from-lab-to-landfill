"""Feature extraction.

1. Handcrafted (classic OpenCV / scikit-image) descriptor, 2,330-D:
   - HSV colour histogram 8x8x8 (512)       -> colour (brown cardboard, green glass)
   - HOG on 128x128 grey (1,764)            -> shape / edges (bottles, cans)
   - multi-scale uniform LBP (10 + 18)      -> surface texture (paper fibres, foil)
   - GLCM contrast/homogeneity/energy/correlation at 4 angles (16)
   - colour moments: mean/std/skew per HSV channel (9) + edge density (1)
2. Deep embeddings from ImageNet-pretrained CNNs run with ONNX Runtime
   (OpenCV DNN gives identical outputs, it is just slower on CPU):
   SqueezeNet v1.1 (512-D), MobileNet v1 (1,024-D), MobileNet v2 (1,280-D).

Features are cached in cache/<name>.npy aligned with results/manifest.csv.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def load_bgr(path, max_side=512):
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = C.ROOT / path  # manifest paths are stored relative to the project root
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(path)
    h, w = im.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return im


# ------------------------------------------------------------------ handcrafted
def handcrafted(im):
    sq = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sq, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8], [0, 180, 0, 256, 0, 256]).ravel()
    hist /= hist.sum() + 1e-9
    gray = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY)
    h = hog(gray, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2),
            block_norm="L2-Hys", feature_vector=True)
    lbps = []
    for P, R in ((8, 1), (16, 2)):
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        lh, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2))
        lbps.append(lh / (lh.sum() + 1e-9))
    q = (gray // 32).astype(np.uint8)
    glcm = graycomatrix(q, [2], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=8,
                        symmetric=True, normed=True)
    tex = np.concatenate([graycoprops(glcm, p).ravel()
                          for p in ("contrast", "homogeneity", "energy", "correlation")])
    hsvf = hsv.reshape(-1, 3).astype(np.float32)
    mu, sd = hsvf.mean(0), hsvf.std(0) + 1e-6
    sk = (((hsvf - mu) / sd) ** 3).mean(0)
    edges = cv2.Canny(gray, 80, 160).mean() / 255.0
    return np.concatenate([hist, h, *lbps, tex, mu / 255, sd / 255, sk, [edges]]).astype(np.float32)


# ------------------------------------------------------------------ deep
class Backbone:
    def __init__(self, name):
        import onnxruntime as ort
        cfg = C.BACKBONES[name]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(C.MODELS / cfg["file"]), so,
                                         providers=["CPUExecutionProvider"])
        self.cfg = cfg
        self.inp = self.sess.get_inputs()[0].name

    def blob(self, ims):
        c = self.cfg
        return cv2.dnn.blobFromImages(ims, c["scale"], (c["size"], c["size"]), c["mean"],
                                      swapRB=False, crop=True)

    def run(self, blob, outputs=("feat",)):
        names = [self.cfg["feat"] if o == "feat" else "out_prob" for o in outputs]
        res = self.sess.run(names, {self.inp: blob})
        out = []
        for o, r in zip(outputs, res):
            if o == "feat":
                r = r.mean(axis=(2, 3))  # global average pool (needed for SqueezeNet)
            else:
                r = r.reshape(len(r), -1)
            out.append(r)
        return out

    def embed(self, ims):
        return self.run(self.blob(ims))[0]


def extract_all(names=("handcrafted", "squeezenet", "mobilenet_v1", "mobilenet_v2"),
                batch=32, force=False):
    df = pd.read_csv(C.RESULTS / "manifest.csv")
    C.CACHE.mkdir(exist_ok=True)
    key_file = C.CACHE / "paths.txt"
    paths = df["path"].tolist()
    old_paths = key_file.read_text().splitlines() if key_file.exists() and not force else []
    old_pos = {p: i for i, p in enumerate(old_paths)}
    timing = {}
    for name in names:
        out = C.CACHE / f"{name}.npy"
        old = np.load(out) if out.exists() and old_pos else None
        have = old is not None and old.shape[0] == len(old_paths)
        todo = [p for p in paths if not (have and p in old_pos)]  # incremental: only new images
        if not todo and have and old_paths == paths:
            continue
        t0 = time.time()
        new = {}
        if todo:
            if name == "handcrafted":
                for k, p in enumerate(todo):
                    new[p] = handcrafted(load_bgr(p))
                    if k % 200 == 0:
                        print(f"\r{name}: {k}/{len(todo)}", end="", flush=True)
            else:
                bb = Backbone(name)
                for i in range(0, len(todo), batch):
                    chunk = todo[i:i + batch]
                    for p, f in zip(chunk, bb.embed([load_bgr(p) for p in chunk])):
                        new[p] = f
                    print(f"\r{name}: {i + len(chunk)}/{len(todo)}", end="", flush=True)
            print()
        X = np.stack([new[p] if p in new else old[old_pos[p]] for p in paths])
        np.save(out, X.astype(np.float32))
        if todo:
            timing[name] = (time.time() - t0) / len(todo) * 1000
            print(f"{name}: {X.shape} ({len(todo)} new), {timing[name]:.1f} ms/image (incl. JPEG decode)")
    key_file.write_text("\n".join(paths))
    return timing


def load(name):
    return np.load(C.CACHE / f"{name}.npy")


if __name__ == "__main__":
    extract_all(force="--force" in sys.argv)
