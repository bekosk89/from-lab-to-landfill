"""Demo safety net: a "gadget detector" from the CNNs' own ImageNet heads.

The three backbones were pretrained on ImageNet, which has classes such as
"computer mouse", "laptop", "cellular telephone", "remote control". If the
average ImageNet probability of these gadget classes is high, the item is not one
of the five recyclable materials -> it goes to "other".

The threshold is calibrated on the 10,077 real waste images so that at most 1% of
them would be wrongly flagged.

    python tools/gadget_gate.py [extra_test_folder]
-> models/gadget_gate.npz  (class indices + threshold), results/gadget_gate.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C  # noqa: E402
import features as F  # noqa: E402

# ImageNet class indices (0-based) of electronics / personal gadgets
GADGETS = [447, 481, 482, 485, 487, 508, 527, 528, 530, 531, 589, 590, 592, 605, 613, 620, 622, 626,
           632, 650, 662, 664, 673, 681, 732, 740, 742, 745, 754, 759, 761, 782, 810, 826, 836, 837,
           844, 848, 851, 878, 893]
BACKBONES = ("squeezenet", "mobilenet_v1", "mobilenet_v2")
MAX_FALSE_FLAGS = 0.01


def gadget_scores(paths, cache_name=None):
    """(n, 3) array: gadget probability mass per backbone (columns = BACKBONES)."""
    cache = C.CACHE / f"gadget3_{cache_name}.npy" if cache_name else None
    if cache and cache.exists() and np.load(cache).shape[0] == len(paths):
        return np.load(cache)
    out = np.zeros((len(paths), len(BACKBONES)))
    for j, name in enumerate(BACKBONES):
        bb = F.Backbone(name)
        for i in range(0, len(paths), 32):
            ims = [F.load_bgr(p) for p in paths[i:i + 32]]
            p = bb.run(bb.blob(ims), outputs=("prob",))[0]
            out[i:i + len(ims), j] = p[:, GADGETS].sum(1)
        print(f"{cache_name or 'test'}: {name} done", flush=True)
    if cache:
        np.save(cache, out)
    return out


def main():
    man = pd.read_csv(C.RESULTS / "manifest.csv")
    S = gadget_scores(man.path.tolist(), "waste")
    # thresholds for the two demo models: all three backbones (accurate) and MobileNet v2 alone (fast)
    thr_all = float(np.quantile(S.mean(1), 1 - MAX_FALSE_FLAGS))
    thr_v2 = float(np.quantile(S[:, 2], 1 - MAX_FALSE_FLAGS))
    rows = [dict(set="waste (5 bins), accurate", n=len(S), flagged=(S.mean(1) > thr_all).mean()),
            dict(set="waste (5 bins), fast", n=len(S), flagged=(S[:, 2] > thr_v2).mean())]
    test = C.CACHE / "trashbox_ewaste_test"
    if len(sys.argv) > 1:
        ps = sorted(str(p) for p in Path(sys.argv[1]).iterdir() if p.suffix.lower() in {".jpg", ".png", ".jpeg"})
        T = gadget_scores(ps)
        for p, v in zip(ps, T):
            print(f"  {Path(p).name:18s} accurate {v.mean():.2f} {'OTHER' if v.mean() > thr_all else 'pass '}"
                  f"   fast {v[2]:.2f} {'OTHER' if v[2] > thr_v2 else 'pass'}")
    np.savez(C.MODELS / "gadget_gate.npz", classes=np.array(GADGETS),
             backbones=np.array(BACKBONES, dtype="U16"), threshold_all=thr_all, threshold_mobilenet_v2=thr_v2)
    print(f"thresholds: accurate {thr_all:.3f}  fast {thr_v2:.3f}")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    pd.DataFrame(rows).to_csv(C.RESULTS / "gadget_gate.csv", index=False)


if __name__ == "__main__":
    main()
