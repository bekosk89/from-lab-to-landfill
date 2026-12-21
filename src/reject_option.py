"""Unique experiment 2 - "When unsure, ask a human": cost-aware reject option.

A real sorting line does not have to guess. Sending an item to a manual
check costs labour, but a wrong bin can contaminate a whole bale (food in
paper, glass shards in paper pulp). We turn the classifier's probabilities
into decisions that minimise expected cost:

    cost(bin b | x) = sum_y p(y|x) * COST[y, b]
    choose argmin_b cost(b|x), unless min_b cost(b|x) > R  -> MANUAL CHECK

COST below is an assumption you can change (and should discuss in the
report); the method works for any matrix.

Inputs: out-of-fold probabilities saved by run_benchmark.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402

CLASSES = np.array(sorted(C.CLASSES))  # sklearn orders classes alphabetically
# rows = true class, columns = bin chosen; order = CLASSES (alphabetical)
# food, glass, metal, paper, plastic
_COST = {
    # true food in a recycling bin spoils the bale
    "food":    {"food": 0, "glass": 3, "metal": 3, "paper": 3, "plastic": 3},
    # glass shards in paper pulp are a safety + quality problem
    "glass":   {"food": 1.5, "glass": 0, "metal": 1, "paper": 3, "plastic": 1},
    "metal":   {"food": 1.5, "glass": 1, "metal": 0, "paper": 1, "plastic": 1},
    "paper":   {"food": 1.5, "glass": 1, "metal": 1, "paper": 0, "plastic": 1},
    "plastic": {"food": 1.5, "glass": 1, "metal": 1, "paper": 1, "plastic": 0},
}
# 6-bin demo model: "other" = general waste (landfill). A non-recyclable item in a recycling
# bin contaminates it (1.5, food bin 2); a recyclable thrown into "other" is lost (1).
for _t in list(_COST):
    _COST[_t]["other"] = 1.0
_COST["other"] = {"food": 2, "glass": 1.5, "metal": 1.5, "paper": 1.5, "plastic": 1.5, "other": 0}
DEFAULT_R = 0.25  # cost of one manual check, relative to a normal wrong bin (=1)


def cost_matrix(classes):
    return np.array([[_COST[t][b] for b in classes] for t in classes], float)


def decide(proba, classes, R=DEFAULT_R):
    """Return chosen class index per item, or -1 for MANUAL CHECK."""
    Cm = cost_matrix(classes)
    exp_cost = proba @ Cm          # (n, bins)
    b = exp_cost.argmin(1)
    reject = exp_cost.min(1) > R
    b[reject] = -1
    return b


def evaluate_policy(y_idx, decision, classes):
    Cm = cost_matrix(classes)
    auto = decision >= 0
    n = len(y_idx)
    cost = np.where(auto, Cm[y_idx, np.clip(decision, 0, None)], 0.0)
    wrong = auto & (decision != y_idx)
    severe = auto & (Cm[y_idx, np.clip(decision, 0, None)] >= 3)
    return dict(manual_rate=1 - auto.mean(),
                auto_acc=(~wrong[auto]).mean() if auto.any() else np.nan,
                missort_per_1000=1000 * wrong.mean(),
                severe_per_1000=1000 * severe.mean(),
                bin_cost_per_item=cost.mean())


def main():
    oof = C.RESULTS / "oof"
    rows, curves = [], []
    for ds in ["realwaste", "garbage12"]:
        for mname in ["HC + SVM (RBF)", "MobileNetV2 + LogReg", "Fusion (3 CNNs) + LogReg", "Fusion (3 CNNs) + SVM"]:
            f = oof / f"{ds}__{mname.replace(' ', '_').replace('/', '-')}.npz"
            if not f.exists():
                continue
            d = np.load(f, allow_pickle=False)
            proba, classes, y = d["proba"], d["classes"], d["y"]
            if len(classes) != 5:
                continue
            y_idx = np.searchsorted(classes, y)
            Cm = cost_matrix(classes)
            # policy A: plain argmax
            base = evaluate_policy(y_idx, proba.argmax(1), classes)
            rows.append(dict(dataset=ds, method=mname, policy="argmax (no reject)", R=np.nan, **base,
                             total_cost=base["bin_cost_per_item"]))
            # policy B: cost-aware with reject, sweep R
            for R in np.round(np.linspace(0.02, 1.5, 75), 3):
                dec = decide(proba, classes, R)
                ev = evaluate_policy(y_idx, dec, classes)
                ev["total_cost"] = ev["bin_cost_per_item"] + R * ev["manual_rate"]
                curves.append(dict(dataset=ds, method=mname, policy="cost-aware", R=R, **ev))
            ev = evaluate_policy(y_idx, decide(proba, classes, DEFAULT_R), classes)
            ev["total_cost"] = ev["bin_cost_per_item"] + DEFAULT_R * ev["manual_rate"]
            rows.append(dict(dataset=ds, method=mname, policy=f"cost-aware reject (R={DEFAULT_R})", R=DEFAULT_R, **ev))
            # policy C: plain confidence threshold, same manual rate as B at DEFAULT_R
            dec_b = decide(proba, classes, DEFAULT_R)
            rate = (dec_b < 0).mean()
            conf = proba.max(1)
            thr = np.quantile(conf, rate) if rate > 0 else -1
            dec_c = np.where(conf > thr, proba.argmax(1), -1)
            ev = evaluate_policy(y_idx, dec_c, classes)
            ev["total_cost"] = ev["bin_cost_per_item"] + DEFAULT_R * ev["manual_rate"]
            rows.append(dict(dataset=ds, method=mname, policy="confidence threshold (same manual rate)", R=DEFAULT_R, **ev))
            # risk-coverage curve (selective classification)
            order = np.argsort(-conf)
            correct = (proba.argmax(1) == y_idx)[order]
            cov = np.arange(1, len(order) + 1) / len(order)
            acc_at = np.cumsum(correct) / np.arange(1, len(order) + 1)
            for c in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]:
                i = int(c * len(order)) - 1
                curves.append(dict(dataset=ds, method=mname, policy="risk-coverage", coverage=c, auto_acc=acc_at[i]))
            # calibration (expected calibration error, 10 bins)
            bins = np.linspace(0, 1, 11)
            ece = 0
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (conf > lo) & (conf <= hi)
                if m.any():
                    ece += m.mean() * abs((proba.argmax(1) == y_idx)[m].mean() - conf[m].mean())
            rows[-1]["ece_model"] = ece
    pd.DataFrame(rows).to_csv(C.RESULTS / "reject_summary.csv", index=False)
    pd.DataFrame(curves).to_csv(C.RESULTS / "reject_curves.csv", index=False)
    print(pd.DataFrame(rows)[["dataset", "method", "policy", "manual_rate", "auto_acc",
                              "missort_per_1000", "severe_per_1000", "total_cost"]].round(3).to_string())


if __name__ == "__main__":
    main()
