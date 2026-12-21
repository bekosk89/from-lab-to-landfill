"""All report/slide figures from the CSVs in results/."""
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
import features as F  # noqa: E402

# validated categorical order (dataviz reference palette) + one-hue blue ramp
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DS_COLOR = {"trashnet": S[0], "realwaste": S[1], "garbage12": S[2], "combined": S[3], "trashbox": S[5], "own": S[4]}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "font.family": "DejaVu Sans", "savefig.dpi": 300,
                     "savefig.bbox": "tight", "legend.frameon": False})
FIG = C.FIGS
FIG.mkdir(parents=True, exist_ok=True)
ORDER = C.CLASSES


def nice(ds):
    return C.DATASET_NICE.get(ds, ds)


def fig_samples(df):
    dss = [d for d in ["trashnet", "realwaste", "garbage12", "trashbox", "own"] if (df.dataset == d).any()]
    rng = np.random.default_rng(3)
    ncol = 2 * len(dss)
    fig, ax = plt.subplots(len(ORDER), ncol, figsize=(1.0 * ncol, 1.0 * len(ORDER) + 0.3))
    for r, c in enumerate(ORDER):
        for j, ds in enumerate(dss):
            cand = df[(df.dataset == ds) & (df.label == c)].path.values
            for k in range(2):
                a = ax[r, 2 * j + k]
                a.axis("off")
                if len(cand):
                    im = F.load_bgr(rng.choice(cand), 256)
                    h, w = im.shape[:2]
                    s = min(h, w)
                    im = im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
                    a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                else:
                    a.text(0.5, 0.5, "not in\ndataset", ha="center", va="center", color=INK2, fontsize=7)
                if r == 0 and k == 0:
                    a.set_title(nice(ds), loc="left", fontsize=8, color=INK)
        ax[r, 0].text(-0.08, 0.5, c, transform=ax[r, 0].transAxes, ha="right", va="center", fontsize=8)
    plt.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(FIG / "fig_dataset_samples.png")
    plt.close(fig)


def fig_benchmark(bm):
    dss = [d for d in ["trashnet", "realwaste", "garbage12", "trashbox", "combined", "own"] if d in bm.dataset.unique()]
    methods = list(dict.fromkeys(bm.method))
    hc = [m for m in methods if m.startswith("HC")]
    deep = [m for m in methods if not m.startswith("HC")]
    # bottom-up positions with a header gap above each group
    ypos = {}
    for i, m in enumerate(reversed(deep)):
        ypos[m] = i
    top_deep = len(deep) - 1
    for i, m in enumerate(reversed(hc)):
        ypos[m] = top_deep + 1.9 + i
    top_hc = top_deep + 1.9 + len(hc) - 1
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    h = 0.8 / len(dss)
    for i, ds in enumerate(dss):
        sub = bm[bm.dataset == ds].set_index("method").reindex(methods)
        ax.barh([ypos[m] + (len(dss) / 2 - i - 0.5) * h for m in methods], sub.f1, h * 0.92,
                color=DS_COLOR[ds], label=nice(ds))
    ax.set_yticks([ypos[m] for m in methods], methods)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Macro F1 (5-fold CV)")
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    for y, t in [(top_hc + 0.85, "Handcrafted OpenCV features (HSV + HOG + LBP + GLCM)"),
                 (top_deep + 0.85, "Pretrained CNN features (frozen ImageNet backbones)")]:
        ax.text(0.0, y, t, ha="left", va="center", color=INK, fontsize=7.5, fontweight="bold")
    ax.set_ylim(-0.6, top_hc + 1.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(dss))
    fig.savefig(FIG / "fig_benchmark_f1.png")
    plt.close(fig)


def _oof(ds, method):
    f = C.RESULTS / "oof" / f"{ds}__{method.replace(' ', '_').replace('/', '-')}.npz"
    d = np.load(f, allow_pickle=False)
    return d["proba"], d["classes"], d["y"]


def fig_confusion(bm, method_hc, method_deep):
    dss = [d for d in ["trashnet", "realwaste", "garbage12", "combined"] if d in bm.dataset.unique()]
    fig, axes = plt.subplots(2, len(dss), figsize=(2.3 * len(dss), 4.4))
    for r, m in enumerate([method_hc, method_deep]):
        for j, ds in enumerate(dss):
            a = axes[r, j]
            proba, classes, y = _oof(ds, m)
            labs = [c for c in ORDER if c in classes]
            pred = classes[proba.argmax(1)]
            cm = confusion_matrix(y, pred, labels=labs, normalize="true")
            a.imshow(cm, cmap=BLUES, vmin=0, vmax=1)
            for (i, k), v in np.ndenumerate(cm):
                a.text(k, i, f"{v:.2f}".lstrip("0") if v < 1 else "1", ha="center", va="center",
                       fontsize=6.5, color="white" if v > 0.55 else INK)
            a.set_xticks(range(len(labs)), labs, rotation=45, ha="right", fontsize=6.5)
            a.set_yticks(range(len(labs)), labs if j == 0 else [""] * len(labs), fontsize=6.5)
            acc = (pred == y).mean()
            a.set_title(f"{nice(ds)}\n{m} - acc {acc:.2f}", fontsize=6.5, color=INK)
            a.tick_params(length=0)
            for s in a.spines.values():
                s.set_visible(False)
    fig.text(0.02, 0.5, "true class", rotation=90, va="center", color=INK2)
    fig.text(0.5, 0.0, "predicted bin", ha="center", color=INK2)
    plt.tight_layout(rect=(0.03, 0.02, 1, 1))
    fig.savefig(FIG / "fig_confusion.png")
    plt.close(fig)


def fig_confusion_best(method="Fusion (3 CNNs) + SVM"):
    dss = [d for d in ["trashnet", "realwaste", "garbage12", "own"]
           if (C.RESULTS / "oof" / f"{d}__{method.replace(' ', '_')}.npz").exists()]
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.25))
    for j, (a, ds) in enumerate(zip(axes, dss)):
        proba, classes, y = _oof(ds, method)
        labs = [c for c in ORDER if c in classes]
        pred = classes[proba.argmax(1)]
        cm = confusion_matrix(y, pred, labels=labs, normalize="true")
        a.imshow(cm, cmap=BLUES, vmin=0, vmax=1)
        for (i, k), v in np.ndenumerate(cm):
            a.text(k, i, f"{v:.2f}".lstrip("0") if v < 1 else "1", ha="center", va="center",
                   fontsize=7, color="white" if v > 0.55 else INK)
        a.set_xticks(range(len(labs)), labs, rotation=40, ha="right")
        a.set_yticks(range(len(labs)), labs)
        a.tick_params(length=0)
        a.set_title(f"{nice(ds)}\naccuracy {(pred == y).mean():.3f}", fontsize=8)
        for sp in a.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("true class")
    axes[1].set_xlabel("predicted bin")
    plt.tight_layout(w_pad=0.6)
    fig.savefig(FIG / "fig_confusion_best.png")
    plt.close(fig)


def fig_copies(n=3):
    """TrashNet photos found inside Garbage-12 (perceptual-hash duplicates)."""
    ex = pd.read_csv(C.RESULTS / "excluded.csv")
    ex = ex[ex.copy_of_dataset == "trashnet"].sample(n, random_state=4)
    fig, axes = plt.subplots(1, 2 * n, figsize=(2.0 * 2 * n, 2.4))
    for k, (_, r) in enumerate(ex.iterrows()):
        for j, (p, t) in enumerate([(r.copy_of, "TrashNet"), (r.path, "Garbage-12 (" + Path(r.path).parent.name + ")")]):
            a = axes[2 * k + j]
            im = F.load_bgr(p, 400)
            a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            a.set_title(t, fontsize=8)
            a.axis("off")
    plt.tight_layout(w_pad=0.4)
    fig.savefig(FIG / "fig_copies.png")
    plt.close(fig)


def fig_cross(cd):
    methods = ["HC + SVM (RBF)", "Fusion (3 CNNs) + SVM"]
    doms = list(dict.fromkeys(cd[cd.train != "all others"].train))
    short = {d: nice(d).split(" ")[0] for d in doms}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
    for a, m in zip(axes, methods):
        sub = cd[cd.method == m]
        M = sub[sub.train != "all others"].pivot(index="train", columns="test", values="acc").reindex(index=doms, columns=doms)
        rows = [short[d] for d in doms]
        vals = M.values
        if (sub.train == "all others").any():
            lo = sub[sub.train == "all others"].set_index("test").acc.reindex(doms).values
            vals = np.vstack([vals, lo])
            rows.append("other two")
        a.imshow(vals, cmap=BLUES, vmin=0, vmax=1)
        for (i, k), v in np.ndenumerate(vals):
            a.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                   color="white" if v > 0.55 else INK, fontweight="bold" if i == k else "normal")
        if len(rows) > len(doms):
            a.axhline(len(doms) - 0.5, color="white", lw=3)
        a.set_xticks(range(len(doms)), [short[d] for d in doms], rotation=25, ha="right")
        a.set_yticks(range(len(rows)), rows)
        a.tick_params(length=0)
        a.set_xlabel("tested on")
        a.set_ylabel("trained on")
        a.set_title(m, fontsize=8.5)
        for sp in a.spines.values():
            sp.set_visible(False)
    plt.tight_layout()
    fig.savefig(FIG / "fig_cross_domain.png")
    plt.close(fig)


def fig_adapt(ad):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    methods = list(dict.fromkeys(ad.method))
    ax.axvspan(150, 200, color="#efefef", lw=0)
    ax.text(175, 0.985, "brief: 150-200\nown photos/class", ha="center", va="top", fontsize=6, color=INK2)
    for i, m in enumerate(methods):
        g = ad[ad.method == m].groupby("k")
        mu, sd = g.acc.mean(), g.acc.std()
        ax.plot(mu.index, mu.values, color=S[i], lw=2, marker="o", ms=3.5)
        ax.fill_between(mu.index, mu - sd, mu + sd, color=S[i], alpha=0.15, lw=0)
        lo = g.acc_local_only.mean().dropna()
        ax.plot(lo.index, lo.values, color=S[i], lw=1.2, ls="--", marker="s", ms=2.5)
    ax.set_xlabel("k = local (RealWaste) training photos per class")
    ax.set_ylabel("accuracy on held-out RealWaste")
    ax.set_ylim(0.28, 1)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    h1 = [Line2D([], [], color=S[i], lw=2, label=m) for i, m in enumerate(methods)]
    h2 = [Line2D([], [], color=INK2, lw=2, marker="o", ms=3, label="TrashNet + k local"),
          Line2D([], [], color=INK2, lw=1.2, ls="--", marker="s", ms=2.5, label="k local only")]
    leg1 = ax.legend(handles=h1, fontsize=6, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=1)
    ax.add_artist(leg1)
    ax.legend(handles=h2, fontsize=6, loc="upper right", bbox_to_anchor=(1, -0.2))
    fig.savefig(FIG / "fig_adaptation.png")
    plt.close(fig)


def fig_tsne(df):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    X = F.load("mobilenet_v2")
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    Z = TSNE(2, perplexity=40, random_state=0, init="pca").fit_transform(PCA(50, random_state=0).fit_transform(X))
    np.save(C.RESULTS / "tsne_mnv2.npy", Z)
    dss = [d for d in ["trashnet", "realwaste", "garbage12", "trashbox", "own"] if (df.dataset == d).any()]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.9), sharex=True, sharey=True)
    for a, c in zip(axes, ORDER):
        a.scatter(Z[:, 0], Z[:, 1], s=1, color="#d9d9d9", lw=0, rasterized=True)
        for ds in dss:
            m = ((df.label == c) & (df.dataset == ds)).values
            if m.any():
                a.scatter(Z[m, 0], Z[m, 1], s=2.5, color=DS_COLOR[ds], lw=0, label=nice(ds), rasterized=True)
        a.set_title(c, fontsize=8)
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(dss), markerscale=4, bbox_to_anchor=(0.5, -0.07))
    fig.savefig(FIG / "fig_tsne.png")
    plt.close(fig)


def fig_reject(curves, ds="realwaste"):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    cv = curves[(curves.dataset == ds)]
    methods = [m for m in ["HC + SVM (RBF)", "MobileNetV2 + LogReg", "Fusion (3 CNNs) + SVM"] if m in set(cv.method)]
    for i, m in enumerate(methods):
        rc = cv[(cv.method == m) & (cv.policy == "risk-coverage")]
        axes[0].plot(rc.coverage, rc.auto_acc, color=S[i], lw=2, marker="o", ms=3.5, label=m)
        ca = cv[(cv.method == m) & (cv.policy == "cost-aware")].sort_values("manual_rate")
        axes[1].plot(100 * ca.manual_rate, ca.severe_per_1000, color=S[i], lw=2, label=m)
    axes[0].set_xlabel("coverage (share of items sorted automatically)")
    axes[0].set_ylabel("accuracy on auto-sorted items")
    axes[0].invert_xaxis()
    axes[1].set_xlabel("% of items sent to manual check")
    axes[1].set_ylabel("severe contaminations per 1000 items")
    axes[1].set_xlim(0, 50)
    for a in axes:
        a.yaxis.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
    axes[0].legend(fontsize=6.5, loc="lower right")
    plt.tight_layout()
    fig.savefig(FIG / "fig_reject.png")
    plt.close(fig)


def fig_occlusion():
    s = pd.read_csv(C.RESULTS / "occlusion_samples.csv")
    n = len(s)
    fig, axes = plt.subplots(2, n // 2, figsize=(1.15 * n / 2 * 1.55, 3.9))
    orange = np.array([244, 114, 48]) / 255
    for a, (_, r) in zip(axes.ravel(), s.iterrows()):
        d = np.load(C.RESULTS / "oof" / f"occlusion_{r.idx}.npz")
        im = cv2.cvtColor(d["im"], cv2.COLOR_BGR2RGB) / 255.0
        h = d["heat"]
        h = h / (h.max() + 1e-9)
        alpha = 0.75 * h[..., None]
        over = im * 0.55 * (1 - alpha) + orange * alpha + 0.45 * im * alpha
        a.imshow(np.clip(over, 0, 1))
        ok = "" if r.true == r.pred else "  (wrong)"
        a.set_title(f"{nice(r.dataset).split(' ')[0]}: {r.true}\n-> {r.pred} {r.p:.2f}{ok}", fontsize=6.5)
        a.axis("off")
    plt.tight_layout(h_pad=1.6)
    fig.savefig(FIG / "fig_occlusion.png")
    plt.close(fig)


def main(which=None):
    df = pd.read_csv(C.RESULTS / "manifest.csv")
    bm = pd.read_csv(C.RESULTS / "benchmark.csv")
    jobs = {
        "samples": lambda: fig_samples(df),
        "benchmark": lambda: fig_benchmark(bm),
        "confusion": lambda: fig_confusion(bm, "HC + SVM (RBF)", "Fusion (3 CNNs) + SVM"),
        "confusion_best": fig_confusion_best,
        "copies": fig_copies,
        "cross": lambda: fig_cross(pd.read_csv(C.RESULTS / "cross_domain.csv")),
        "adapt": lambda: fig_adapt(pd.read_csv(C.RESULTS / "adaptation_curve.csv")),
        "tsne": lambda: fig_tsne(df),
        "reject": lambda: fig_reject(pd.read_csv(C.RESULTS / "reject_curves.csv")),
        "occlusion": fig_occlusion,
    }
    for k, fn in jobs.items():
        if which and k not in which:
            continue
        try:
            fn()
            print("ok", k)
        except FileNotFoundError as e:
            print("skip", k, "-", e)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
