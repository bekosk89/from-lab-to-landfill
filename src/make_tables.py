"""LaTeX tables for the IEEE report, generated from results/*.csv
(so the report can never disagree with the experiments)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def load_benchmark():
    """benchmark.csv plus, if present, the transformer rows computed on Colab."""
    bm = pd.read_csv(C.RESULTS / "benchmark.csv")
    extra = C.RESULTS / "benchmark_transformers.csv"
    if extra.exists():
        bm = pd.concat([bm, pd.read_csv(extra)], ignore_index=True).drop_duplicates(["dataset", "method"], keep="last")
    return bm

OUT = C.ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def esc(s):
    return str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def t_datasets():
    s = pd.read_csv(C.RESULTS / "dataset_summary.csv", index_col=0)
    cols = [c for c in ["trashnet", "realwaste", "garbage12", "trashbox", "own"] if c in s.columns]
    head = " & ".join(C.DATASET_NICE[c].split(" (")[0] for c in cols)
    sub = " & ".join("(" + C.DATASET_NICE[c].split(" (")[1] for c in cols)
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule", f"Bin & {head} \\\\",
             f" & {sub} \\\\", r"\midrule"]
    for idx, r in s.iterrows():
        if idx == "total":
            lines.append(r"\midrule")
        lines.append(f"{idx} & " + " & ".join(f"{int(r[c]):,}" if r[c] else "--" for c in cols) + r" \\")
    st_file = C.RESULTS / "dataset_stats.csv"
    if st_file.exists():
        st = pd.read_csv(st_file, index_col=0)
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{" + str(len(cols) + 1) + r"}{l}{\emph{Median image properties}} \\")
        for key, lab, fmt in [("megapixels", "Resolution (MP)", "{:.2f}"), ("border_texture", "Background texture", "{:.1f}"),
                              ("colourfulness", "Colourfulness", "{:.0f}"), ("imbalance_max_min", "Largest/smallest bin", "{:.1f}$\\times$")]:
            lines.append(f"{lab} & " + " & ".join(fmt.format(st.loc[c, key]) if c in st.index else "--" for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "datasets.tex").write_text("\n".join(lines))


def t_benchmark():
    bm = load_benchmark()
    dss = [d for d in ["trashnet", "realwaste", "garbage12", "combined", "trashbox", "own"] if d in bm.dataset.unique()]
    methods = list(dict.fromkeys(bm.method))
    best = {(d, m): bm[bm.dataset == d][m].max() for d in dss for m in ["acc", "prec", "rec", "f1"]}
    meta = bm.groupby("dataset").agg(n=("n", "first"), k=("n_classes", "first"))
    lines = [r"\begin{tabular}{l" + "|cccc" * len(dss) + "}", r"\toprule"]
    lines.append("Method & " + " & ".join(
        rf"\multicolumn{{4}}{{c{'|' if i < len(dss) - 1 else ''}}}{{\textbf{{{C.DATASET_NICE[d].split(' (')[0]}}} ({int(meta.k[d])} cl., {int(meta.n[d]):,} img)}}"
        for i, d in enumerate(dss)) + r" \\")
    lines.append(" & " + " & ".join(["Acc & Prec & Rec & F1"] * len(dss)) + r" \\")
    lines.append(r"\midrule")
    fam_prev = None
    for m in methods:
        fam = bm[bm.method == m].family.iloc[0]
        if fam_prev and fam != fam_prev:
            lines.append(r"\midrule")
        fam_prev = fam
        cells = []
        for d in dss:
            r = bm[(bm.dataset == d) & (bm.method == m)].iloc[0]
            for k in ["acc", "prec", "rec", "f1"]:
                v = f"{r[k]:.2f}"
                cells.append(rf"\textbf{{{v}}}" if v == f"{best[(d, k)]:.2f}" else v)
        lines.append(esc(m) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "benchmark.tex").write_text("\n".join(lines))


def t_cross():
    """Matrix form: for each method, rows = training set, columns = test set (+ 'other two')."""
    cd = pd.read_csv(C.RESULTS / "cross_domain.csv")
    doms = list(dict.fromkeys(cd[cd.train != "all others"].train))
    short = {d: C.DATASET_NICE[d].split(" (")[0] for d in doms}
    lines = [r"\begin{tabular}{ll" + "c" * len(doms) + "}", r"\toprule",
             r"Model & Train $\downarrow$ / Test $\rightarrow$ & " + " & ".join(short[d] for d in doms) + r" \\", r"\midrule"]
    for k, m in enumerate(["HC + SVM (RBF)", "Fusion (3 CNNs) + SVM"]):
        sub = cd[cd.method == m]
        if k:
            lines.append(r"\midrule")
        trains = doms + (["all others"] if (sub.train == "all others").any() else [])
        for j, t in enumerate(trains):
            cells = []
            for d in doms:
                r = sub[(sub.train == t) & (sub.test == d)]
                v = "--" if r.empty else f"{r.acc.iloc[0]:.2f}"
                cells.append(rf"\textbf{{{v}}}" if t == d else v)
            lab = esc(m.replace(" (3 CNNs)", "").replace(" (RBF)", "")) if j == 0 else ""
            tl = "other two" if t == "all others" else short[t]
            lines.append(f"{lab} & {tl} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "cross.tex").write_text("\n".join(lines))


def t_reject(ds="realwaste"):
    r = pd.read_csv(C.RESULTS / "reject_summary.csv")
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Model & Policy & Manual & Acc. & Mis-sorts & Severe \\",
             r" & & check & (auto) & /1000 & /1000 \\", r"\midrule"]
    names = {"argmax (no reject)": "Always sort",
             "confidence threshold (same manual rate)": "Conf.\\ threshold"}
    for k, m in enumerate(["HC + SVM (RBF)", "Fusion (3 CNNs) + SVM"]):
        sub = r[(r.dataset == ds) & (r.method == m)]
        if k:
            lines.append(r"\midrule")
        for j, (_, x) in enumerate(sub.iterrows()):
            n = names.get(x.policy, "\\textbf{Cost-aware}")
            lab = esc(m.replace(" (3 CNNs)", "").replace(" (RBF)", "")) if j == 0 else ""
            lines.append(f"{lab} & {n} & {100 * x.manual_rate:.1f}\\% & {x.auto_acc:.3f} & {x.missort_per_1000:.0f} & {x.severe_per_1000:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "reject.tex").write_text("\n".join(lines))


def t_latency():
    lat = pd.read_csv(C.RESULTS / "latency.csv")
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r"Extractor & MB & ORT & OpenCV \\", r"\midrule"]
    nice = {"squeezenet": "SqueezeNet v1.1", "mobilenet_v1": "MobileNet v1", "mobilenet_v2": "MobileNet v2"}
    for _, x in lat.iterrows():
        n = nice.get(x.backbone, "Handcrafted (HC)")
        cv = "--" if pd.isna(x.ms_opencv_dnn) else f"{x.ms_opencv_dnn:.1f}"
        sz = "--" if x.size_mb == 0 else f"{x.size_mb:.1f}"
        lines.append(f"{n} & {sz} & {x.ms_onnxruntime:.1f} & {cv} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "latency.tex").write_text("\n".join(lines))


def t_own():
    r = pd.read_csv(C.RESULTS / "own_results.csv")
    lines = [r"\begin{tabular}{llcc}", r"\toprule", r"Model & Setting & Acc & F1 \\", r"\midrule"]
    for _, x in r.iterrows():
        lines.append(f"{esc(x.method)} & {esc(x.setting)} & {x.acc:.2f} & {x.f1:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "own.tex").write_text("\n".join(lines))


if __name__ == "__main__":
    for f in [t_datasets, t_benchmark, t_cross, t_reject, t_latency, t_own]:
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("skip", f.__name__, e)
