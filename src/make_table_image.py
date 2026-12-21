"""Results table in the classic 'methods x datasets' format
(Accuracy / Precision / Recall / F1 per dataset), as LaTeX + PNG + PDF + CSV.

    python src/make_table_image.py
-> report/tables/results_compact.tex   7 rows: 6 classic ML methods + best CNN (like the reference table)
   report/tables/results_full.tex      all 14 methods
   results/figures/table_compact.png / .pdf, table_full.png / .pdf  (for slides)
   results/results_table.csv
"""
import shutil
import subprocess
import sys
import tempfile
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

DS = ["trashnet", "realwaste", "garbage12", "own"]
COMPACT = [("SVM", "HC + SVM (RBF)"), ("GaussianNB", "HC + GaussianNB"), ("AdaBoost", "HC + AdaBoost"),
           ("Decision Tree", "HC + Decision Tree"), ("KNN", "HC + KNN"), ("RandomForest", "HC + Random Forest"),
           ("CNN fusion + SVM", "Fusion (3 CNNs) + SVM"),
           ("DeiT (distilled ViT) + SVM", "DeiT-S distilled + SVM"),
           ("CLIP zero-shot", "CLIP ViT-B/32 zero-shot")]


def esc(s):
    return s.replace("&", r"\&").replace("_", r"\_")


def tabular(bm, rows, dss):
    meta = bm.groupby("dataset").agg(n=("n", "first"), k=("n_classes", "first"))
    best = {(d, m): bm[(bm.dataset == d) & bm.method.isin([r[1] for r in rows])][m].max()
            for d in dss for m in ["acc", "prec", "rec", "f1"]}
    L = [r"\begin{tabular}{l" + "cccc" * len(dss) + "}", r"\toprule"]
    heads = []
    for i, d in enumerate(dss):
        name = C.DATASET_NICE[d]
        sep = "|" if i < len(dss) - 1 else ""
        heads.append(rf"\multicolumn{{4}}{{c{sep}}}{{\textbf{{Dataset {i + 1}: {esc(name)}}}}}")
    L.append(r"\multicolumn{1}{l|}{\textbf{Method}} & " + " & ".join(heads) + r" \\")
    sub = []
    for i, d in enumerate(dss):
        sep = "|" if i < len(dss) - 1 else ""
        sub.append(rf"\multicolumn{{4}}{{c{sep}}}{{({int(meta.k[d])} classes, size - {int(meta.n[d]):,})}}")
    L.append(r"\multicolumn{1}{l|}{} & " + " & ".join(sub) + r" \\")
    L.append(r"\midrule")
    grp = []
    for i in range(len(dss)):
        last = r"\multicolumn{1}{c|}{\textbf{F1}}" if i < len(dss) - 1 else r"\textbf{F1}"
        grp.append(r"\textbf{Accuracy} & \textbf{Precision} & \textbf{Recall} & " + last)
    L.append(r"\multicolumn{1}{l|}{} & " + " & ".join(grp) + r" \\")
    L.append(r"\midrule")
    prev = None
    for label, m in rows:
        fam = "HC" if m.startswith("HC") else ("T" if m.startswith(("DeiT", "CLIP")) else "CNN")
        if prev and fam != prev:
            L.append(r"\midrule")
        prev = fam
        cells = []
        for d in dss:
            r = bm[(bm.dataset == d) & (bm.method == m)].iloc[0]
            for k in ["acc", "prec", "rec", "f1"]:
                v = f"{r[k]:.2f}"
                cells.append(rf"\textbf{{{v}}}" if v == f"{best[(d, k)]:.2f}" else v)
        L.append(esc(label) + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(L)


def render(tab, caption, stem):
    doc = (r"\documentclass[border=10pt]{standalone}\usepackage{booktabs}"
           r"\newsavebox\tb\begin{document}\sbox\tb{" + tab + r"}"
           r"\begin{minipage}{\wd\tb}\usebox\tb\par\vspace{12pt}\large " + caption + r"\end{minipage}\end{document}")
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "t.tex").write_text(doc)
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "t.tex"], cwd=td, check=True,
                       stdout=subprocess.DEVNULL)
        subprocess.run(["pdftoppm", "-r", "220", "-png", "-singlefile", "t.pdf", "t"], cwd=td, check=True)
        shutil.copy(Path(td) / "t.png", C.FIGS / f"{stem}.png")
        shutil.copy(Path(td) / "t.pdf", C.FIGS / f"{stem}.pdf")


def main():
    bm = load_benchmark()
    dss = [d for d in DS if d in set(bm.dataset)]
    out = C.ROOT / "report" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    full_rows = [(m, m) for m in dict.fromkeys(bm.method)]
    COMPACT_ = [r for r in COMPACT if r[1] in set(bm.method)]  # transformer rows only once computed
    for stem, rows, cap in [
        ("compact", COMPACT_, r"\textbf{Table 2}: Comparison of classical machine-learning algorithms on handcrafted "
                             r"OpenCV features and a CNN-feature model across three waste datasets using Accuracy, "
                             r"Precision, Recall and F1 Score (macro, stratified 5-fold CV)."),
        ("full", full_rows, r"\textbf{Table 3}: All 14 methods (HC = handcrafted OpenCV features; CNN rows use "
                            r"frozen ImageNet backbones) on the three datasets; macro metrics, stratified 5-fold CV."),
    ]:
        tab = tabular(bm, rows, dss)
        (out / f"results_{stem}.tex").write_text(tab)
        render(tab.replace(r"\toprule", r"\toprule[1.2pt]").replace(r"\bottomrule", r"\bottomrule[1.2pt]"),
               cap, f"table_{stem}")
    flat = bm[bm.dataset.isin(dss)].pivot_table(index="method", columns="dataset",
                                                values=["acc", "prec", "rec", "f1"])
    flat.round(3).to_csv(C.RESULTS / "results_table.csv")
    print("ok:", ", ".join(dss))


if __name__ == "__main__":
    main()
