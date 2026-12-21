#!/usr/bin/env bash
# Full pipeline. ~60-80 min on a 2-core laptop CPU, no GPU needed (features are cached, re-runs are fast).
set -eu
cd "$(dirname "$0")"
for d in data_raw/trashnet_imgs/dataset-resized data_raw/realwaste/RealWaste data_raw/garbage12; do
  test -d "$d" || { echo "Missing $d. Run bash tools/get_data.sh in a research copy first."; exit 1; }
done
if [ -f results/benchmark.csv ]; then
  echo "This run replaces results. Use a disposable copy and run bash run_all.sh --fresh"
  test "${1:-}" = --fresh || exit 1
  archive=$(mktemp -d ./previous.XXXXXXXX)
  mv results "$archive/"
  if test -d cache; then mv cache "$archive/"; fi
  mkdir -p results/figures
fi
python src/prepare_data.py          # manifest of all images (public + data/own)
python tools/find_duplicates.py     # perceptual-hash audit -> results/excluded.csv
python src/prepare_data.py          # manifest again, now without duplicates
python tools/dataset_stats.py       # measurable differences between datasets
python src/features.py              # handcrafted + 3 CNN embeddings (incremental cache)
python src/run_benchmark.py         # 14 methods x datasets, 5-fold CV  -> results/benchmark.csv
python src/cross_domain.py          # 3x3 cross-dataset matrix, leave-one-out, fingerprint, adaptation curve
python src/reject_option.py         # cost-aware MANUAL CHECK policy
python src/train_final.py                                              # demo model (all data)
python src/train_final.py "MobileNetV2 + LogReg" waste_classifier_fast.joblib  # fast demo model
python src/explain.py               # occlusion maps + latency
python src/make_figures.py          # all figures -> results/figures/
python src/make_tables.py           # LaTeX tables -> report/tables/
if command -v pdflatex >/dev/null && command -v pdftoppm >/dev/null; then python src/make_table_image.py; fi      # Table 2 / Table 3 as PNG + PDF (results/figures/table_*.png)
if [ -n "$(find data/own -name '*.jpg' -o -name '*.png' 2>/dev/null | head -1)" ]; then python src/evaluate_own.py; fi
echo "Results in results/. The submitted paper is a fixed snapshot."
