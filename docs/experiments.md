# Experiment notes

[Back to the project](../README.md)

## What the audit checks

The original label mapping produced 12,464 images. Screening excluded 2,387 likely duplicates, including 2,358 matches between Garbage-12 and TrashNet. The final manifest contains 10,077 rows. We merged cardboard into paper and used the biological category as a proxy for food.

The [audit](../audit.py) reconstructs the five stratified folds using seed 42. It checks class labels and row indices, then calculates accuracy, macro precision, macro recall and macro F1 for every method. It compares these values and the recorded standard deviations with the saved results. It checks calculations without retraining.

Three removed TrashNet rows shifted the RealWaste indices in the original export. We aligned the offsets after comparing all label sequences, retaining the probabilities. Labels alone cannot confirm the identity of images within a class. The six-class experiment has a [summary](../results/demo_6bin_cv.csv) but no archived fold predictions.

## The cost of a wrong bin

![Confusion matrices for the combined CNN features and SVM, normalized by true class](fig_confusion_best.png)

On RealWaste, 43 plastic items went to metal and 39 metal items went to plastic. These two errors made up 82 of the 224 mistakes.

| Policy on 3,503 images | Manual checks | Wrong automatic decisions | Severe errors |
|:--|--:|--:|--:|
| Always choose a bin | 0 | 224 | 7 |
| Expected loss, review cost 0.25 | 406 | 79 | 0 |
| Confidence threshold at equal workload | 406 | 74 | 0 |

The cost matrix assigns three units to glass in paper or food in recycling. For a prediction split between 90% paper and 10% glass, the expected cost of paper is 0.30. Review costs 0.25, so the software defers the item. These are assumed costs. A confidence cutoff made five fewer errors at the same workload on this dataset. [Policy comparison](../results/reject_summary.csv)

## Rebuild the research results

Use a separate checkout with a Python 3.12 virtual environment. The scripts require Bash, Git, unzip, internet access and disk space for several datasets. Optional table rendering also uses pdflatex and pdftoppm.

```bash
python -m pip install -r requirements.txt
bash tools/get_data.sh
bash run_all.sh --fresh
```

The script moves the previous results and cache into a separate directory. It builds a five-class model. The six-class training extension in [train_demo_with_other.py](../tools/train_demo_with_other.py) uses additional categories and a TrashBox subset under `data_raw/trashbox_sub`. The exact original list of extra images was unavailable. Source repositories can change over time.

The reference checks used the original converted CNN files. If you already have the course package, copy its three ONNX files into `models/` instead of downloading the backbones. The repository excludes raw training collections and personal correction images.
