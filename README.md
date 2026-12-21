# From Lab to Landfill

**Can a classifier trained on product photos sort waste at a landfill?**

On four shared materials, a classifier trained on web images scored **97.19%** in cross-validation and **41.11%** on landfill photos. This project examines that gap and tests when a camera should ask an operator for help.

[Run the camera](#run-the-camera) · [Check the results](#check-the-results) · [Rebuild the benchmark](docs/experiments.md) · [Sources and credits](SOURCES.md)

![A metal container in the calibrated camera region. The left panel shows model scores and the right panel counts items.](docs/station.jpg)

*Practice stream using a RealWaste image. The prototype recommends a bin for one object at a time.*

## Check the results

From the project root, create a Python 3.12 environment. The metric audit runs without a GPU, camera, training images or model downloads.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas
python audit.py
```

On Windows, use `.venv\Scripts\activate` instead of the second command. The final line should read `PASS: 42 results, 5 folds each. No refit. Six-class demo excluded.`

### Within each dataset

Mean accuracy across five stratified folds. Each row uses the same classifier family with different inputs.

| SVM input | TrashNet | RealWaste | Garbage-12 |
|:--|--:|--:|--:|
| Handcrafted features | 80.64% | 80.96% | 82.66% |
| MobileNet V2 | 94.01% | 93.15% | **97.87%** |
| Three CNNs combined | **94.89%** | **93.60%** | 97.85% |

TrashNet covers four materials. The other sources also contain food. The [complete table](results/benchmark.csv) includes all 14 pipelines, macro precision, recall and F1.

### Across datasets

![Transfer accuracy for handcrafted features and three combined CNNs. Rows are training datasets and columns are test datasets.](docs/fig_cross_domain.png)

When we restrict the comparison to plastic, glass, paper and metal, training on two sources raises accuracy on the third. Even then, the best held-out result reaches only 77.80%. [Transfer results](results/cross_domain.csv)

## Run the camera

The default camera uses a **six-class logistic regression model**. It adds an *other* category. *Manual check* is a decision to defer an item to a person. The saved six-class validation score of 89.60% covers the classifier alone.

Install the demo packages and fetch the three pretrained networks with Git and Bash. The conversion runs locally. The trained classifier heads are in [models](models/).

```bash
python -m pip install -r requirements-demo.txt
bash tools/get_backbones.sh
python tests/test_demo.py
python src/live_demo.py --source samples/practice_video.mp4 --bg-first
```

The practice clip contains four items. The reference run counted one metal item, one glass item and two manual checks. To switch to a webcam, run `python src/live_demo.py`.

| Key | Action |
|:--|:--|
| **B** | Calibrate the empty region with the camera stationary. |
| **F** | Switch between three networks and MobileNet V2 while the region is empty. |
| **1–6** | Correct the current item. This stores its image and features locally. |
| **Q** | Close the camera window. |

Hold one object inside the box. Seven matching decisions lock a result. After 21 unstable frames the item goes to manual review. Remove it completely before showing the next object.

For a single image, try `python src/predict.py samples/Glass_10.jpg`. For the local web interface, run `python src/web_demo.py` and visit [the local board](http://127.0.0.1:8000/board). Use `--lan` only on a trusted private network. The board displays recent submissions without authentication.

## Explore the code

| Question | Start here |
|:--|:--|
| How are the labels mapped? | [Configuration](config.py) and [manifest](src/prepare_data.py) |
| How are likely duplicates removed? | [Image hashing](tools/find_duplicates.py) |
| Which features and classifiers were used? | [Feature extraction](src/features.py) and [model definitions](src/models.py) |
| How were the splits evaluated? | [Cross-validation](src/run_benchmark.py) and [transfer tests](src/cross_domain.py) |
| When does the operator intervene? | [Review costs](src/reject_option.py) and [camera logic](src/live_demo.py) |

## Credits

KBTU · Computer Vision project CV3 · Fall 2026

The project used Anthropic Claude and OpenAI ChatGPT for code and documentation assistance. [Sources and contributions](SOURCES.md) describes their use and credits the datasets, software and upstream models.
