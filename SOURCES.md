# Sources and attribution

## Data and models

- TrashNet, Gary Thung and Mindy Yang. https://github.com/garythung/trashnet
- RealWaste, Single et al. https://github.com/sam-single/realwaste and https://archive.ics.uci.edu/dataset/908/realwaste . The six sample photos, practice stream and annotated screenshot use RealWaste images under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The stream resizes and places images on a simulated surface. The screenshot adds predicted scores and counts.
- Garbage Classification (12 classes). https://www.kaggle.com/datasets/mostafaabla/garbage-classification . The download script references a mirror at https://github.com/arshpreet-nar/7TH-SEMESTER-PROJECT-
- TrashBox, extra demo categories only. https://github.com/nikhilvenkatkumsetty/TrashBox
- ImageNet pretrained MobileNet weights. https://github.com/shicai/MobileNet-Caffe
- SqueezeNet weights. https://github.com/forresti/SqueezeNet
- The original providers retain rights to images, software and weights. Check their terms before public redistribution.

## Python software

OpenCV https://opencv.org/  
ONNX Runtime https://onnxruntime.ai/  
NumPy https://numpy.org/  
pandas https://pandas.pydata.org/  
scikit-image https://scikit-image.org/  
scikit-learn https://scikit-learn.org/  
Matplotlib https://matplotlib.org/  
joblib https://joblib.readthedocs.io/

## AI assistance

Anthropic Claude assisted with the original Python implementation, experiments and draft documentation. OpenAI ChatGPT (Codex) assisted with the benchmark consistency audit, camera state handling, regression tests and repository documentation. The stored benchmark was checked against out-of-fold predictions. The full training pipeline was not rerun during this review.
