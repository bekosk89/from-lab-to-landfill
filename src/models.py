"""Model zoo: every method = (feature set, sklearn pipeline)."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from sklearn.base import BaseEstimator, TransformerMixin

SEED = 42
FUSION = ("squeezenet", "mobilenet_v1", "mobilenet_v2")


class SafePCA(TransformerMixin, BaseEstimator):
    """PCA that shrinks n_components when there are fewer samples (small own-photo sets)."""

    def __init__(self, n_components=150, random_state=None):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X, y=None):
        k = min(self.n_components, X.shape[0] - 1, X.shape[1])
        self.pca_ = PCA(k, random_state=self.random_state).fit(X)
        return self

    def transform(self, X):
        return self.pca_.transform(X)


def _hc(clf, pca=150):
    return make_pipeline(StandardScaler(), SafePCA(pca, random_state=SEED), clf)


def _deep(clf):
    return make_pipeline(Normalizer(), StandardScaler(), clf)


# name -> (feature names, family, factory)
METHODS = {
    # ---- classic computer vision: handcrafted OpenCV features + ML
    "HC + GaussianNB":     (("handcrafted",), "Handcrafted", lambda: _hc(GaussianNB())),
    "HC + KNN":            (("handcrafted",), "Handcrafted", lambda: _hc(KNeighborsClassifier(7, weights="distance"))),
    "HC + Decision Tree":  (("handcrafted",), "Handcrafted", lambda: DecisionTreeClassifier(max_depth=20, class_weight="balanced", random_state=SEED)),
    "HC + AdaBoost":       (("handcrafted",), "Handcrafted", lambda: _hc(AdaBoostClassifier(n_estimators=200, learning_rate=0.5, random_state=SEED))),
    "HC + Random Forest":  (("handcrafted",), "Handcrafted", lambda: RandomForestClassifier(400, class_weight="balanced_subsample", n_jobs=2, random_state=SEED)),
    "HC + SVM (RBF)":      (("handcrafted",), "Handcrafted", lambda: _hc(SVC(C=10, gamma="scale", class_weight="balanced", probability=True, random_state=SEED))),
    # ---- transfer learning: frozen ImageNet CNN + trained head
    "SqueezeNet + LogReg":   (("squeezenet",), "CNN transfer", lambda: _deep(LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))),
    "MobileNetV1 + LogReg":  (("mobilenet_v1",), "CNN transfer", lambda: _deep(LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))),
    "MobileNetV2 + KNN":     (("mobilenet_v2",), "CNN transfer", lambda: _deep(KNeighborsClassifier(7, weights="distance"))),
    "MobileNetV2 + LogReg":  (("mobilenet_v2",), "CNN transfer", lambda: _deep(LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))),
    "MobileNetV2 + SVM":     (("mobilenet_v2",), "CNN transfer", lambda: _deep(SVC(C=5, gamma="scale", class_weight="balanced", probability=True, random_state=SEED))),
    "MobileNetV2 + MLP":     (("mobilenet_v2",), "CNN transfer", lambda: _deep(MLPClassifier((512,), alpha=1e-3, early_stopping=True, max_iter=300, random_state=SEED))),
    "Fusion (3 CNNs) + LogReg": (FUSION, "CNN transfer", lambda: _deep(LogisticRegression(C=0.3, max_iter=4000, class_weight="balanced"))),
    "Fusion (3 CNNs) + SVM":    (FUSION, "CNN transfer", lambda: _deep(SVC(C=5, gamma="scale", class_weight="balanced", probability=True, random_state=SEED))),
}


def no_proba(factory):
    """Same model without SVC's internal Platt scaling (5x faster) for when only predict() is needed."""
    def make():
        clf = factory()
        try:
            clf.set_params(**{f"{clf.steps[-1][0]}__probability": False})
        except (ValueError, AttributeError):
            pass
        return clf
    return make


def feature_matrix(names, cache_loader):
    return np.hstack([cache_loader(n) for n in names])
