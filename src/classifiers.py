"""Classifiers: anything with scikit-learn's fit / predict interface.

To add one, add an entry to CLASSIFIERS.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ball_dictionary import look_up, make_story
from make_datasets import CLASSES, HOMOLOGY_CLASSES

UNKNOWN = -1  # answer of the rules below when nothing fits


class BettiRule(ClassifierMixin, BaseEstimator):
    """Homology without training: reads the Betti numbers from the first 3 features."""

    def fit(self, X, y):
        self.classes_ = np.arange(len(HOMOLOGY_CLASSES))
        return self

    def predict(self, X):
        known = {tuple(betti): label for label, betti in enumerate(HOMOLOGY_CLASSES.tolist())}
        return np.array([known.get(tuple(row[:3].astype(int).tolist()), UNKNOWN) for row in X])


class ShapeDictionary(ClassifierMixin, BaseEstimator):
    """Shape without training: looks up the story from the features of --method story."""

    def fit(self, X, y):
        self.classes_ = np.arange(len(CLASSES))
        return self

    def predict(self, X):
        labels = []
        for row in X:
            bettis = [b for b in row[:-1].reshape(-1, 3) if b.any()]
            name = look_up(make_story(bettis), row[-1])
            labels.append(CLASSES.index(name) if name in CLASSES else UNKNOWN)
        return np.array(labels)


# name -> builder returning a fresh, unfitted model
CLASSIFIERS = {
    "rf": lambda: RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1),
    "extra": lambda: ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=-1),
    "svm": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", kernel="rbf")),
    "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10)),
}

# Rules that ignore the training clouds. Not in CLASSIFIERS, because each works with only one method and task.
RULES = {
    "betti_rule": BettiRule,
    "dictionary": ShapeDictionary,
}

# name -> the only (--method, --task) it works with
NO_TRAINING = {
    "betti_rule": ("betti", "homology"),
    "dictionary": ("story", "shape"),
}
