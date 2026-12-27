"""Classifiers: anything with scikit-learn's fit / predict interface.

To add one, add an entry to CLASSIFIERS.
"""

from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# name -> builder returning a fresh, unfitted model
CLASSIFIERS = {
    "rf": lambda: RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1),
    "extra": lambda: ExtraTreesClassifier(n_estimators=500, random_state=0, n_jobs=-1),
    "svm": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", kernel="rbf")),
    "knn": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10)),
}
