"""Classifiers: anything with scikit-learn's fit / predict interface.

To add one, add an entry to CLASSIFIERS.
"""

from sklearn.ensemble import RandomForestClassifier

# name -> builder returning a fresh, unfitted model
CLASSIFIERS = {
    "rf": lambda: RandomForestClassifier(n_estimators=500, random_state=0, n_jobs=-1),
}
