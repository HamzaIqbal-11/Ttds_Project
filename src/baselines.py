"""Baseline estimators.

Kept in its own module rather than inside train.py on purpose: a class pickled
from a script run as `python src/train.py` is recorded under `__main__`, and the
bundle then fails to load anywhere else — including in the dashboard. Importing
it from a named module gives the pickle a stable path.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score


class DiscountRuleClassifier(BaseEstimator, ClassifierMixin):
    """Flag a line when its discount exceeds a threshold picked on training data.

    This is the honest incumbent: before any model exists, the obvious policy is
    "review anything discounted above X". Including it stops the project from
    claiming credit for beating a straw man, and it is the first thing a
    sceptical reviewer will reach for. The threshold is a fitted parameter,
    chosen on train only, exactly like any other.
    """

    def __init__(self, column="Discount",
                 grid=(0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)):
        self.column = column
        self.grid = grid

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        scores = {t: f1_score(y, self._flag(X, t), zero_division=0) for t in self.grid}
        self.threshold_ = max(scores, key=scores.get)
        self.train_f1_ = scores[self.threshold_]
        return self

    def _flag(self, X, threshold):
        # NaN > t is False, so a line with an unknown discount is left unflagged
        # rather than guessed at. The model pipelines handle missing values
        # properly; this baseline is deliberately crude.
        return (X[self.column].to_numpy(dtype="float64") > threshold).astype(int)

    def predict_proba(self, X):
        flag = self._flag(X, self.threshold_).astype("float64")
        return np.column_stack([1.0 - flag, flag])

    def predict(self, X):
        return self._flag(X, self.threshold_)
