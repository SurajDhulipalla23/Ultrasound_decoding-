"""The published linear decoder: PCA to compress each trial, then LDA to pick a direction.

The original real-time code uses plain PCA + LDA for eight-target sessions and
class-wise PCA + LDA for two-target sessions, keeping 95% of the variance. Its
class-wise PCA ships as compiled MATLAB, so the version here is rebuilt from the
method's description (Das and Nenadic, 2009) and is not guaranteed to match it
number for number.
"""

from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from ..data.labels import join_grid, split_grid


def _pca_basis(x_centred: np.ndarray, variance_to_keep: float) -> np.ndarray:
    """Principal axes `(d, r)` via the small `n x n` Gram matrix (n trials << d voxels)."""
    gram = x_centred @ x_centred.T
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals, evecs = np.clip(evals[order], 0, None), evecs[:, order]
    total = evals.sum()
    if total <= 0:
        return np.zeros((x_centred.shape[1], 0), dtype=x_centred.dtype)
    keep = int(np.searchsorted(np.cumsum(evals) / total, variance_to_keep - 1e-12) + 1)
    keep = min(keep, int((evals > 1e-10 * evals[0]).sum()))
    return (x_centred.T @ evecs[:, :keep]) / np.sqrt(evals[:keep])


def isometric_coordinates(x: np.ndarray) -> np.ndarray:
    """Rewrite `n` trials of `d` voxels as `n` trials of at most `n` numbers, exactly.

    The rows keep all their inner products, and PCA, class-wise PCA and LDA only
    ever use inner products between trials, so a decoder fitted and tested on
    the result predicts what it would on the voxels. With a few hundred trials
    and tens of thousands of voxels this makes trial-by-trial retraining about a
    hundred times cheaper. No labels are involved.
    """
    x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
    evals, evecs = np.linalg.eigh(x @ x.T)
    keep = evals > 1e-12 * max(float(evals[-1]), 0.0)
    return evecs[:, keep] * np.sqrt(evals[keep])


class PCALDA:
    """PCA followed by LDA on flattened trials. Labels can be any integers."""

    def __init__(self, variance_to_keep: float = 0.95, classwise: bool = False):
        self.variance_to_keep = variance_to_keep
        self.classwise = classwise

    def fit(self, x: np.ndarray, y: np.ndarray) -> PCALDA:
        x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.constant_ = self.classes_[0] if len(self.classes_) == 1 else None
        if self.constant_ is not None:
            return self
        self.mean_ = x.mean(axis=0)
        if self.classwise:
            self._fit_classwise(x, y)
        else:
            self.basis_ = _pca_basis(x - self.mean_, self.variance_to_keep)
            self.lda_ = LinearDiscriminantAnalysis().fit((x - self.mean_) @ self.basis_, y)
        return self

    def _fit_classwise(self, x: np.ndarray, y: np.ndarray) -> None:
        """One subspace per class: that class's principal axes plus the between-class axes."""
        means = np.stack([x[y == c].mean(axis=0) for c in self.classes_])
        between = (means - self.mean_).T
        self.subspaces_, self.ldas_ = [], []
        for c in self.classes_:
            xc = x[y == c]
            axes = _pca_basis(xc - xc.mean(axis=0), self.variance_to_keep)
            basis, _ = np.linalg.qr(np.concatenate([axes, between], axis=1))
            self.subspaces_.append(basis)
            self.ldas_.append(LinearDiscriminantAnalysis().fit((x - self.mean_) @ basis, y))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64).reshape(len(x), -1)
        if self.constant_ is not None:
            return np.ones((len(x), 1))
        if not self.classwise:
            return self.lda_.predict_proba((x - self.mean_) @ self.basis_)
        # Each class is scored in its own subspace; rows are renormalised afterwards.
        scores = np.stack(
            [
                lda.predict_proba((x - self.mean_) @ basis)[:, i]
                for i, (basis, lda) in enumerate(zip(self.subspaces_, self.ldas_, strict=True))
            ],
            axis=1,
        )
        return scores / np.clip(scores.sum(axis=1, keepdims=True), 1e-12, None)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(x), axis=1)]

    def voxel_weights(self) -> np.ndarray:
        """Discriminant direction(s) mapped back to voxel space, `(n_directions, d)`."""
        if self.constant_ is not None or self.classwise:
            raise ValueError("voxel weights need a fitted plain PCA + LDA model")
        return self.lda_.coef_ @ self.basis_.T


class DirectionDecoder:
    """Linear decoder over raw target labels.

    Two targets: one classifier. Eight targets: one classifier for the horizontal
    component and one for the vertical, combined into a grid position.
    """

    def __init__(
        self, n_targets: int, variance_to_keep: float = 0.95, classwise: bool | str = False
    ):
        if n_targets not in (2, 8):
            raise ValueError(f"unsupported number of targets: {n_targets}")
        self.n_targets = n_targets
        if classwise == "paper":  # class-wise PCA for two targets, plain PCA for eight
            classwise = n_targets == 2
        self.kwargs = {"variance_to_keep": variance_to_keep, "classwise": classwise}

    def fit(self, x: np.ndarray, y: np.ndarray) -> DirectionDecoder:
        if self.n_targets == 2:
            self.models_ = [PCALDA(**self.kwargs).fit(x, y)]
        else:
            horz, vert = split_grid(y)
            self.models_ = [PCALDA(**self.kwargs).fit(x, horz), PCALDA(**self.kwargs).fit(x, vert)]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.n_targets == 2:
            return self.models_[0].predict(x)
        return join_grid(self.models_[0].predict(x), self.models_[1].predict(x))
