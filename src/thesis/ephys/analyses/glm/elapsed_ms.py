"""Paired test of independent 1 ms weights since the most recent flash.

Use the original model's quality-passing units, exclusions, whole-trial folds,
and per-fold ridge penalties. Each unit is one paired observation. As in fit,
the null is the training mean and only first-flash-aligned rows through response
entry enter the comparison. No lag pooling, smoothing or fitted time constant.
After 300 ms the added term is zero until the next flash. Later rows still
contribute to the fit and scores.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import PoissonRegressor

from thesis.ephys.analyses.glm import dmat, fit


def lag_design(lags: np.ndarray, train: np.ndarray) -> csr_matrix:
    """Scale binary columns on the fit rows. The intercept absorbs centering.

    A lag absent from training has no estimable weight. Leave its column zero
    on every row, including held-out rows. The -1 sentinel means inactive.
    """
    rows = np.flatnonzero(lags >= 0)
    columns = lags[rows]
    counts = np.bincount(columns[train[rows]], minlength=lags.max() + 1)
    probability = counts / train.sum()
    scale = np.sqrt(probability * (1 - probability))
    keep = scale[columns] > 0
    return csr_matrix(
        (1 / scale[columns[keep]], (rows[keep], columns[keep])),
        shape=(lags.size, counts.size),
    )


def predict_unit(prepared, trials, common, spike_times, folds, *, cutoff_ms=300):
    """Return out-of-fold predictions on valid rows and per-fold scores.

    Pass the original standardized common design on the full trial grid
    (without history) and the corresponding unit's saved fold records.
    """
    alignments = prepared["alignments"]
    centers = prepared["relative_centers"]
    valid = dmat._valid_bin_mask(prepared)
    lags = dmat.elapsed_flash_ms(
        alignments[:, None] + centers, trials, cutoff_ms=cutoff_ms
    ).ravel()[valid]
    counts = fit.build_unit_counts(alignments, spike_times)[valid]
    history = dmat.build_unit_history(alignments, spike_times)[valid]
    task = csr_matrix(common[valid], dtype=float)
    prediction = np.empty_like(counts, dtype=float)
    scores = []
    partitions = fit.cross_validation_partitions(len(trials), len(centers), valid)
    for part, ref in zip(partitions, folds, strict=True):
        train, test = part["fit"][valid], part["test"][valid]
        if counts[test].sum() != ref["test"]["observed_spikes"]:
            raise ValueError("Held-out spike count differs from the original fold.")
        history_z, _, _ = dmat.training_zscore(history.astype(float), train)
        design = hstack((task, history_z, lag_design(lags, train)), format="csr")
        model = fit.fit_poisson_at_alpha(
            design[train],
            counts[train],
            ref["alpha"],
            warm_model=PoissonRegressor(tol=1e-9, max_iter=500),
        )
        prediction[test] = model.predict(design[test])
        scores.append(
            fit.poisson_metrics(counts[test], prediction[test], counts[train].mean())
        )
    return prediction, scores
