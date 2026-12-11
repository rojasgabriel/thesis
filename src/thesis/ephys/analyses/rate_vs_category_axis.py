"""Does V1 signal stimulus category through the same graded rate axis?

Question: V1 population activity allows decoding both stimulus category (low vs.
high flash rate; `category_decoding.py`) and continuous stimulus rate
(`rate_decoding.py`). Does V1 signal stimulus category through the same graded
rate axis that the ridge rate decoder reads out, or through a different
population activity pattern?

Comparison (paired within each mouse and balanced resample):

- Panel a (observation): held-out ridge rate decoding after choice balancing
  and fold-local choice residualization, plotted as decoded vs. true stimulus
  strength (`trials.stimulus_strength`: 0 at 12 Hz, -1/+1 at 4/20 Hz), against
  a choice-preserving label shuffle.
- Panel b (primary evidence — cross-decoding): apply the held-out ridge rate
  decoder to test trials and score how well its continuous prediction separates
  low- from high-rate category (AUC), paired against a nested-CV L2 logistic
  category decoder trained and tested on the exact same trials, folds, units,
  and preprocessing. Both axes are estimates, so uncertainty (SD across
  balanced resamples) is shown in both directions.
- Panel c (weight-vector geometry): cosine similarity between the rate and
  category decoder weight vectors (in standardized, choice-residualized unit
  space, per within-half SD of each unit), evaluated across disjoint stratified halves of each balanced resample
  so shared trial noise cannot inflate the alignment. Compared pairwise against
  two same-variable split-half ceilings (rate vs. rate, category vs. category)
  and a choice-preserving label-shuffle null (one decoder refit on shuffled
  labels).

Caveat: when neurons are correlated, two decoders can make similar predictions
with different weights, and regularization strength shifts the weights; treat
cross-decoding (panel b) as the primary evidence and weight-vector cosine
(panel c) as supporting geometric evidence interpreted relative to the
split-half ceiling.

Sessions: `behavior.trials.SESSIONS` (`GRB006`, `GRB064`, `GRB061`, `GRB068`;
one recorded session per mouse).

Units: by default all single units and multi-units passing `unit_criteria_id=1`
(not noise, no stability filter, matching `category_decoding.py` and
`rate_decoding.py`); `--units sua`: stable single units (`unit_criteria_id=1`,
`stability_param_id=0`; outputs suffixed `_sua`).

Trials, window, and exclusions: eligible completed non-boundary trials with a
left (-1) or right (+1) response and at least one measured flash. Features are
each unit's mean firing rate from `WINDOW_START_S` (0 s) to `WINDOW_STOP_S`
(1 s) after the first measured flash. No pre-flash baseline is subtracted.
The window can extend past withdrawal. Residualization uses the known choice
on held-out trials and only removes additive mean differences by choice.

Choice control: because category and choice are correlated (and continuous rate
remains correlated with choice even within category × choice-balanced subsets),
every resample first balances the four category × choice cells
(`_decoding.balanced_indices`), and every training fold (both outer and inner
CV folds, and each split half) independently removes each unit's training-fold
choice-group mean before z-scoring (`StandardScaler`), applying those training
parameters to the held-out fold.

Cross-validation and regularization: `CV_FOLDS` = 5 outer folds stratified by
the four category × choice cells, with nested inner CV inside every training
fold selecting ridge `alpha` (minimizing inner-CV MSE over `RIDGE_ALPHAS`) and
logistic `C` (minimizing inner-CV log-loss over `LOGISTIC_CS`). Because
selected regularization can vary across outer folds, AUC is computed within
each held-out fold and averaged across folds (pooled out-of-fold AUC is also
recorded in the results JSON). Shuffle percentiles describe the spread of a
single balanced draw under label permutation. Resample percentiles describe
sensitivity to trial selection and fold assignment within the recorded session.

Null: `N_SHUFFLES` choice-preserving permutations of the stimulus `(rate,
category)` pair within each choice level (-1 and +1). For cosine similarity,
the rate decoder keeps real labels on one half while the category decoder is
refit on choice-preserving shuffled labels on the disjoint half.

Sampling unit: the mouse (n = 4) for cross-animal summaries; the trial within
each session (mean and SD across `N_RESAMPLES` balanced resamples).

Writes `figures/rate_vs_category_axis/rate_vs_category_axis[_sua].svg` and
`results/rate_vs_category_axis/rate_vs_category_axis[_sua].json`.

    THESIS_CACHE_DIR=figures/cache uv run python -m \\
        thesis.ephys.analyses.rate_vs_category_axis
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses._decoding import (
    add_units_argument,
    balanced_indices,
    load_decoding_data,
)
from thesis.ephys.trials import check_strength_axis, stimulus_strength
from thesis.plotting import (
    CONCEPT_COLORS,
    FIGURE_STYLE,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    label_panels,
    mouse_marker,
    mouse_points,
    save_figure,
)

OUT = Path("results/rate_vs_category_axis")
WINDOW_START_S = 0.0
WINDOW_STOP_S = 1.0
CV_FOLDS = 5
N_RESAMPLES = 50
N_SHUFFLES = 100
SEED = 0
RIDGE_ALPHAS = np.logspace(-4, 6, 21)
LOGISTIC_CS = np.logspace(-4, 4, 17)


def fit_choice_means(features: np.ndarray, choice: np.ndarray) -> dict[int, np.ndarray]:
    """Return each choice level's training-fold mean firing rate per unit."""
    fallback = features.mean(axis=0)
    return {
        level: (
            features[choice == level].mean(axis=0)
            if np.any(choice == level)
            else fallback
        )
        for level in (-1, 1)
    }


def subtract_choice_means(
    features: np.ndarray, choice: np.ndarray, choice_means: dict[int, np.ndarray]
) -> np.ndarray:
    """Subtract training-fold choice means from `features` without mutating it."""
    residual = features.astype(float, copy=True)
    for level, mean in choice_means.items():
        mask = choice == level
        if np.any(mask):
            residual[mask] -= mean
    return residual


def prepare_fold(
    x_train: np.ndarray,
    choice_train: np.ndarray,
    x_test: np.ndarray | None = None,
    choice_test: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fold-local choice residualization followed by training-fold z-scoring."""
    choice_means = fit_choice_means(x_train, choice_train)
    train_res = subtract_choice_means(x_train, choice_train, choice_means)
    scaler = StandardScaler().fit(train_res)
    train_scaled = scaler.transform(train_res)
    if x_test is None or choice_test is None:
        return train_scaled, None
    test_res = subtract_choice_means(x_test, choice_test, choice_means)
    return train_scaled, scaler.transform(test_res)


def _cell_labels(category: np.ndarray, choice: np.ndarray) -> np.ndarray:
    """Encode the four category x choice cells as integers 0..3."""
    return 2 * category.astype(int) + (choice == 1).astype(int)


def _inner_folds(
    features: np.ndarray,
    choice: np.ndarray,
    cells: np.ndarray,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute residualized, z-scored inner CV splits for one training set."""
    min_cell = int(np.bincount(cells, minlength=4).min())
    n_splits = min(CV_FOLDS, min_cell)
    if n_splits < 2:
        raise ValueError(
            f"Too few trials in a category x choice cell for inner CV (min={min_cell})"
        )
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for inner_train, inner_val in splitter.split(features, cells):
        x_tr, x_va = prepare_fold(
            features[inner_train],
            choice[inner_train],
            features[inner_val],
            choice[inner_val],
        )
        assert x_va is not None
        folds.append((inner_train, inner_val, x_tr, x_va))
    return folds


def select_ridge_alpha(
    inner_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    rate_hz: np.ndarray,
    alphas: np.ndarray = RIDGE_ALPHAS,
) -> float:
    """Select the ridge penalty minimizing pooled inner-CV MSE via SVD."""
    svds = []
    for inner_train, inner_val, x_tr, x_va in inner_folds:
        y_tr = rate_hz[inner_train]
        y_va = rate_hz[inner_val]
        y_mean = float(y_tr.mean())
        u, singular_values, vt = np.linalg.svd(x_tr, full_matrices=False)
        uty = u.T @ (y_tr - y_mean)
        svds.append((x_va, y_va, y_mean, singular_values, vt, uty))
    best_alpha = float(alphas[0])
    best_sse = np.inf
    for alpha in alphas:
        sse = 0.0
        for x_va, y_va, y_mean, singular_values, vt, uty in svds:
            weights = vt.T @ (
                (singular_values / (singular_values * singular_values + alpha)) * uty
            )
            sse += float(np.sum((y_va - (y_mean + x_va @ weights)) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_alpha = float(alpha)
    return best_alpha


def select_logistic_c(
    inner_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    category: np.ndarray,
    cs: np.ndarray = LOGISTIC_CS,
) -> float:
    """Select L2 logistic C minimizing pooled inner-CV log-loss."""
    models = [
        LogisticRegression(
            C=float(cs[0]), solver="lbfgs", max_iter=500, warm_start=True
        )
        for _ in inner_folds
    ]
    best_c = float(cs[0])
    best_loss = np.inf
    for c_value in cs:
        total_loss = 0.0
        for model, (inner_train, inner_val, x_tr, x_va) in zip(
            models, inner_folds, strict=True
        ):
            model.set_params(C=float(c_value))
            model.fit(x_tr, category[inner_train])
            probs = model.predict_proba(x_va)[:, 1]
            total_loss += log_loss(category[inner_val], probs, labels=[0, 1]) * len(
                inner_val
            )
        if total_loss < best_loss:
            best_loss = total_loss
            best_c = float(c_value)
    return best_c


def fit_nested_decoders(
    x_train: np.ndarray,
    rate_train: np.ndarray,
    category_train: np.ndarray,
    choice_train: np.ndarray,
    *,
    seed: int,
    fit_rate: bool = True,
    fit_category: bool = True,
    alphas: np.ndarray = RIDGE_ALPHAS,
    cs: np.ndarray = LOGISTIC_CS,
) -> dict:
    """Fit choice-residualized, z-scored nested-CV rate and/or category decoders."""
    cells = _cell_labels(category_train, choice_train)
    inner = _inner_folds(x_train, choice_train, cells, seed)
    choice_means = fit_choice_means(x_train, choice_train)
    train_res = subtract_choice_means(x_train, choice_train, choice_means)
    scaler = StandardScaler().fit(train_res)
    x_scaled = scaler.transform(train_res)

    fitted: dict = {"choice_means": choice_means, "scaler": scaler}
    if fit_rate:
        alpha = select_ridge_alpha(inner, rate_train, alphas)
        fitted["alpha"] = alpha
        fitted["rate_model"] = Ridge(alpha=alpha).fit(x_scaled, rate_train)
    if fit_category:
        c_value = select_logistic_c(inner, category_train, cs)
        fitted["c"] = c_value
        fitted["category_model"] = LogisticRegression(
            C=c_value, solver="lbfgs", max_iter=500
        ).fit(x_scaled, category_train)
    return fitted


def transform_with_fitted(
    x_test: np.ndarray, choice_test: np.ndarray, fitted: dict
) -> np.ndarray:
    """Apply training-fold choice residualization and z-scoring to test trials."""
    test_res = subtract_choice_means(x_test, choice_test, fitted["choice_means"])
    return fitted["scaler"].transform(test_res)


def cosine_similarity(u: np.ndarray, v: np.ndarray) -> float:
    """Return the cosine similarity of two weight vectors."""
    u = np.asarray(u, dtype=float).ravel()
    v = np.asarray(v, dtype=float).ravel()
    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.dot(u, v) / denom) if denom > 0 else float("nan")


def shuffle_within_choice(
    rate_hz: np.ndarray,
    category: np.ndarray,
    choice: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Permute (rate, category) pairs jointly inside each choice level."""
    rate_out = rate_hz.copy()
    category_out = category.copy()
    for level in (-1, 1):
        indices = np.flatnonzero(choice == level)
        perm = rng.permutation(indices)
        rate_out[indices] = rate_hz[perm]
        category_out[indices] = category[perm]
    return rate_out, category_out


def _within_category_spearman(
    rate_hz: np.ndarray, predicted_hz: np.ndarray, category: np.ndarray, level: int
) -> float:
    mask = category == level
    if np.unique(rate_hz[mask]).size < 2 or np.unique(predicted_hz[mask]).size < 2:
        return float("nan")
    return float(spearmanr(rate_hz[mask], predicted_hz[mask]).statistic)


def _evaluate_resample(
    features: np.ndarray,
    rate_hz: np.ndarray,
    category: np.ndarray,
    choice: np.ndarray,
    *,
    seed: int,
    alphas: np.ndarray = RIDGE_ALPHAS,
    cs: np.ndarray = LOGISTIC_CS,
) -> dict:
    """Run paired 5-fold outer CV on one balanced resample."""
    cells = _cell_labels(category, choice)
    outer = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    oof_rate = np.empty(len(category), dtype=float)
    oof_cat = np.empty(len(category), dtype=float)
    fold_cross_aucs = []
    fold_cat_aucs = []
    same_fold_cosines = []
    chosen_alphas = []
    chosen_cs = []

    for fold_idx, (train, test) in enumerate(outer.split(features, cells)):
        fitted = fit_nested_decoders(
            features[train],
            rate_hz[train],
            category[train],
            choice[train],
            seed=seed * 100 + fold_idx,
            alphas=alphas,
            cs=cs,
        )
        x_test = transform_with_fitted(features[test], choice[test], fitted)
        pred_rate = fitted["rate_model"].predict(x_test)
        pred_cat = fitted["category_model"].predict_proba(x_test)[:, 1]
        oof_rate[test] = pred_rate
        oof_cat[test] = pred_cat
        fold_cross_aucs.append(float(roc_auc_score(category[test], pred_rate)))
        fold_cat_aucs.append(float(roc_auc_score(category[test], pred_cat)))
        same_fold_cosines.append(
            cosine_similarity(
                fitted["rate_model"].coef_, fitted["category_model"].coef_
            )
        )
        chosen_alphas.append(fitted["alpha"])
        chosen_cs.append(fitted["c"])

    return {
        "cross_auc": float(np.mean(fold_cross_aucs)),
        "category_auc": float(np.mean(fold_cat_aucs)),
        "cross_auc_pooled": float(roc_auc_score(category, oof_rate)),
        "category_auc_pooled": float(roc_auc_score(category, oof_cat)),
        "r2": float(r2_score(rate_hz, oof_rate)),
        "mae_hz": float(np.mean(np.abs(rate_hz - oof_rate))),
        "rmse_hz": float(np.sqrt(np.mean((rate_hz - oof_rate) ** 2))),
        "within_low_rho": _within_category_spearman(rate_hz, oof_rate, category, 0),
        "within_high_rho": _within_category_spearman(rate_hz, oof_rate, category, 1),
        "same_fold_cosine": float(np.mean(same_fold_cosines)),
        "alphas": chosen_alphas,
        "cs": chosen_cs,
        "oof_rate": oof_rate,
    }


def _evaluate_split_half(
    features: np.ndarray,
    rate_hz: np.ndarray,
    category: np.ndarray,
    choice: np.ndarray,
    *,
    seed: int,
    alphas: np.ndarray = RIDGE_ALPHAS,
    cs: np.ndarray = LOGISTIC_CS,
) -> dict:
    """Compare rate and category weight vectors on two disjoint stratified halves."""
    cells = _cell_labels(category, choice)
    half_a, half_b = next(
        StratifiedKFold(n_splits=2, shuffle=True, random_state=seed).split(
            features, cells
        )
    )
    fit_a = fit_nested_decoders(
        features[half_a],
        rate_hz[half_a],
        category[half_a],
        choice[half_a],
        seed=seed * 10 + 1,
        alphas=alphas,
        cs=cs,
    )
    fit_b = fit_nested_decoders(
        features[half_b],
        rate_hz[half_b],
        category[half_b],
        choice[half_b],
        seed=seed * 10 + 2,
        alphas=alphas,
        cs=cs,
    )
    w_rate_a = fit_a["rate_model"].coef_.ravel()
    w_cat_a = fit_a["category_model"].coef_.ravel()
    w_rate_b = fit_b["rate_model"].coef_.ravel()
    w_cat_b = fit_b["category_model"].coef_.ravel()
    return {
        "cos_rate_category": 0.5
        * (cosine_similarity(w_rate_a, w_cat_b) + cosine_similarity(w_rate_b, w_cat_a)),
        "cos_ceiling_rate": cosine_similarity(w_rate_a, w_rate_b),
        "cos_ceiling_category": cosine_similarity(w_cat_a, w_cat_b),
    }


def analyze_arrays(
    features: np.ndarray,
    rate_hz: np.ndarray,
    category: np.ndarray,
    choice: np.ndarray,
    *,
    n_resamples: int = N_RESAMPLES,
    n_shuffles: int = N_SHUFFLES,
    alphas: np.ndarray = RIDGE_ALPHAS,
    cs: np.ndarray = LOGISTIC_CS,
    seed: int = SEED,
) -> dict:
    """Run the full rate vs. category comparison on pre-extracted arrays."""
    rng = np.random.default_rng(seed)
    unique_rates = np.sort(np.unique(rate_hz))

    cross_aucs = np.empty(n_resamples)
    cat_aucs = np.empty(n_resamples)
    cross_aucs_pooled = np.empty(n_resamples)
    cat_aucs_pooled = np.empty(n_resamples)
    r2s = np.empty(n_resamples)
    maes = np.empty(n_resamples)
    rmses = np.empty(n_resamples)
    within_low = np.empty(n_resamples)
    within_high = np.empty(n_resamples)
    same_fold_cos = np.empty(n_resamples)
    cos_cross = np.empty(n_resamples)
    cos_ceil_rate = np.empty(n_resamples)
    cos_ceil_cat = np.empty(n_resamples)
    r_rate_choice_bal = np.empty(n_resamples)
    all_alphas: list[float] = []
    all_cs: list[float] = []

    # Collect choice-balanced held-out rate predictions per true stimulus rate.
    by_rate_preds: dict[float, list[float]] = {float(r): [] for r in unique_rates}
    n_balanced = 0

    for rep in range(n_resamples):
        idx = balanced_indices(category, choice, rng)
        n_balanced = len(idx)
        x_b, r_b, c_b, ch_b = features[idx], rate_hz[idx], category[idx], choice[idx]
        r_rate_choice_bal[rep] = float(np.corrcoef(r_b, ch_b)[0, 1])

        res = _evaluate_resample(
            x_b, r_b, c_b, ch_b, seed=seed + rep, alphas=alphas, cs=cs
        )
        cross_aucs[rep] = res["cross_auc"]
        cat_aucs[rep] = res["category_auc"]
        cross_aucs_pooled[rep] = res["cross_auc_pooled"]
        cat_aucs_pooled[rep] = res["category_auc_pooled"]
        r2s[rep] = res["r2"]
        maes[rep] = res["mae_hz"]
        rmses[rep] = res["rmse_hz"]
        within_low[rep] = res["within_low_rho"]
        within_high[rep] = res["within_high_rho"]
        same_fold_cos[rep] = res["same_fold_cosine"]
        all_alphas.extend(res["alphas"])
        all_cs.extend(res["cs"])

        for r_val in unique_rates:
            mask = r_b == r_val
            if np.any(mask):
                by_rate_preds[float(r_val)].append(float(res["oof_rate"][mask].mean()))

        split = _evaluate_split_half(
            x_b, r_b, c_b, ch_b, seed=seed + 10_000 + rep, alphas=alphas, cs=cs
        )
        cos_cross[rep] = split["cos_rate_category"]
        cos_ceil_rate[rep] = split["cos_ceiling_rate"]
        cos_ceil_cat[rep] = split["cos_ceiling_category"]

    # Choice-preserving label shuffles for cross-decoding, rate R^2, and weight cosine.
    null_rng = np.random.default_rng(seed + 1)
    null_cross = np.empty(n_shuffles)
    null_cat = np.empty(n_shuffles)
    null_r2 = np.empty(n_shuffles)
    null_cos = np.empty(n_shuffles)
    null_by_rate = np.full((n_shuffles, len(unique_rates)), np.nan)

    for sh in range(n_shuffles):
        r_sh, c_sh = shuffle_within_choice(rate_hz, category, choice, null_rng)
        idx = balanced_indices(c_sh, choice, null_rng)
        x_b, r_b, c_b, ch_b = features[idx], r_sh[idx], c_sh[idx], choice[idx]
        res = _evaluate_resample(
            x_b, r_b, c_b, ch_b, seed=seed + 50_000 + sh, alphas=alphas, cs=cs
        )
        null_cross[sh] = res["cross_auc"]
        null_cat[sh] = res["category_auc"]
        null_r2[sh] = res["r2"]
        for k, r_val in enumerate(unique_rates):
            mask = r_b == r_val
            if np.any(mask):
                null_by_rate[sh, k] = float(res["oof_rate"][mask].mean())

        # Weight cosine null: keep real rate decoder on one disjoint half, refit
        # category decoder on choice-preserving shuffled labels on the other half.
        idx_real = balanced_indices(category, choice, null_rng)
        x_r = features[idx_real]
        r_r = rate_hz[idx_real]
        c_r = category[idx_real]
        ch_r = choice[idx_real]
        cells_r = _cell_labels(c_r, ch_r)
        half_a, half_b = next(
            StratifiedKFold(
                n_splits=2, shuffle=True, random_state=seed + 80_000 + sh
            ).split(x_r, cells_r)
        )
        fit_rate_a = fit_nested_decoders(
            x_r[half_a],
            r_r[half_a],
            c_r[half_a],
            ch_r[half_a],
            seed=seed + 90_000 + sh * 4,
            fit_rate=True,
            fit_category=False,
            alphas=alphas,
            cs=cs,
        )
        fit_rate_b = fit_nested_decoders(
            x_r[half_b],
            r_r[half_b],
            c_r[half_b],
            ch_r[half_b],
            seed=seed + 90_000 + sh * 4 + 1,
            fit_rate=True,
            fit_category=False,
            alphas=alphas,
            cs=cs,
        )
        _, c_sh_b = shuffle_within_choice(
            r_r[half_b], c_r[half_b], ch_r[half_b], null_rng
        )
        _, c_sh_a = shuffle_within_choice(
            r_r[half_a], c_r[half_a], ch_r[half_a], null_rng
        )
        fit_cat_b = fit_nested_decoders(
            x_r[half_b],
            r_r[half_b],
            c_sh_b,
            ch_r[half_b],
            seed=seed + 90_000 + sh * 4 + 2,
            fit_rate=False,
            fit_category=True,
            alphas=alphas,
            cs=cs,
        )
        fit_cat_a = fit_nested_decoders(
            x_r[half_a],
            r_r[half_a],
            c_sh_a,
            ch_r[half_a],
            seed=seed + 90_000 + sh * 4 + 3,
            fit_rate=False,
            fit_category=True,
            alphas=alphas,
            cs=cs,
        )
        null_cos[sh] = 0.5 * (
            cosine_similarity(
                fit_rate_a["rate_model"].coef_, fit_cat_b["category_model"].coef_
            )
            + cosine_similarity(
                fit_rate_b["rate_model"].coef_, fit_cat_a["category_model"].coef_
            )
        )

    diff_auc = cross_aucs - cat_aucs
    mean_ceil_rate = float(np.mean(cos_ceil_rate))
    mean_ceil_cat = float(np.mean(cos_ceil_cat))
    ceil_geomean = (
        float(np.sqrt(mean_ceil_rate * mean_ceil_cat))
        if mean_ceil_rate > 0 and mean_ceil_cat > 0
        else float("nan")
    )
    diff_cos_vs_ceil = cos_cross - 0.5 * (cos_ceil_rate + cos_ceil_cat)

    by_rate = []
    for k, r_val in enumerate(unique_rates):
        vals = np.asarray(by_rate_preds[float(r_val)], dtype=float)
        null_col = null_by_rate[:, k]
        null_col = null_col[np.isfinite(null_col)]
        q025, q50, q975 = (
            np.percentile(null_col, [2.5, 50.0, 97.5])
            if len(null_col)
            else (np.nan, np.nan, np.nan)
        )
        by_rate.append(
            {
                "rate_hz": float(r_val),
                "strength": float(stimulus_strength(r_val)),
                "n_trials_total": int(np.sum(rate_hz == r_val)),
                "decoded_mean_hz": float(np.mean(vals)) if len(vals) else float("nan"),
                "decoded_sd_hz": (
                    float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")
                ),
                "shuffle_2.5_hz": float(q025),
                "shuffle_50_hz": float(q50),
                "shuffle_97.5_hz": float(q975),
            }
        )

    return {
        "n_trials_per_balanced_resample": int(n_balanced),
        "cv_folds": CV_FOLDS,
        "n_resamples": n_resamples,
        "n_shuffles": n_shuffles,
        "choice_category_phi": float(np.corrcoef(category, choice)[0, 1]),
        "choice_rate_r": float(np.corrcoef(rate_hz, choice)[0, 1]),
        "choice_rate_r_balanced_mean": float(np.mean(r_rate_choice_bal)),
        "cross_decoding": {
            "rate_to_category_auc_mean": float(np.mean(cross_aucs)),
            "rate_to_category_auc_sd": float(np.std(cross_aucs, ddof=1)),
            "rate_to_category_auc_95": np.percentile(cross_aucs, [2.5, 97.5]).tolist(),
            "rate_to_category_auc_pooled_mean": float(np.mean(cross_aucs_pooled)),
            "category_auc_mean": float(np.mean(cat_aucs)),
            "category_auc_sd": float(np.std(cat_aucs, ddof=1)),
            "category_auc_95": np.percentile(cat_aucs, [2.5, 97.5]).tolist(),
            "category_auc_pooled_mean": float(np.mean(cat_aucs_pooled)),
            "diff_cross_minus_category_mean": float(np.mean(diff_auc)),
            "diff_cross_minus_category_sd": float(np.std(diff_auc, ddof=1)),
            "diff_cross_minus_category_95": np.percentile(
                diff_auc, [2.5, 97.5]
            ).tolist(),
            "shuffle_cross_auc_mean": float(np.mean(null_cross)),
            "shuffle_cross_auc_95": np.percentile(null_cross, [2.5, 97.5]).tolist(),
            "shuffle_category_auc_mean": float(np.mean(null_cat)),
            "shuffle_category_auc_95": np.percentile(null_cat, [2.5, 97.5]).tolist(),
        },
        "rate_decoding": {
            "r2_mean": float(np.mean(r2s)),
            "r2_sd": float(np.std(r2s, ddof=1)),
            "r2_95": np.percentile(r2s, [2.5, 97.5]).tolist(),
            "mae_hz_mean": float(np.mean(maes)),
            "mae_hz_sd": float(np.std(maes, ddof=1)),
            "rmse_hz_mean": float(np.mean(rmses)),
            "rmse_hz_sd": float(np.std(rmses, ddof=1)),
            "shuffle_r2_mean": float(np.mean(null_r2)),
            "shuffle_r2_95": np.percentile(null_r2, [2.5, 97.5]).tolist(),
            "within_category_spearman_low_mean": float(np.nanmean(within_low)),
            "within_category_spearman_low_95": np.nanpercentile(
                within_low, [2.5, 97.5]
            ).tolist(),
            "within_category_spearman_high_mean": float(np.nanmean(within_high)),
            "within_category_spearman_high_95": np.nanpercentile(
                within_high, [2.5, 97.5]
            ).tolist(),
            "by_rate": by_rate,
        },
        "cosine_similarity": {
            "rate_vs_category_mean": float(np.mean(cos_cross)),
            "rate_vs_category_sd": float(np.std(cos_cross, ddof=1)),
            "rate_vs_category_95": np.percentile(cos_cross, [2.5, 97.5]).tolist(),
            "ceiling_rate_mean": mean_ceil_rate,
            "ceiling_rate_sd": float(np.std(cos_ceil_rate, ddof=1)),
            "ceiling_rate_95": np.percentile(cos_ceil_rate, [2.5, 97.5]).tolist(),
            "ceiling_category_mean": mean_ceil_cat,
            "ceiling_category_sd": float(np.std(cos_ceil_cat, ddof=1)),
            "ceiling_category_95": np.percentile(cos_ceil_cat, [2.5, 97.5]).tolist(),
            "ceiling_geomean": ceil_geomean,
            "fraction_of_ceiling": (
                float(np.mean(cos_cross) / ceil_geomean)
                if np.isfinite(ceil_geomean) and ceil_geomean > 0
                else float("nan")
            ),
            "diff_vs_mean_ceiling_mean": float(np.mean(diff_cos_vs_ceil)),
            "diff_vs_mean_ceiling_95": np.percentile(
                diff_cos_vs_ceil, [2.5, 97.5]
            ).tolist(),
            "shuffle_null_mean": float(np.mean(null_cos)),
            "shuffle_null_sd": float(np.std(null_cos, ddof=1)),
            "shuffle_null_95": np.percentile(null_cos, [2.5, 97.5]).tolist(),
            "same_fold_rate_vs_category_mean": float(np.mean(same_fold_cos)),
        },
        "regularization": {
            "ridge_alpha_median": float(np.median(all_alphas)),
            "ridge_alpha_min": float(np.min(all_alphas)),
            "ridge_alpha_max": float(np.max(all_alphas)),
            "logistic_c_median": float(np.median(all_cs)),
            "logistic_c_min": float(np.min(all_cs)),
            "logistic_c_max": float(np.max(all_cs)),
        },
    }


def session_comparison(
    session: str,
    units_kind: str,
    *,
    n_resamples: int = N_RESAMPLES,
    n_shuffles: int = N_SHUFFLES,
) -> dict:
    """Load one session and run the rate vs. category decoder axis comparison."""
    subject, stamp = session.split("_", 1)
    units, trials, firing_rates = load_decoding_data(
        subject,
        stamp,
        unit_criteria_id=1,
        stability_param_id=0 if units_kind == "sua" else None,
        window_start_s=WINDOW_START_S,
        window_stop_s=WINDOW_STOP_S,
        include_mua=units_kind == "all",
    )
    check_strength_axis(trials)
    rate_hz = trials["visual_stim_rate_hz"].to_numpy(dtype=float)
    category = trials["stim_category"].eq("high_rate").to_numpy(dtype=int)
    choice = trials["response"].to_numpy(dtype=int)

    summary = analyze_arrays(
        firing_rates,
        rate_hz,
        category,
        choice,
        n_resamples=n_resamples,
        n_shuffles=n_shuffles,
    )
    print(
        f"{subject} ({units_kind}, {len(units)} units, N_bal={summary['n_trials_per_balanced_resample']}): "
        f"cross AUC={summary['cross_decoding']['rate_to_category_auc_mean']:.3f} vs "
        f"cat AUC={summary['cross_decoding']['category_auc_mean']:.3f} | "
        f"R2={summary['rate_decoding']['r2_mean']:.3f} | "
        f"cos={summary['cosine_similarity']['rate_vs_category_mean']:.3f} "
        f"(ceil={summary['cosine_similarity']['ceiling_geomean']:.3f}, "
        f"null={summary['cosine_similarity']['shuffle_null_mean']:+.3f})",
        flush=True,
    )
    return {
        "subject": subject,
        "session": stamp,
        "units": units_kind,
        "n_units": len(units),
        "n_eligible_trials": len(trials),
        "window_s": [WINDOW_START_S, WINDOW_STOP_S],
        **summary,
    }


def plot(results: list[dict], name: str) -> Path:
    """Three-panel summary across mice: rate decoding, cross-decoding, weight cosine."""
    subjects = [r["subject"] for r in results]
    visual = CONCEPT_COLORS["visual"]

    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(
            1, 3, figsize=(10.5, 3.3), gridspec_kw={"width_ratios": (1.05, 1.0, 1.15)}
        )

        # Panel a: Choice-residualized ridge rate decoding across stimulus strength.
        ax = axes[0]
        shared_rates = sorted(
            set.intersection(
                *(
                    {row["rate_hz"] for row in r["rate_decoding"]["by_rate"]}
                    for r in results
                )
            )
        )
        shared_x = stimulus_strength(shared_rates)
        mouse_decoded = []
        null_lows, null_highs = [], []
        for idx, r in enumerate(results):
            rows = {row["rate_hz"]: row for row in r["rate_decoding"]["by_rate"]}
            all_r = sorted(rows)
            xs = stimulus_strength(all_r)
            ys = stimulus_strength([rows[v]["decoded_mean_hz"] for v in all_r])
            ax.plot(xs, ys, color="0.65", lw=0.9, zorder=2)
            ax.plot(
                xs[-1],
                ys[-1],
                mouse_marker(r["subject"], idx),
                ms=4.5,
                color="white",
                mec="0.35",
                mew=0.9,
                clip_on=False,
                zorder=4,
            )
            mouse_decoded.append(
                stimulus_strength([rows[v]["decoded_mean_hz"] for v in shared_rates])
            )
            null_lows.append(
                stimulus_strength([rows[v]["shuffle_2.5_hz"] for v in shared_rates])
            )
            null_highs.append(
                stimulus_strength([rows[v]["shuffle_97.5_hz"] for v in shared_rates])
            )
        mouse_decoded_arr = np.asarray(mouse_decoded)
        mean_dec = mouse_decoded_arr.mean(axis=0)
        sem_dec = (
            mouse_decoded_arr.std(axis=0, ddof=1) / np.sqrt(len(results))
            if len(results) > 1
            else np.zeros_like(mean_dec)
        )
        ax.fill_between(
            shared_x,
            np.min(null_lows, axis=0),
            np.max(null_highs, axis=0),
            color="0.90",
            lw=0,
            zorder=1,
        )
        ax.fill_between(
            shared_x,
            mean_dec - sem_dec,
            mean_dec + sem_dec,
            color=visual,
            alpha=0.22,
            lw=0,
            zorder=3,
        )
        ax.plot(shared_x, mean_dec, color=visual, lw=2.0, marker="o", ms=3.5, zorder=4)
        ax.plot([-1, 1], [-1, 1], color=REFERENCE_COLOR, ls=":", lw=0.9)
        ax.axvline(0, color=REFERENCE_COLOR, ls=":", lw=0.8)
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-1.12, 1.12)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xlabel("true stimulus strength")
        ax.set_ylabel("decoded stimulus strength\n(choice-residualized ridge)")
        ax.text(
            0.04,
            0.96,
            "rate decoder (mean ± SEM)",
            color=visual,
            transform=ax.transAxes,
            va="top",
            fontsize=7,
        )
        ax.text(
            0.04,
            0.87,
            "each mouse",
            color="0.45",
            transform=ax.transAxes,
            va="top",
            fontsize=7,
        )
        ax.text(
            0.96,
            0.04,
            "shuffle (95%)",
            color="0.5",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
        )

        # Panel b: Primary evidence — paired cross-decoding vs. category decoder AUC.
        ax = axes[1]
        cat_means = np.array(
            [r["cross_decoding"]["category_auc_mean"] for r in results]
        )
        cat_sds = np.array([r["cross_decoding"]["category_auc_sd"] for r in results])
        cross_means = np.array(
            [r["cross_decoding"]["rate_to_category_auc_mean"] for r in results]
        )
        cross_sds = np.array(
            [r["cross_decoding"]["rate_to_category_auc_sd"] for r in results]
        )
        null_cat_95 = np.array(
            [r["cross_decoding"]["shuffle_category_auc_95"] for r in results]
        )
        null_cross_95 = np.array(
            [r["cross_decoding"]["shuffle_cross_auc_95"] for r in results]
        )
        # Shuffle null envelope spanning all four mice.
        ax.fill_between(
            [null_cat_95[:, 0].min(), null_cat_95[:, 1].max()],
            null_cross_95[:, 0].min(),
            null_cross_95[:, 1].max(),
            color="0.90",
            lw=0,
            zorder=1,
        )
        auc_low = min(0.35, float(min(null_cat_95.min(), null_cross_95.min())) - 0.02)
        ax.plot(
            [auc_low, 1.02],
            [auc_low, 1.02],
            color=REFERENCE_COLOR,
            ls=":",
            lw=0.9,
            zorder=1,
        )
        ax.axhline(0.5, color=REFERENCE_COLOR, ls=":", lw=0.6, zorder=1)
        ax.axvline(0.5, color=REFERENCE_COLOR, ls=":", lw=0.6, zorder=1)

        # Place subject labels cleanly away from error bars and neighboring points.
        order = np.argsort(cat_means)
        offsets_by_rank = [(-38, 18), (16, -24), (16, -18), (-42, 10)]
        for rank, idx in enumerate(order):
            subject = subjects[idx]
            ax.errorbar(
                cat_means[idx],
                cross_means[idx],
                xerr=cat_sds[idx],
                yerr=cross_sds[idx],
                fmt=mouse_marker(subject, idx),
                ms=6,
                color=visual,
                mfc="white",
                mec=visual,
                mew=1.2,
                elinewidth=1.0,
                capsize=2,
                zorder=4,
            )
            dx, dy = offsets_by_rank[rank % len(offsets_by_rank)]
            ax.annotate(
                subject,
                (cat_means[idx], cross_means[idx]),
                xytext=(dx, dy),
                textcoords="offset points",
                color=OBSERVED_COLOR,
                fontsize=6.5,
                arrowprops={"arrowstyle": "-", "color": "0.5", "lw": 0.5},
                zorder=5,
            )
        ax.set_xlim(auc_low, 1.03)
        ax.set_ylim(auc_low, 1.03)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("category decoder AUC (held out)")
        ax.set_ylabel("rate → category AUC (held out)")
        ax.text(
            0.04,
            0.96,
            "error bars: SD across resamples",
            color=visual,
            transform=ax.transAxes,
            va="top",
            fontsize=6.5,
        )
        ax.text(
            0.04,
            0.04,
            "shuffle range across mice",
            color="0.5",
            transform=ax.transAxes,
            va="bottom",
            fontsize=6.5,
        )

        # Panel c: Disjoint-half weight-vector cosine similarity vs. ceilings & null.
        ax = axes[2]
        positions = np.arange(4)
        null_vals = [r["cosine_similarity"]["shuffle_null_mean"] for r in results]
        cross_vals = [r["cosine_similarity"]["rate_vs_category_mean"] for r in results]
        ceil_r_vals = [r["cosine_similarity"]["ceiling_rate_mean"] for r in results]
        ceil_c_vals = [r["cosine_similarity"]["ceiling_category_mean"] for r in results]
        matrix = np.column_stack([null_vals, cross_vals, ceil_r_vals, ceil_c_vals])

        null_bands = np.array(
            [r["cosine_similarity"]["shuffle_null_95"] for r in results]
        )
        ax.fill_between(
            [-0.32, 0.32],
            null_bands[:, 0].min(),
            null_bands[:, 1].max(),
            color="0.90",
            lw=0,
            zorder=1,
        )
        for row in matrix:
            ax.plot(positions, row, color="0.78", lw=0.8, zorder=2)

        mouse_points(ax, [0], [[v] for v in null_vals], subjects, "0.5", hollow=True)
        mouse_points(ax, [1], [[v] for v in cross_vals], subjects, visual, hollow=False)
        mouse_points(
            ax, [2], [[v] for v in ceil_r_vals], subjects, OBSERVED_COLOR, hollow=False
        )
        mouse_points(
            ax, [3], [[v] for v in ceil_c_vals], subjects, OBSERVED_COLOR, hollow=False
        )

        ax.axhline(0.0, color=REFERENCE_COLOR, ls=":", lw=0.8)
        ax.set_xticks(
            positions,
            ["shuffle\nnull", "rate ↔\ncategory", "rate\nceiling", "category\nceiling"],
        )
        ax.set_xlim(-0.55, 3.55)
        y_min = min(-0.25, float(null_bands[:, 0].min()) - 0.05)
        y_max = max(0.55, float(np.max(matrix)) + 0.17)
        ax.set_ylim(y_min, y_max)
        ax.set_ylabel("weight cosine similarity\n(disjoint trial halves)")
        ax.text(
            0.03,
            0.96,
            "rate ↔ category",
            color=visual,
            transform=ax.transAxes,
            va="top",
            fontsize=7,
        )
        ax.text(
            0.03,
            0.87,
            "same-variable split-half ceilings",
            color=OBSERVED_COLOR,
            transform=ax.transAxes,
            va="top",
            fontsize=7,
        )
        ax.text(
            0.97,
            0.04,
            "shuffle (95% band)",
            color="0.5",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
        )

        # Compact mouse marker key above panel c.
        for k, subject in enumerate(subjects):
            ax.plot(
                0.04 + 0.25 * k,
                1.07,
                mouse_marker(subject, k),
                ms=4.0,
                color="white",
                mec=OBSERVED_COLOR,
                mew=0.9,
                transform=ax.transAxes,
                clip_on=False,
            )
            ax.text(
                0.08 + 0.25 * k,
                1.07,
                subject,
                color=OBSERVED_COLOR,
                fontsize=6.5,
                va="center",
                transform=ax.transAxes,
                clip_on=False,
            )

        label_panels(axes, x=-0.22, y=1.05)
        fig.tight_layout(w_pad=1.8)
        return save_figure(fig, OUT / name)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_units_argument(parser)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a quick smoke check (5 resamples, 10 shuffles)",
    )
    return parser.parse_args()


def _run_session_task(task: tuple[str, str, int, int]) -> dict:
    session, units_kind, n_resamples, n_shuffles = task
    return session_comparison(
        session, units_kind, n_resamples=n_resamples, n_shuffles=n_shuffles
    )


def main() -> None:
    args = _parse_args()
    n_resamples = 5 if args.quick else N_RESAMPLES
    n_shuffles = 10 if args.quick else N_SHUFFLES
    name = "rate_vs_category_axis" + ("_sua" if args.units == "sua" else "")

    tasks = [(s, args.units, n_resamples, n_shuffles) for s in SESSIONS]
    with ProcessPoolExecutor(max_workers=len(SESSIONS)) as pool:
        results = list(pool.map(_run_session_task, tasks))

    OUT.mkdir(parents=True, exist_ok=True)
    json_path = OUT / f"{name}.json"
    json_path.write_text(json.dumps(results, indent=2) + "\n")
    fig_path = plot(results, name)
    print(f"Saved {json_path} and {fig_path}", flush=True)


if __name__ == "__main__":
    main()
