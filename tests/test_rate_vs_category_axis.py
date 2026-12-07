"""Unit tests for the rate vs. category decoder axis comparison."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from thesis.ephys.analyses.rate_vs_category_axis import (
    analyze_arrays,
    cosine_similarity,
    prepare_fold,
    select_ridge_alpha,
)


def _make_synthetic_dataset(
    *,
    mode: str,
    n_trials: int = 160,
    n_units: int = 40,
    noise_sd: float = 0.6,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic trials with correlated rate, category, and choice."""
    rng = np.random.default_rng(seed)
    rates_grid = np.array([4.0, 6.0, 8.0, 10.0, 14.0, 16.0, 18.0, 20.0])
    rate_hz = rng.choice(rates_grid, size=n_trials)
    category = (rate_hz > 12.0).astype(int)
    # Strong choice-category correlation (~0.5) to test choice control.
    choice = np.where(
        rng.random(n_trials) < 0.75,
        np.where(category == 1, 1, -1),
        np.where(category == 1, -1, 1),
    )
    strength = (rate_hz - 12.0) / 8.0

    # Orthonormal axes for rate, separate category, and choice.
    q, _ = np.linalg.qr(rng.normal(size=(n_units, 3)))
    w_rate, w_cat_sep, w_choice = q[:, 0], q[:, 1], q[:, 2]

    noise = rng.normal(scale=noise_sd, size=(n_trials, n_units))
    choice_signal = 2.5 * np.outer(choice, w_choice)
    if mode == "shared_graded":
        features = choice_signal + 3.0 * np.outer(strength, w_rate) + noise
    elif mode == "separate_axes":
        # Extreme-rate axis carries high-leverage linear-rate signal at 4 vs 20 Hz,
        # while a distinct orthogonal axis carries boundary-adjacent category signal
        # (8/10 vs 14/16 Hz) with much smaller squared-error leverage.
        extreme = np.where(rate_hz == 20.0, 1.0, np.where(rate_hz == 4.0, -1.0, 0.0))
        boundary_cat = np.where(
            np.isin(rate_hz, [14.0, 16.0]),
            1.0,
            np.where(np.isin(rate_hz, [8.0, 10.0]), -1.0, 0.0),
        )
        features = (
            choice_signal
            + 10.0 * np.outer(extreme, w_rate)
            + 4.0 * np.outer(boundary_cat, w_cat_sep)
            + noise
        )
    elif mode == "pure_noise":
        features = choice_signal + noise
    else:
        raise ValueError(mode)
    return features, rate_hz, category, choice


def test_prepare_fold_removes_choice_mean_without_test_leakage() -> None:
    rng = np.random.default_rng(7)
    x_train = rng.normal(size=(40, 10))
    choice_train = np.array([-1] * 20 + [1] * 20)
    x_train[choice_train == 1] += 5.0

    x_test_a = rng.normal(size=(10, 10))
    x_test_b = x_test_a.copy()
    x_test_b[0] += 100.0
    choice_test = np.array([-1] * 5 + [1] * 5)

    train_scaled, test_a = prepare_fold(x_train, choice_train, x_test_a, choice_test)
    _, test_b = prepare_fold(x_train, choice_train, x_test_b, choice_test)
    assert test_a is not None and test_b is not None

    # Choice means on training fold are removed exactly.
    assert np.allclose(train_scaled[choice_train == -1].mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(train_scaled[choice_train == 1].mean(axis=0), 0.0, atol=1e-12)
    # Perturbing test sample 0 cannot affect any other test sample (zero leakage).
    assert np.allclose(test_a[1:], test_b[1:], atol=1e-12)


def test_select_ridge_alpha_matches_sklearn_ridge() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 50))
    y = x[:, 0] * 2.0 + rng.normal(scale=0.5, size=30)
    inner = []
    choice = np.tile([-1, 1], 15)
    for train, test in (
        (np.arange(20), np.arange(20, 30)),
        (np.arange(10, 30), np.arange(10)),
    ):
        x_tr, x_va = prepare_fold(x[train], choice[train], x[test], choice[test])
        inner.append((train, test, x_tr, x_va))
    alphas = np.logspace(-2, 4, 13)
    picked = select_ridge_alpha(inner, y, alphas)

    sklearn_losses = []
    for alpha in alphas:
        sse = 0.0
        for tr, va, x_tr, x_va in inner:
            pred = Ridge(alpha=float(alpha)).fit(x_tr, y[tr]).predict(x_va)
            sse += float(np.sum((y[va] - pred) ** 2))
        sklearn_losses.append(sse)
    expected = float(alphas[int(np.argmin(sklearn_losses))])
    assert np.isclose(picked, expected)


def test_shared_graded_axis_recovers_cross_decoding_and_ceiling_cosine() -> None:
    features, rate_hz, category, choice = _make_synthetic_dataset(
        mode="shared_graded", seed=10
    )
    res = analyze_arrays(
        features,
        rate_hz,
        category,
        choice,
        n_resamples=6,
        n_shuffles=10,
        alphas=np.logspace(-2, 4, 7),
        cs=np.logspace(-3, 2, 6),
        seed=0,
    )
    # Rate cross-decoding matches category decoder AUC and beats shuffle.
    assert res["cross_decoding"]["rate_to_category_auc_mean"] > 0.90
    assert abs(res["cross_decoding"]["diff_cross_minus_category_mean"]) < 0.08
    # Disjoint-half cosine sits near the split-half ceiling and far above shuffle null.
    assert res["cosine_similarity"]["rate_vs_category_mean"] > 0.50
    assert res["cosine_similarity"]["fraction_of_ceiling"] > 0.85
    assert abs(res["cosine_similarity"]["shuffle_null_mean"]) < 0.15


def test_pure_noise_gives_zero_disjoint_half_cosine_despite_same_fold_inflation() -> (
    None
):
    features, rate_hz, category, choice = _make_synthetic_dataset(
        mode="pure_noise", seed=20
    )
    res = analyze_arrays(
        features,
        rate_hz,
        category,
        choice,
        n_resamples=8,
        n_shuffles=8,
        alphas=np.logspace(-2, 4, 7),
        cs=np.logspace(-3, 2, 6),
        seed=0,
    )
    # Disjoint-half cosine stays near zero on pure noise, whereas same-fold cosine
    # is strongly inflated by shared trial noise.
    assert abs(res["cosine_similarity"]["rate_vs_category_mean"]) < 0.15
    assert res["cosine_similarity"]["same_fold_rate_vs_category_mean"] > 0.60
    assert 0.35 < res["cross_decoding"]["rate_to_category_auc_mean"] < 0.65


def test_separate_orthogonal_axes_drop_cross_decoding() -> None:
    features, rate_hz, category, choice = _make_synthetic_dataset(
        mode="separate_axes", n_units=120, noise_sd=1.0, seed=30
    )
    res = analyze_arrays(
        features,
        rate_hz,
        category,
        choice,
        n_resamples=6,
        n_shuffles=6,
        alphas=np.logspace(-2, 4, 7),
        cs=np.logspace(-3, 2, 6),
        seed=0,
    )
    assert res["cross_decoding"]["category_auc_mean"] > 0.90
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    # Category decoder outperforms rate cross-decoding when distinct axes encode
    # extreme rates vs. boundary-adjacent category separation.
    assert res["cross_decoding"]["diff_cross_minus_category_mean"] < -0.02
