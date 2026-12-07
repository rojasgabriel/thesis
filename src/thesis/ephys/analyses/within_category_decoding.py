"""Does V1 carry category information beyond a linear within-category rate axis?

Compare two logistic readouts on the same held-out trials: the graded score alone,
or the score plus regularized population activity orthogonal to the ridge weights.
Primary measure: reduction in log loss (nats/trial). Secondary: change in AUC.
Check the graded axis with held-out rate R² relative to training category × choice
cell means. Category is available to this diagnostic, never to the test transform.

One session per mouse; each trial is a simultaneous population response. Use all
non-noise single and multi-units (criteria 1), without a stability filter. Count
spikes 0–1 s after the first measured flash, with no pre-flash subtraction. Keep
non-boundary trials with a left/right choice and at least one flash. This window
can include movement after withdrawal.

Each of 50 draws balances the four category × choice cells. Ridge learns from
rate and activity differences *within* each training cell, so it cannot learn
from the jump between category means. Scale each unit by its pooled within-cell
SD. For category readouts, subtract only the training choice mean (equally
weighted across categories), preserving the category contrast. Each outer fold
uses inner folds to select the logistic penalties; each inner-training set learns
its own ridge axis and selects alpha by within-cell validation error. All split
levels stratify by category × choice. Both logistic readouts learn from out-of-fold
features. Each trial is projected using an axis and scaler fit without that
trial, matching how features are generated at test time. The expanded model
can select zero weight on the remaining activity. The paired log loss weights test trials equally;
AUC averages within test folds. Points show the mean and bars the middle 95% of
paired draws. Draws overlap; their spread measures sensitivity to trial selection
and splitting. The biological sampling unit is the mouse.

Run: uv run python -m thesis.ephys.analyses.within_category_decoding
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import NamedTuple

import matplotlib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses._decoding import balanced_indices, load_decoding_data
from thesis.ephys.analyses.rate_vs_category_axis import (
    CV_FOLDS,
    N_RESAMPLES,
    RIDGE_ALPHAS,
    SEED,
    WINDOW_START_S,
    WINDOW_STOP_S,
)
from thesis.ephys.trials import check_strength_axis
from thesis.plotting import FIGURE_STYLE, label_panels, mouse_marker, save_figure

OUT = Path("results/within_category_decoding")
CS = np.logspace(-4, 4, 9)
# Scale on the orthogonal features. Smaller values impose a stronger L2 penalty.
RESIDUAL_SCALES = (0.0, 0.25, 1.0)


class GradedAxis(NamedTuple):
    cell_activity: np.ndarray
    cell_rate: np.ndarray
    scale: np.ndarray
    weights: np.ndarray


def _cells(category, choice):
    return 2 * category + (choice == 1)


def _splits(cells, seed):
    n = min(CV_FOLDS, int(np.bincount(cells, minlength=4).min()))
    if n < 2:
        raise ValueError(
            "Need at least two training trials in every category × choice cell"
        )
    return StratifiedKFold(n, shuffle=True, random_state=seed).split(cells, cells)


def _within_cell(x, rate, cells):
    x_means = np.stack([x[cells == k].mean(axis=0) for k in range(4)])
    rate_means = np.array([rate[cells == k].mean() for k in range(4)])
    centered = x - x_means[cells]
    scale = StandardScaler().fit(centered).scale_
    return x_means, rate_means, scale, centered / scale, rate - rate_means[cells]


def _fit_axis(x, rate, category, choice, seed):
    cells = _cells(category, choice)
    loss = np.zeros(len(RIDGE_ALPHAS))
    for tr, va in _splits(cells, seed):
        xm, ym, sd, z, y = _within_cell(x[tr], rate[tr], cells[tr])
        # Evaluate the whole ridge path in the small training-trial space.
        eigenvalues, u = np.linalg.eigh(z @ z.T)
        dual = (u.T @ y)[:, None] / (eigenvalues.clip(0)[:, None] + RIDGE_ALPHAS)
        errors = ((x[va] - xm[cells[va]]) / sd) @ (z.T @ u) @ dual
        errors -= (rate[va] - ym[cells[va]])[:, None]
        loss += (errors**2).sum(axis=0)

    xm, ym, sd, z, y = _within_cell(x, rate, cells)
    w = Ridge(alpha=RIDGE_ALPHAS[loss.argmin()], fit_intercept=False).fit(z, y).coef_
    return GradedAxis(xm, ym, sd, w)


def _project(x, choice, axis):
    """Compute the graded coordinate and its orthogonal complement without category."""
    choice_means = (axis.cell_activity[:2] + axis.cell_activity[2:]) / 2
    z = (x - choice_means[(choice == 1).astype(int)]) / axis.scale
    norm = np.linalg.norm(axis.weights)
    unit = axis.weights / norm if norm else np.zeros_like(axis.weights)
    score = z @ unit
    return score[:, None], z - score[:, None] * unit


def _features(train_x, train_choice, test_x, test_choice, axis):
    train_score, _ = _project(train_x, train_choice, axis)
    score, remaining = _project(test_x, test_choice, axis)
    score = StandardScaler().fit(train_score).transform(score)
    return np.column_stack([score, remaining])


def _crossfit_features(x, rate, cat, ch, seed):
    """Generate the score and remaining unit activity out of fold for both readouts."""
    out = np.empty((len(x), 1 + x.shape[1]))
    for fold, (tr, va) in enumerate(_splits(_cells(cat, ch), seed)):
        axis = _fit_axis(x[tr], rate[tr], cat[tr], ch[tr], seed + fold + 1)
        out[va] = _features(x[tr], ch[tr], x[va], ch[va], axis)
    return out


def _design(features, residual_scale):
    if residual_scale == 0:
        return features[:, :1]
    return np.column_stack([features[:, 0], residual_scale * features[:, 1:]])


def _logloss(logits, y):
    return np.logaddexp(0, (1 - 2 * y) * logits)


def _readout(x, rate, cat, ch, test_x, test_ch, seed):
    """Tune both logistic readouts inside training data, then score unlabeled trials."""
    losses = np.zeros((len(RESIDUAL_SCALES), len(CS)))
    calibration = np.empty((len(x), 1 + x.shape[1]))
    for fold, (tr, va) in enumerate(_splits(_cells(cat, ch), seed)):
        fold_seed = seed + fold + 1
        axis = _fit_axis(x[tr], rate[tr], cat[tr], ch[tr], fold_seed)
        calibration[va] = _features(x[tr], ch[tr], x[va], ch[va], axis)
        training = _crossfit_features(x[tr], rate[tr], cat[tr], ch[tr], fold_seed)
        for row, scale in enumerate(RESIDUAL_SCALES):
            train_design = _design(training, scale)
            val_design = _design(calibration[va], scale)
            model = LogisticRegression(max_iter=500, warm_start=True)
            for col, c in enumerate(CS):
                model.set_params(C=float(c)).fit(train_design, cat[tr])
                logits = model.decision_function(val_design)
                losses[row, col] += _logloss(logits, cat[va]).sum()

    axis = _fit_axis(x, rate, cat, ch, seed)
    held_out = _features(x, ch, test_x, test_ch, axis)
    base = (0, int(losses[0].argmin()))
    best = np.unravel_index(losses.argmin(), losses.shape)
    predictions = {}
    for row, col in (base, best):
        if (row, col) not in predictions:
            scale = RESIDUAL_SCALES[row]
            model = LogisticRegression(C=float(CS[col]), max_iter=500)
            model.fit(_design(calibration, scale), cat)
            predictions[row, col] = model.decision_function(_design(held_out, scale))
    return predictions[base], predictions[best], axis, RESIDUAL_SCALES[best[0]]


def evaluate(x, rate, cat, ch, *, n_draws=N_RESAMPLES, seed=SEED):
    rng = np.random.default_rng(seed)
    draws = []
    if n_draws < 1:
        raise ValueError("Need at least one balanced draw")
    for rep in range(n_draws):
        take = balanced_indices(cat, ch, rng)
        cells = _cells(cat[take], ch[take])
        fold_auc, selected = [], []
        losses = np.zeros(2)
        sse, reference = np.zeros(2), np.zeros(2)
        for i, (a, b) in enumerate(_splits(cells, seed + rep)):
            tr, te = take[a], take[b]
            base, full, axis, mult = _readout(
                x[tr],
                rate[tr],
                cat[tr],
                ch[tr],
                x[te],
                ch[te],
                1000 * rep + 10 * i + seed,
            )
            losses += [_logloss(v, cat[te]).sum() for v in (base, full)]
            fold_auc.append([roc_auc_score(cat[te], v) for v in (base, full)])
            selected.append(mult > 0)
            # Only the *evaluation* of within-cell rate prediction uses test category.
            test_cells = cells[b]
            dy = rate[te] - axis.cell_rate[test_cells]
            prediction = (
                (x[te] - axis.cell_activity[test_cells]) / axis.scale
            ) @ axis.weights
            for k in (0, 1):
                mask = cat[te] == k
                sse[k] += np.sum((dy[mask] - prediction[mask]) ** 2)
                reference[k] += np.sum(dy[mask] ** 2)
        base_loss, full_loss = losses / len(take)
        base_auc, full_auc = np.mean(fold_auc, axis=0)
        if np.any(reference == 0):
            raise ValueError(
                "Cannot evaluate graded rate without within-category rate variation"
            )
        draws.append(
            dict(
                loss_score=base_loss,
                loss_expanded=full_loss,
                loss_gain=base_loss - full_loss,
                auc_score=base_auc,
                auc_expanded=full_auc,
                auc_gain=full_auc - base_auc,
                r2_low=1 - sse[0] / reference[0],
                r2_high=1 - sse[1] / reference[1],
                r2_within=1 - sse.sum() / reference.sum(),
                residual_selected=np.mean(selected),
            )
        )
    return {"n_balanced": len(take), "n_draws": n_draws, "draws": draws}


def _session(session):
    subject, stamp = session.split("_", 1)
    _, trials, x = load_decoding_data(
        subject,
        stamp,
        unit_criteria_id=1,
        stability_param_id=None,
        window_start_s=WINDOW_START_S,
        window_stop_s=WINDOW_STOP_S,
        include_mua=True,
    )
    check_strength_axis(trials)
    res = evaluate(
        x,
        trials.visual_stim_rate_hz.to_numpy(float),
        trials.stim_category.eq("high_rate").to_numpy(int),
        trials.response.to_numpy(int),
    )
    return dict(
        session=session, subject=subject, n_units=x.shape[1], n_trials=len(x), **res
    )


def plot(rows):
    panels = [
        ("r2_within", "Within-category rate R²"),
        ("loss_gain", "Log-loss reduction (nats/trial)"),
        ("auc_gain", "AUC gain"),
    ]
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.5), layout="constrained")
        for ax, (key, label) in zip(axes, panels, strict=True):
            ax.axvline(0, ls=":", color="0.55", lw=1)
            for i, row in enumerate(rows):
                v = np.array([d[key] for d in row["draws"]])
                lo, hi = np.percentile(v, [2.5, 97.5])
                ax.hlines(i, lo, hi, color="0.55")
                ax.plot(
                    v.mean(), i, mouse_marker(row["subject"], i), color="#21648b", ms=5
                )
            ax.set_yticks(range(len(rows)), [r["subject"] for r in rows])
            ax.set_ylim(len(rows) - 0.6, -0.4)
            ax.set_xlabel(label)
        fig.supxlabel(
            "Points show mouse means. Lines span the middle 95% of balanced trial draws.",
            fontsize=8,
        )
        label_panels(axes, x=-0.15)
        return save_figure(fig, OUT / "within_category")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", choices=SESSIONS, help="Run only this session")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for session in [args.session] if args.session else SESSIONS:
        res = _session(session)
        (OUT / f"{session}.json").write_text(
            json.dumps(res, indent=2, allow_nan=False) + "\n"
        )
        print(
            session,
            {
                k: round(np.mean([d[k] for d in res["draws"]]), 4)
                for k in res["draws"][0]
            },
            flush=True,
        )
    if not args.session:
        print(plot([json.loads((OUT / f"{s}.json").read_text()) for s in SESSIONS]))


if __name__ == "__main__":
    main()
