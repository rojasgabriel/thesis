"""Does a category step improve prediction of neural firing at unseen flash rates?

Fit each non-noise single or multi-unit (criteria 1, no stability filter) to
the square-root-stabilized spike count, 2 sqrt(count + 3/8), during 0–1 s from
the first measured flash. No pre-stimulus subtraction. Retain completed trials
with a choice and non-boundary stimulus, finite center-exit time, and video
motion coverage in both half-seconds. Both models include the same intercept,
choice, fraction of the window after exit, choice × that fraction, mean total
video motion in each half-second and linear session drift. No downsampling.

Compare a natural cubic spline in physical rate with the same spline plus a
high-category offset in transformed firing. Tune curvature and step shrinkage
separately for each unit by inner leave-one-rate-out squared error. Both
models may select flat rate tuning. The augmented model may select zero step. Spline knot locations (4–20 Hz, every 2 Hz; sensitivity: 4 Hz)
are fixed by the stimulus design. Training and validation weight nominal rates
equally, and trials within each rate equally. Primary outer test: withhold
every 10 and 14 Hz trial together. Secondary: withhold each rate individually.

Report the percent reduction in smooth-model MSE, pooling squared errors
equally across units, then trials within a rate, then rates. Positive favors
the step. A control-only fit provides the reference for sensory tuning. For
the primary comparison also evaluate equal weights for each rate × choice cell.
Mouse (one session each) is the biological replicate. Error bars resample test
trials within rate, keeping all units and both predictions together and fitted
models fixed. They describe test-trial variability conditional on these fits.

For each training-selected step, test for a reduction in held-out squared
error at 10 and 14 Hz (equal rate weights). The one-sided paired randomization
swaps model losses on each test trial, assuming exchangeable losses under
the null and independent trials. Flips are shared across simultaneous units.
As a sensitivity check, test the same rate-averaged mean with a stratified
Welch standard error. Adjust each family of p-values across training-selected
units of all four mice by Benjamini-Hochberg. Inference is conditional on fits.

The tuning-curve figure shows one unit per mouse, selected by the largest
fractional improvement from adding a step in inner validation. The typical-unit
figure instead ranks all units within each mouse by training mean spikes/s,
weighting physical rates equally. It displays the units at the 25th, 50th and
75th percentiles, breaking firing-rate ties by probe and unit ID. Curves use the
rate-weighted training mean of every nuisance regressor. Observed means and
trial SEMs use the smooth fit to adjust each trial to that same reference.

Run with uv run python -m thesis.ephys.analyses.rate_tuning_step.
The --video-root directory contains SESSION/video_me_features.npz from the GLM.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import false_discovery_control, t

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses._decoding import load_decoding_data
from thesis.ephys.trials import (
    CATEGORY_BOUNDARY_HZ,
    check_strength_axis,
    stimulus_strength,
)
from thesis.plotting import (
    CONCEPT_COLORS,
    FIGURE_STYLE,
    figure_path,
    label_panels,
    mouse_marker,
    save_figure,
)

OUT = Path("results/rate_tuning_step")
NEAR = (10.0, 14.0)
# None fits a flat smooth component; the remaining coefficients are fitted normally.
CURVATURE = (None, 1e-5, 0.001, 0.1, 10.0)
# None constrains the step exactly to zero.
STEP_PENALTIES = (None, 0.0, 0.01, 0.1, 1.0)


def spline_terms(rate, spacing):
    """Natural cardinal spline anchored at 12 Hz; integrate f'' squared exactly."""
    knots = stimulus_strength(np.arange(4, 21, spacing))
    basis = CubicSpline(knots, np.eye(len(knots))[:, knots != 0], bc_type="natural")
    widths = np.diff(knots)
    mid = knots[:-1] + widths / 2
    roughness = np.zeros((len(knots) - 1, len(knots) - 1))
    for sign in (-1, 1):
        second = basis(mid + sign * widths / (2 * np.sqrt(3)), 2)
        roughness += second.T @ (widths[:, None] / 2 * second)
    return basis(stimulus_strength(rate)), roughness


def _motion(path, starts):
    with np.load(path, allow_pickle=False) as video:
        times, energy = video["frame_times_s"], video["total"]
    if not (
        len(times) == len(energy)
        and np.isfinite(times).all()
        and np.all(np.diff(times) > 0)
    ):
        raise ValueError(f"Invalid video frame times in {path}")
    frame_interval = np.median(np.diff(times))
    motion = np.full((len(starts), 2), np.nan)
    for i, start in enumerate(starts):
        for half in range(2):
            left = start + 0.5 * half
            right = left + 0.5
            a, b = np.searchsorted(times, [left, right])
            if (
                b > a
                and np.max(np.diff(np.r_[left, times[a:b], right]))
                <= 2.5 * frame_interval
            ):
                motion[i, half] = energy[a:b].mean()
    return motion


def _path_predictions(train, test, rate, nuisance, basis, roughness, counts):
    """Fit the penalty grid to the training data; return predictions on test."""
    train_rates, groups, frequencies = np.unique(
        rate[train], return_inverse=True, return_counts=True
    )
    weights = 1 / (len(train_rates) * frequencies[groups])
    mean = weights @ nuisance[train]
    sd = np.sqrt(weights @ ((nuisance[train] - mean) ** 2))
    controls = np.column_stack(
        [np.ones(len(rate)), (nuisance - mean) / np.where(sd > 1e-10, sd, 1.0)]
    )
    design = np.column_stack([controls, basis, rate > CATEGORY_BOUNDARY_HZ])
    start = controls.shape[1]
    x = design[train]
    gram = x.T @ (weights[:, None] * x)
    rhs = x.T @ (weights[:, None] * counts[train])
    # Stabilize redundant nuisance columns. Use the same tiny ridge for both models.
    gram += np.diag(np.r_[0.0, np.full(len(gram) - 1, 1e-7)])
    control_pred = controls[test] @ np.linalg.solve(gram[:start, :start], rhs[:start])
    predictions = []
    for step in STEP_PENALTIES:
        for strength in CURVATURE:
            if strength is None:
                if step is None:
                    predictions.append(control_pred)
                else:
                    cols = np.r_[np.arange(start), len(gram) - 1]
                    lhs = gram[np.ix_(cols, cols)].copy()
                    lhs[-1, -1] += step
                    predictions.append(
                        design[test][:, cols] @ np.linalg.solve(lhs, rhs[cols])
                    )
                continue
            lhs = gram.copy()
            lhs[start:-1, start:-1] += strength * roughness
            if step is None:
                coef = np.linalg.solve(lhs[:-1, :-1], rhs[:-1])
                predictions.append(design[test, :-1] @ coef)
            else:
                lhs[-1, -1] += step
                predictions.append(design[test] @ np.linalg.solve(lhs, rhs))
    return np.stack(predictions), control_pred


def _validation_loss(rate, nuisance, counts, test, basis, roughness):
    train = ~test
    if not test.any() or np.unique(rate[train]).size < 4:
        raise ValueError("Insufficient rates for outer holdout")
    loss = np.zeros((len(STEP_PENALTIES) * len(CURVATURE), counts.shape[1]))
    for inner_rate in np.unique(rate[train]):
        val = rate == inner_rate
        pred, _ = _path_predictions(
            train & ~val, val, rate, nuisance, basis, roughness, counts
        )
        loss += ((pred - counts[val]) ** 2).mean(axis=1)
    return loss


def holdout(rate, nuisance, counts, test_rates, basis, roughness, *, loss=None):
    """Select both models without any trial from the outer held-out rates."""
    test = np.isin(rate, test_rates)
    train = ~test
    if loss is None:
        loss = _validation_loss(rate, nuisance, counts, test, basis, roughness)
    smooth = loss[: len(CURVATURE)].argmin(axis=0)
    augmented = loss.argmin(axis=0)
    pred, control = _path_predictions(
        train, test, rate, nuisance, basis, roughness, counts
    )
    units = np.arange(counts.shape[1])
    squared = np.stack(
        [
            (control - counts[test]) ** 2,
            (pred[smooth, :, units].T - counts[test]) ** 2,
            (pred[augmented, :, units].T - counts[test]) ** 2,
        ],
        axis=-1,
    )
    return squared, augmented >= len(CURVATURE)


def tuning_example(rate, nuisance, counts, units, loss, *, unit=None):
    """Evaluate the selected unit at fixed covariates (default: largest step gain)."""
    smooth_loss = loss[: len(CURVATURE)].min(axis=0)
    fraction = np.divide(
        smooth_loss - loss.min(axis=0),
        smooth_loss,
        out=np.zeros_like(smooth_loss),
        where=smooth_loss > 0,
    )
    if unit is None:
        unit = int(fraction.argmax())
    smooth = int(loss[: len(CURVATURE), unit].argmin())
    augmented = int(loss[:, unit].argmin())
    train = np.flatnonzero(~np.isin(rate, NEAR))
    reference = np.mean(
        [nuisance[rate == hz].mean(axis=0) for hz in np.unique(rate[train])], axis=0
    )
    # Sample both one-sided limits. There are no boundary trials.
    grid = np.sort(
        np.r_[
            np.linspace(rate.min(), rate.max(), 161),
            CATEGORY_BOUNDARY_HZ,
            np.nextafter(CATEGORY_BOUNDARY_HZ, np.inf),
        ]
    )
    grid = np.unique(grid)
    combined_rate = np.r_[rate, grid, rate]
    fixed = np.broadcast_to(reference, (len(grid) + len(rate), len(reference)))
    design_nuisance = np.vstack([nuisance, fixed])
    basis, roughness = spline_terms(combined_rate, 2)
    pred, _ = _path_predictions(
        train,
        slice(None),
        combined_rate,
        design_nuisance,
        basis,
        roughness,
        counts[:, [unit]],
    )
    grid_start, grid_end = len(rate), len(rate) + len(grid)
    fitted = pred[smooth, :, 0]
    adjusted = counts[:, unit] - (fitted[:grid_start] - fitted[grid_end:])
    smooth_curve = fitted[grid_start:grid_end]
    step_curve = pred[augmented, grid_start:grid_end, 0]
    jump = np.diff(step_curve)[np.searchsorted(grid, CATEGORY_BOUNDARY_HZ)]
    points = []
    for hz in np.unique(rate):
        values = adjusted[rate == hz]
        points.append(
            dict(
                rate_hz=float(hz),
                n=len(values),
                mean=float(values.mean()),
                sem=float(values.std(ddof=1) / np.sqrt(len(values)))
                if len(values) > 1
                else None,
            )
        )
    return dict(
        unit={k: int(units.iloc[unit][k]) for k in ("probe_num", "unit_id")},
        inner_gain_pct=float(100 * fraction[unit]),
        step_size=float(jump),
        rate_hz=grid.tolist(),
        smooth=smooth_curve.tolist(),
        smooth_plus_step=step_curve.tolist(),
        observed=points,
    )


def step_improvement_tests(errors, rate, *, seed=0, draws=262143):
    """One-sided tests of a positive, equal-rate mean paired loss difference."""
    delta = errors[:, :, 1] - errors[:, :, 2]
    rates, group, n = np.unique(rate, return_inverse=True, return_counts=True)
    if np.any(n < 2):
        raise ValueError("Each held-out rate requires at least two trials.")
    weighted = delta / (len(rates) * n[group, None])
    observed = weighted.sum(axis=0)
    exact = 2 ** len(rate) <= draws + 1
    total = 2 ** len(rate) if exact else draws
    rng = np.random.default_rng(seed)
    exceed = np.zeros(delta.shape[1], dtype=np.int64)
    # Include ties even when BLAS and the direct sum round differently.
    tolerance = 32 * np.finfo(float).eps * np.abs(weighted).sum(axis=0)
    for first in range(0, total, 1024):
        size = min(1024, total - first)
        if exact:
            ids = np.arange(first, first + size)
            bits = (ids[:, None] >> np.arange(len(rate))) & 1
        else:
            bits = rng.integers(2, size=(size, len(rate)))
        randomized = (2.0 * bits - 1) @ weighted
        exceed += (randomized >= observed - tolerance).sum(axis=0)
    plus_one = int(not exact)
    p_flip = (exceed + plus_one) / (total + plus_one)

    components = np.stack(
        [delta[group == i].var(axis=0, ddof=1) / count for i, count in enumerate(n)]
    )
    variance = components.sum(axis=0)
    # Degenerate units have no estimated trial variance for a Welch test.
    p_welch = np.ones_like(observed)
    valid = variance > 0
    df = variance[valid] ** 2 / ((components[:, valid] ** 2) / (n[:, None] - 1)).sum(
        axis=0
    )
    p_welch[valid] = t.sf(len(rates) * observed[valid] / np.sqrt(variance[valid]), df)
    return p_flip, p_welch


def correct_step_tests(rows):
    selected = [
        u for row in rows for u in row["joint_2hz_knots"]["units"] if u["step_selected"]
    ]
    if selected:
        for method in ("flip", "welch"):
            adjusted = false_discovery_control(
                [u[f"p_{method}"] for u in selected], method="bh"
            )
            for unit, q in zip(selected, adjusted, strict=True):
                unit[f"q_{method}"] = float(q)


def _gain(errors):
    return 100 * (errors[..., 1] - errors[..., 2]) / errors[..., 1]


def summarize(errors, rate, choice, *, seed=0):
    """Aggregate repeated observations at the test-trial and physical-rate levels."""
    per_trial = errors.mean(axis=1)
    rng = np.random.default_rng(seed)
    by_rate, balanced, boot = [], [], []
    for hz in np.unique(rate):
        mask = rate == hz
        loss = per_trial[mask]
        by_rate.append(
            dict(
                rate_hz=float(hz),
                n_trials=len(loss),
                gain_pct=float(_gain(loss.mean(0))),
                mse=loss.mean(0).tolist(),
            )
        )
        if np.unique(choice[mask]).size == 2:
            balanced.append(
                np.mean([loss[choice[mask] == c].mean(0) for c in (-1, 1)], axis=0)
            )
        boot.append(loss[rng.integers(0, len(loss), (2000, len(loss)))].mean(1))
    mse = np.mean([b["mse"] for b in by_rate], axis=0)
    return dict(
        gain_pct=float(_gain(mse)),
        control_to_smooth_pct=float(100 * (1 - mse[1] / mse[0])),
        mse=mse.tolist(),
        gain_interval=np.percentile(_gain(np.mean(boot, axis=0)), [2.5, 97.5]).tolist(),
        choice_balanced_gain_pct=float(_gain(np.mean(balanced, axis=0)))
        if len(balanced) == len(by_rate)
        else None,
        by_rate=by_rate,
    )


def session_inputs(session, video_root):
    subject, stamp = session.split("_", 1)
    units, trials, firing = load_decoding_data(
        subject,
        stamp,
        unit_criteria_id=1,
        stability_param_id=None,
        window_start_s=0.0,
        window_stop_s=1.0,
        include_mua=True,
    )
    check_strength_axis(trials)
    first = trials.stim_pulse_times_s.str[0].to_numpy(float)
    motion = _motion(video_root / session / "video_me_features.npz", first)
    choice = trials.response.to_numpy(int)
    post_exit = np.clip(1 - (trials.center_exit_s.to_numpy(float) - first), 0, 1)
    nuisance = np.column_stack(
        [choice, post_exit, choice * post_exit, motion, trials.trial_num]
    )
    keep = np.isfinite(nuisance).all(axis=1)
    nuisance, choice = nuisance[keep], choice[keep]
    rate = trials.visual_stim_rate_hz.to_numpy(float)[keep]
    if not np.allclose(firing[keep], np.rint(firing[keep]), atol=1e-6, rtol=0):
        raise ValueError(f"Expected integer spike counts over 1 s in {session}")
    if not set(NEAR).issubset(rate):
        raise ValueError(f"Missing boundary-adjacent rates in {session}")
    metadata = dict(
        session=session,
        subject=subject,
        n_units=len(units),
        n_trials=int(keep.sum()),
        n_eligible=len(keep),
        excluded_trial_nums=trials.trial_num[~keep].astype(int).tolist(),
        n_missing_motion=int((~np.isfinite(motion).all(axis=1)).sum()),
        n_missing_exit=int((~np.isfinite(post_exit)).sum()),
    )
    return units, rate, nuisance, np.rint(firing[keep]), metadata


def session_result(session, video_root):
    units, rate, nuisance, spikes, metadata = session_inputs(session, video_root)
    counts = 2 * np.sqrt(spikes + 3 / 8)
    choice = nuisance[:, 0]
    near = np.isin(rate, NEAR)
    analyses = {}
    for spacing in (2, 4):
        basis, roughness = spline_terms(rate, spacing)
        loss = _validation_loss(rate, nuisance, counts, near, basis, roughness)
        errors, selected = holdout(
            rate, nuisance, counts, NEAR, basis, roughness, loss=loss
        )
        summary = summarize(errors, rate[near], choice[near])
        summary["n_step_selected"] = int(selected.sum())
        if spacing == 2:
            analyses["tuning_example"] = tuning_example(
                rate, nuisance, counts, units, loss
            )
            mean_firing = np.mean(
                [spikes[rate == hz].mean(0) for hz in np.unique(rate[~near])],
                axis=0,
            )
            order = np.lexsort((units.unit_id, units.probe_num, mean_firing))
            analyses["typical_units"] = []
            for percentile in (25, 50, 75):
                rank = round((len(order) - 1) * percentile / 100)
                unit = order[rank]
                curve = tuning_example(rate, nuisance, counts, units, loss, unit=unit)
                curve.update(
                    percentile=percentile, training_spikes_s=float(mean_firing[unit])
                )
                analyses["typical_units"].append(curve)
            # Equal weight to 10 and 14 Hz for each unit's paired test errors.
            per_unit = np.mean(
                [errors[rate[near] == hz].mean(0) for hz in NEAR], axis=0
            )
            ids = units[["probe_num", "unit_id"]].astype(int).to_dict("records")
            summary["units"] = [
                dict(**key, mse=e.tolist(), step_selected=bool(sel))
                for key, e, sel in zip(ids, per_unit, selected, strict=True)
            ]
            flip, welch = step_improvement_tests(errors[:, selected], rate[near])
            for idx, p_flip, p_welch in zip(
                np.flatnonzero(selected), flip, welch, strict=True
            ):
                summary["units"][idx].update(
                    p_flip=float(p_flip), p_welch=float(p_welch)
                )
            all_errors = np.empty((*counts.shape, 3))
            for hz in np.unique(rate):
                single, _ = holdout(rate, nuisance, counts, [hz], basis, roughness)
                all_errors[rate == hz] = single
            analyses["leave_one_rate_out"] = summarize(all_errors, rate, choice)
        analyses[f"joint_{spacing}hz_knots"] = summary
    return dict(
        **metadata,
        mse_order=["controls", "smooth", "smooth_plus_step"],
        **analyses,
    )


def plot(rows):
    with plt.rc_context(FIGURE_STYLE):
        fig, (ax, bx) = plt.subplots(
            1,
            2,
            figsize=(7.1, 3.0),
            layout="constrained",
            gridspec_kw={"width_ratios": [1, 1.65]},
        )
        ax.axvline(0, color="0.6", ls=":", lw=0.9)
        bx.axhline(0, color="0.6", ls=":", lw=0.9)
        bx.axvline(CATEGORY_BOUNDARY_HZ, color="0.8", ls=":", lw=0.8)
        offsets = np.linspace(-0.32, 0.32, len(rows))
        for i, row in enumerate(rows):
            primary = row["joint_2hz_knots"]
            marker = mouse_marker(row["subject"], i)
            ax.hlines(i, *primary["gain_interval"], color="0.6", lw=1)
            ax.plot(primary["gain_pct"], i, marker, color=CONCEPT_COLORS["visual"])
            vals = row["leave_one_rate_out"]["by_rate"]
            bx.scatter(
                [v["rate_hz"] + offsets[i] for v in vals],
                [v["gain_pct"] for v in vals],
                marker=marker,
                facecolors="white",
                edgecolors=CONCEPT_COLORS["visual"],
                s=18,
            )
        ax.set_yticks(range(len(rows)), [r["subject"] for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set(
            xlabel="Reduction in test MSE (%)", title="10 and 14 Hz held out together"
        )
        bx.set(
            xlabel="Held-out flash rate (Hz)",
            ylabel="Reduction in test MSE (%)",
            title="One rate held out at a time",
            xticks=[4, 6, 8, 10, 12, 14, 16, 18, 20],
        )
        fig.supxlabel("Positive values favor adding the category step.", fontsize=8)
        label_panels((ax, bx), x=-0.12)
        output = OUT / "rate_tuning_step"
        fig.savefig(figure_path(output).with_suffix(".pdf"), bbox_inches="tight")
        return save_figure(fig, output)


def _draw_curve(ax, curve):
    colors = [CONCEPT_COLORS["visual"], CONCEPT_COLORS["task"]]
    hz = np.asarray(curve["rate_hz"])
    ax.axvline(CATEGORY_BOUNDARY_HZ, ls=":", lw=0.9, color="0.55")
    (smooth,) = ax.plot(hz, curve["smooth"], color=colors[0], lw=1.8)
    (step,) = ax.plot(hz, curve["smooth_plus_step"], color=colors[1], lw=1.6, ls="--")
    markers = []
    for held in (False, True):
        points = [v for v in curve["observed"] if (v["rate_hz"] in NEAR) == held]
        handle = ax.errorbar(
            [p["rate_hz"] for p in points],
            [p["mean"] for p in points],
            yerr=[p["sem"] or 0 for p in points],
            fmt="o",
            ms=4.4,
            color="0.15",
            mfc="white" if held else "0.15",
            elinewidth=0.8,
            capsize=2,
            zorder=4,
        )
        markers.append(handle)
    return [smooth, step, *markers]


def _curve_legend(fig, handles):
    colors = [CONCEPT_COLORS["visual"], CONCEPT_COLORS["task"]]
    legend = fig.legend(
        handles,
        ["Smooth rate", "Smooth rate + step", "Training mean", "Held-out mean"],
        loc="upper center",
        ncol=4,
        frameon=False,
    )
    for label, color in zip(legend.get_texts()[:2], colors, strict=True):
        label.set_color(color)


def plot_tuning_examples(rows):
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), sharex=True)
        fig.subplots_adjust(
            left=0.13, bottom=0.14, right=0.98, top=0.86, hspace=0.45, wspace=0.26
        )
        handles = []
        for ax, row in zip(axes.flat, rows, strict=True):
            curve = row["tuning_example"]
            handles = _draw_curve(ax, curve)
            ax.set(title=row["subject"], xticks=np.arange(4, 21, 2), xlim=(3.4, 20.6))
        label_panels(axes.flat, x=-0.13)
        fig.supxlabel("Flash rate (Hz)", fontsize=9, y=0.04)
        fig.supylabel(
            "Adjusted response (square-root count scale)", fontsize=9, x=0.035
        )
        _curve_legend(fig, handles)
        output = OUT / "tuning_curves"
        fig.savefig(figure_path(output).with_suffix(".pdf"), bbox_inches="tight")
        return save_figure(fig, output)


def plot_typical_units(rows):
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(len(rows), 3, figsize=(8.1, 7.7), sharex=True)
        fig.subplots_adjust(
            left=0.15, bottom=0.085, right=0.985, top=0.895, hspace=0.43, wspace=0.29
        )
        for i, row in enumerate(rows):
            for j, curve in enumerate(row["typical_units"]):
                ax = axes[i, j]
                handles = _draw_curve(ax, curve)
                ax.set(xlim=(3.4, 20.6), xticks=[4, 8, 12, 16, 20])
                if i == 0:
                    ax.set_title(
                        ["25th percentile", "Median firing", "75th percentile"][j],
                        pad=10,
                    )
                if j == 0:
                    ax.set_ylabel(
                        row["subject"], fontsize=9, fontweight="bold", labelpad=8
                    )
        label_panels(axes.flat, x=-0.075, y=1.0)
        _curve_legend(fig, handles)
        fig.supxlabel("Flash rate (Hz)", fontsize=9, y=0.025)
        fig.supylabel("Adjusted response (square-root count scale)", fontsize=9, x=0.02)
        output = OUT / "typical_tuning_curves"
        fig.savefig(figure_path(output).with_suffix(".pdf"), bbox_inches="tight")
        return save_figure(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video-root", type=Path, default=Path("results/glm"))
    args = parser.parse_args()
    rows = [session_result(session, args.video_root) for session in SESSIONS]
    correct_step_tests(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rate_tuning_step.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    for row in rows:
        print(
            row["subject"],
            row["n_trials"],
            row["joint_2hz_knots"]["gain_pct"],
            flush=True,
        )
    print(plot(rows))
    print(plot_tuning_examples(rows))
    print(plot_typical_units(rows))


if __name__ == "__main__":
    main()
