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


def holdout(rate, nuisance, counts, test_rates, basis, roughness):
    """Select both models without any trial from the outer held-out rates."""
    test = np.isin(rate, test_rates)
    train = ~test
    if not test.any() or np.unique(rate[train]).size < 4:
        raise ValueError(f"Insufficient rates for holdout {test_rates}")
    loss = np.zeros((len(STEP_PENALTIES) * len(CURVATURE), counts.shape[1]))
    for inner_rate in np.unique(rate[train]):
        val = rate == inner_rate
        pred, _ = _path_predictions(
            train & ~val, val, rate, nuisance, basis, roughness, counts
        )
        loss += ((pred - counts[val]) ** 2).mean(axis=1)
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


def session_result(session, video_root):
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
    counts = 2 * np.sqrt(np.rint(firing[keep]) + 3 / 8)
    if not set(NEAR).issubset(rate):
        raise ValueError(f"Missing boundary-adjacent rates in {session}")
    near = np.isin(rate, NEAR)
    analyses = {}
    for spacing in (2, 4):
        basis, roughness = spline_terms(rate, spacing)
        errors, selected = holdout(rate, nuisance, counts, NEAR, basis, roughness)
        summary = summarize(errors, rate[near], choice[near])
        summary["n_step_selected"] = int(selected.sum())
        if spacing == 2:
            # Equal weight to 10 and 14 Hz for each unit's paired test errors.
            per_unit = np.mean(
                [errors[rate[near] == hz].mean(0) for hz in NEAR], axis=0
            )
            ids = units[["probe_num", "unit_id"]].astype(int).to_dict("records")
            summary["units"] = [
                dict(**key, mse=e.tolist(), step_selected=bool(sel))
                for key, e, sel in zip(ids, per_unit, selected, strict=True)
            ]
            all_errors = np.empty((*counts.shape, 3))
            for hz in np.unique(rate):
                single, _ = holdout(rate, nuisance, counts, [hz], basis, roughness)
                all_errors[rate == hz] = single
            analyses["leave_one_rate_out"] = summarize(all_errors, rate, choice)
        analyses[f"joint_{spacing}hz_knots"] = summary
    return dict(
        session=session,
        subject=subject,
        n_units=len(units),
        n_trials=int(keep.sum()),
        n_eligible=len(keep),
        excluded_trial_nums=trials.trial_num[~keep].astype(int).tolist(),
        n_missing_motion=int((~np.isfinite(motion).all(axis=1)).sum()),
        n_missing_exit=int((~np.isfinite(post_exit)).sum()),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video-root", type=Path, default=Path("results/glm"))
    args = parser.parse_args()
    rows = [session_result(session, args.video_root) for session in SESSIONS]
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


if __name__ == "__main__":
    main()
