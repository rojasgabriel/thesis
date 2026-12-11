"""Power to detect a known category step with the recorded trial counts and rate grid.

One simulation is one unit drawn uniformly from the non-noise single- and
multi-units with estimable residual variance in a session. Use the original
0–1 s count from the first flash, no baseline subtraction, non-boundary choice
trials, complete exit and motion covariates, and the original trial design.
Fit each unit's smooth-only mean on training rates. Remove each training rate's
mean residual, then bootstrap these pooled within-rate residuals independently
onto every trial. On the stabilized count scale, elevate one category (random
direction) by a multiple of the unit's bootstrap noise SD. The simulation
models transformed responses and does not synthesize integer spikes.

Refit the full nested comparison, including step selection, and score on the
jointly held-out 10 and 14 Hz trials. Report unconditional per-unit detection
for a prespecified unit, a sparse threshold (0.05/observed family size), and a
10%-prevalence sensitivity analysis. For the latter, sample independent unit
outcomes from each session's empirical signal and null simulations, keeping
the real session population sizes. In every synthetic population apply BH
to training-selected units only. This sensitivity analysis assumes independent
units and independent trial residuals. Sampling unit for generalization is mouse.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses import rate_tuning_step as tuning
from thesis.plotting import FIGURE_STYLE, figure_path, label_panels, save_figure

OUT = Path("results/category_step_power")
SIZES = np.array([0, 0.5, 1, 2, 3, 4])
REPEATS = 2048


def simulate(session, video_root):
    _, rate, nuisance, spikes, info = tuning.session_inputs(session, video_root)
    response = 2 * np.sqrt(spikes + 3 / 8)
    near = np.isin(rate, tuning.NEAR)
    train = ~near
    basis, rough = tuning.spline_terms(rate, 2)
    loss = tuning._validation_loss(rate, nuisance, response, near, basis, rough)
    smooth = loss[: len(tuning.CURVATURE)].argmin(0)
    pred, _ = tuning._path_predictions(
        train, slice(None), rate, nuisance, basis, rough, response
    )
    baseline = pred[smooth, :, np.arange(len(smooth))].T
    residual = (response - baseline)[train]
    for hz in np.unique(rate[train]):
        mask = rate[train] == hz
        residual[mask] -= residual[mask].mean(0)
    sigma = residual.std(0)
    eligible = np.flatnonzero(sigma > 1e-8)
    rng = np.random.default_rng(20261208 + SESSIONS.index(session))
    unit = rng.choice(eligible, REPEATS)
    # Reuse each draw's baseline, residuals and direction across the effect sizes.
    noise = residual[rng.integers(len(residual), size=(len(rate), REPEATS)), unit]
    raised = (rate[:, None] > tuning.CATEGORY_BOUNDARY_HZ) == rng.integers(
        2, size=REPEATS
    )
    selected = np.zeros((len(SIZES), REPEATS), bool)
    p = np.ones(selected.shape)
    for k, size in enumerate(SIZES):
        for start in range(0, REPEATS, 256):
            batch = slice(start, start + 256)
            idx = unit[batch]
            y = (
                baseline[:, idx]
                + noise[:, batch]
                + size * raised[:, batch] * sigma[idx]
            )
            errors, keep = tuning.holdout(rate, nuisance, y, tuning.NEAR, basis, rough)
            selected[k, batch] = keep
            if keep.any():
                values, _ = tuning.step_improvement_tests(
                    errors[:, keep], rate[near], seed=start
                )
                p[k, np.flatnonzero(keep) + start] = values
        print(session, size, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / f"{session}.npz",
        p=p,
        selected=selected,
        sizes=SIZES,
        n_units=info["n_units"],
        n_eligible=len(eligible),
        n_test=near.sum(),
        n_by_rate=[np.count_nonzero(rate == hz) for hz in tuning.NEAR],
        sigma_median=np.median(sigma[eligible]),
    )


def mixed_population(data, size_index, rng):
    """BH recovery when 10% of each mouse's units have the planted effect."""
    recovered = np.zeros(len(data), int)
    any_discovery = 0
    signals = [round(0.10 * int(d["n_units"])) for d in data]
    for _ in range(400):
        active, values, true_p = [], [], []
        for d, n_true in zip(data, signals, strict=True):
            for effect, n in [(size_index, n_true), (0, int(d["n_units"]) - n_true)]:
                draw = rng.integers(d["p"].shape[1], size=n)
                pv, selected = d["p"][effect, draw], d["selected"][effect, draw]
                values.append(pv)
                active.append(selected)
            true_p.append(values[-2])
        ordered = np.sort(np.concatenate(values)[np.concatenate(active)])
        passed = ordered[
            ordered <= 0.05 * np.arange(1, len(ordered) + 1) / max(1, len(ordered))
        ]
        if passed.size:
            any_discovery += 1
            recovered += [np.count_nonzero(p <= passed[-1]) for p in true_p]
    return recovered / (400 * np.asarray(signals)), any_discovery / 400


def summary(observed):
    data = [dict(np.load(OUT / f"{session}.npz")) for session in SESSIONS]
    real = json.loads(observed.read_text())
    family = sum(r["joint_2hz_knots"]["n_step_selected"] for r in real)
    if [r["session"] for r in real] != list(SESSIONS):
        raise ValueError("Observed and simulated sessions must match.")
    rng = np.random.default_rng(3924)
    mixed_runs = [mixed_population(data, k, rng) for k in range(len(SIZES))]
    mixed = np.stack([recovery for recovery, _ in mixed_runs])
    rows = []
    for i, (d, session) in enumerate(zip(data, SESSIONS, strict=True)):
        rows.append(
            dict(
                mouse=session.split("_")[0],
                test_counts=d["n_by_rate"].tolist(),
                n_units=int(d["n_units"]),
                eligible=int(d["n_eligible"]),
                median_noise_sd=float(d["sigma_median"]),
                selection=d["selected"].mean(1).tolist(),
                nominal=(d["p"] <= 0.05).mean(1).tolist(),
                sparse=(d["p"] <= 0.05 / family).mean(1).tolist(),
                ten_percent=mixed[:, i].tolist(),
            )
        )
    (OUT / "power.json").write_text(
        json.dumps(
            dict(
                replicates=REPEATS,
                sizes=SIZES.tolist(),
                observed_family=family,
                ten_percent_any_discovery=[
                    any_discovery for _, any_discovery in mixed_runs
                ],
                mice=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(7, 4.8), sharex=True, sharey=True)
        fig.subplots_adjust(
            left=0.12, right=0.98, top=0.84, bottom=0.14, hspace=0.44, wspace=0.18
        )
        for ax, row in zip(axes.flat, rows, strict=True):
            for key, label, color, marker in [
                ("nominal", "Prespecified unit", "#0072B2", "o"),
                ("ten_percent", "10% carry a step (BH)", "#009E73", "^"),
                ("sparse", "Isolated step", "#D55E00", "s"),
            ]:
                ax.plot(
                    SIZES,
                    100 * np.array(row[key]),
                    color=color,
                    marker=marker,
                    ms=3,
                    label=label,
                )
            ax.set(
                title=f"{row['mouse']}  ·  {sum(row['test_counts'])} test trials",
                ylim=(-3, 103),
                xticks=[0, 1, 2, 3, 4],
                yticks=[0, 25, 50, 75, 100],
            )
        fig.supxlabel(
            "Planted category jump (within-unit noise SD)", fontsize=9, y=0.025
        )
        fig.supylabel("Steps detected (%)", fontsize=9, x=0.025)
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="upper center",
            ncol=3,
            frameon=False,
            labelcolor="linecolor",
        )
        label_panels(axes.flat)
        output = OUT / "power"
        fig.savefig(figure_path(output).with_suffix(".pdf"), bbox_inches="tight")
        save_figure(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", choices=SESSIONS)
    parser.add_argument("--video-root", type=Path, default=Path("results/glm"))
    parser.add_argument(
        "--observed", type=Path, default=tuning.OUT / "rate_tuning_step.json"
    )
    args = parser.parse_args()
    if args.session:
        simulate(args.session, args.video_root)
    else:
        summary(args.observed)


if __name__ == "__main__":
    main()
