"""Does V1 firing follow the amount of body movement, in the port and after the exit?

Question: the firing at a flash is higher post-exit than in-port, and the mouse
moves more post-exit. Is the amount of movement the cause? Two tests that keep
the task period the same:

1. In-port flashes only: does the firing at the flash peak change with the
   motion energy just before the flash?
2. Post-exit flashes only: is the firing higher for the half of the flashes
   with more motion energy? Next to it, the change at the exit (post-exit minus
   in-port flashes).

Predictions of 2: if V1 follows the amount of movement, both differences are
above 0; if V1 follows the exit (the null), the second difference is 0.

- Sessions, trials, alignment and exclusions: those of `checks.py` (the four
  sessions of `SESSIONS`). Units: the fitted units with a mean firing rate of
  `in_port_vs_exit.MIN_RATE_HZ` or more, no split by response class. All rates
  are divided by the mean firing rate of the unit.
- Flashes: the windows of `flash_recovery.flash_windows` (-40 to 120 ms, in the
  valid bins). An in-port flash only if its window ends before the center exit;
  a post-exit flash at or after it. The first flash of a trial is not used.
- Motion energy: the total motion energy of the video frames (mean absolute
  frame difference, one camera view; not a running speed). In 1 the mean from
  `MOTION_MS` around the flash, so no movement that the flash causes, z-scored
  over the flashes of the session. In 2 the value at the flash, split at the
  median of the post-exit flashes of the session.
- Peak: ±10 ms around the largest 10-ms bin from 0 to 120 ms, found in one half
  of the trials and measured in the other half (`peaks.split_half_peak`).
- Baseline: the pre-stimulus rate of the unit (-40 to 0 ms before the first
  flash of the trial). It is the same value for all flashes, so it cancels in
  each slope and difference here; it sets only the 0 of the traces. The check
  "40 ms before each flash" takes the rate from -40 to 0 ms of the same flash.

1, in-port: IFI of 120 ms or more. The rate is the spike count divided by
exp(the non-flash terms of the model), each trial with the fold that held it
out; in the port that is the center-entry kernel, so the fall of the firing over
the wait is not read as movement. The window of a unit comes from all the
flashes of the other half of the trials, so no motion-energy group sets it. The
measure is the slope of a line fit over flashes: the change per SD of motion
energy. p of each mouse: the mean slope of its units against `SHUFFLES` shuffles
that move the motion energy of whole trials to other trials with the same
number of flashes (`trial_shuffle`); the units of a mouse share the flashes, so
a test over units would be too optimistic. The null is: the motion energy of a
trial does not go with the firing of that trial. The flashes of one trial share
their motion energy and their trial-level firing, so a shuffle of single
flashes gives a null that is too narrow (until 2026-12-21). A trial with a
number of flashes that no other trial has keeps its own values. Checks: the pre-flash level; the peak
minus the 40 ms before each flash; the IFI group, the time from the center entry
and the time in the session as more predictors (the model has no session
drift); the raw rate with no model; IFI of 160 ms or more only; the peak of the
highest minus that of the lowest fifth, each at its own time.

2, no model, spike counts only: IFI of 160 ms or more. Two groups of flashes are
matched on a grid: a cell with flashes of both groups has the same weight in
both (the smaller of the two counts). Post-exit minus in-port: matched for the
IFI (160, 200 ms or more). More minus less motion energy: matched for the IFI,
the time from the exit (`SINCE_EXIT_S`) and the time in the train (0.1 s). The
peak is found in each group apart. Check "all IFIs": the rule of the figure of
2026-12-11 (IFI 40, 80, 120, 160, 200 ms or more; 0.2 to 0.9 s in the train).
"Expected if firing follows motion energy": the post-exit minus in-port
difference, scaled by the ratio of the two differences in motion energy.

Statistics: the mouse is the sampling unit: the mean over the units of each
mouse, then the mean of the mice ± SEM and the 95% t interval (n - 1 degrees of
freedom). Also the pooled median over units with the hierarchical bootstrap
(mice, then units), to compare with the figures of 2026-12-11.

Writes results/glm/models/<model>/flash_motion_energy.{json,pkl} and, in
figures/glm/models/<model>/, motion_energy_in_port.svg, motion_energy_exit.svg
and motion_energy_predictions.svg (the frame of motion_energy_exit with the
predictions only). `--replot` draws them from the saved values. Run `checks`
first:

    uv run python -m thesis.ephys.analyses.glm.flash_motion_energy
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t as student

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat, fit
from thesis.ephys.analyses.glm.checks import CENTERS_MS, OUT
from thesis.ephys.analyses.glm.flash_recovery import BASELINE, flash_windows
from thesis.ephys.analyses.glm.in_port_vs_exit import MIN_RATE_HZ
from thesis.ephys.analyses.glm.peaks import LAGS_MS, split_half_peak, window_peak
from thesis.ephys.analyses.glm.results import raw_contribution
from thesis.plotting import (
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    hierarchical_interval,
    label_panels,
    mouse_marker,
    save_figure,
)

MOTION_MS = (-100, 0)
SINCE_EXIT_S = (0.1, 0.25)  # edges of the groups of time from the exit
FIFTHS = 5
SPLITS = 50
SHUFFLES = 2000
PRE, PEAK = "firing before the flash", "firing at the flash peak"
LOCAL = "check: peak minus the 40 ms before each flash"
EXIT, MOTION = "post-exit − in-port", "more − less motion energy"
SLOPE_LIMIT, CHANGE_LIMIT = 0.6, 2.0  # display limits; all units are in the statistics
LESS_MORE = ("0.6", "black")  # the fifths; not the period colors


def matched_weights(cell, first, second):
    """Return weights that give each cell the same total in the two groups."""
    weights = [np.zeros(len(cell)), np.zeros(len(cell))]
    for value in np.unique(cell):
        members = [(cell == value) & group for group in (first, second)]
        shared = min(member.sum() for member in members)
        for weight, member in zip(weights, members, strict=True):
            if shared:
                weight[member] = shared / member.sum()
    return weights


def flash_table(prepared, trials, after_exit: bool) -> tuple[pd.DataFrame, np.ndarray]:
    """Return one row for each flash but the first of a trial, and its grid rows."""
    windows, _ = flash_windows(prepared, trials, after_exit=after_exit)
    centers = prepared["relative_centers"]
    keys = [k for k in windows if np.isfinite(k)]
    rows = np.concatenate([np.asarray(windows[k]) for k in keys])
    trial = rows[:, 0] // len(centers)
    in_train = centers[rows[:, np.flatnonzero(LAGS_MS == 0)[0]] % len(centers)]
    start = prepared["alignments"][trial]  # the first flash
    table = pd.DataFrame(
        {
            "trial": trial,
            "ifi": np.repeat([min(k, 5) for k in keys], [len(windows[k]) for k in keys]),
            "in_train": in_train,
            "time": start + in_train,
            "since_entry": start + in_train - trials["center_entry_s"].to_numpy(float)[trial],
            "since_exit": start + in_train - trials["center_exit_s"].to_numpy(float)[trial],
        }
    )  # fmt: skip
    ends = start + centers[rows[:, -1] % len(centers)]
    keep = after_exit | (ends < trials["center_exit_s"].to_numpy(float)[trial])
    return table[keep].reset_index(drop=True), rows[keep]


def motion_energy(root: Path, table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the mean motion energy in `MOTION_MS` and the value at each flash."""
    with np.load(root / "video_me_features.npz", allow_pickle=False) as video:
        times, rows, total = (
            video[k] for k in ("frame_times_s", "frame_trial_row", "total")
        )
    mean, at = np.empty((2, len(table)))
    for i, (trial, time) in enumerate(zip(table["trial"], table["time"], strict=True)):
        t, energy = times[rows == trial], total[rows == trial]
        before = (t >= time + MOTION_MS[0] / 1000) & (t < time + MOTION_MS[1] / 1000)
        mean[i] = energy[before].mean()
        at[i] = np.interp(time, t, energy)
    assert np.isfinite(mean).all() and np.isfinite(at).all(), root
    return mean, at


def held_out_peaks(binned: np.ndarray, trial: np.ndarray) -> np.ndarray:
    """Return the rate of each flash in the peak window of the other half of the trials.

    (flash, bin); the mean over `SPLITS` splits, as `peaks.split_half_peak`.
    """
    names, ids = np.unique(trial, return_inverse=True)
    order = np.random.default_rng(0).random((SPLITS, len(names))).argsort(1).argsort(1)
    total = np.zeros(len(binned))
    for half in (order < len(names) // 2)[:, ids]:
        for found, measured in ((half, ~half), (~half, half)):
            total[measured] += window_peak(
                binned[measured], CENTERS_MS, binned[found].mean(0)[None]
            )
    return total / SPLITS


def trial_shuffle(z: np.ndarray, trial: np.ndarray, rng) -> np.ndarray:
    """Return `z` with the values of each trial moved to a random trial of the same size."""
    _, ids, sizes = np.unique(trial, return_inverse=True, return_counts=True)
    blocks = [np.flatnonzero(ids == i) for i in range(len(sizes))]
    out = np.empty_like(z)
    for size in np.unique(sizes):
        same = np.flatnonzero(sizes == size)
        for source, target in zip(rng.permutation(same), same, strict=True):
            out[blocks[target]] = z[blocks[source]]
    return out


def slopes(z, values, extra=()) -> np.ndarray:
    """Return the slope of each row of `values` (unit, flash) on `z`."""
    design = np.column_stack([np.ones(len(z)), z, *(c - np.mean(c) for c in extra)])
    return np.linalg.lstsq(design, np.transpose(values), rcond=None)[0][1]


def session(model: str, name: str, wanted: dict[int, float]) -> dict:
    """Return the values of each unit of one session; `wanted`: {unit: mean rate}."""
    root = OUT / model / name
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    n_bins = len(prepared["relative_centers"])
    subject, date = name.split("_", 1)
    spikes = pd.read_pickle(
        Path("figures/cache")
        / f"fetch_unit_table_subject-{subject}_session-{date}_unit_criteria_id-1"
        "_stability_param_id-0_include_metrics-False.pkl"
    ).set_index("unit_id")["spike_times_s"]
    records = {
        int(r["unit_id"]): r["folds"]
        for r in fit.load_unit_records(
            root / "all_fit_me/checkpoints", "unit_*_folds.json"
        )
    }
    port, port_rows = flash_table(prepared, trials, after_exit=False)
    post, post_rows = flash_table(prepared, trials, after_exit=True)
    first_rows = np.asarray(flash_windows(prepared, trials)[0][np.inf])

    # 1: in-port flashes.
    used = (port["ifi"] >= 3).to_numpy()
    calm, calm_rows = port[used].reset_index(drop=True), port_rows[used]
    energy = motion_energy(root, calm)[0]
    z = (energy - energy.mean()) / energy.std()
    fifth = np.digitize(z, np.quantile(z, np.linspace(0, 1, FIFTHS + 1)[1:-1]))
    ends = matched_weights(calm["ifi"].to_numpy(), fifth == 0, fifth == FIFTHS - 1)
    long = (calm["ifi"] >= 4).to_numpy()
    trial = calm["trial"].to_numpy()
    predictors = [
        *((calm["ifi"] == k).astype(float) for k in (4, 5)),
        calm["since_entry"],
        calm["time"],
    ]
    metadata = json.loads((root / "common_design_me.json").read_text())
    columns = [
        i for i, n in enumerate(metadata["column_names"]) if not n.startswith("flash_")
    ]
    print(subject, "non-flash terms:", sorted({metadata["column_names"][i].split("_basis")[0] for i in columns}))  # fmt: skip
    scaling = {
        k: np.asarray(metadata[k])[columns] for k in ("training_mean", "training_scale")
    }
    common = np.load(root / "common_design_me.npy", mmap_mode="r", allow_pickle=False)
    folds = fit.trial_folds(len(trials), fit.CV_FOLDS, fit.CV_SEED)

    # 2: the two matched comparisons, with the main and the 2026-12-11 rule.
    flashes = pd.concat([port, post], ignore_index=True)
    all_rows = np.concatenate([port_rows, post_rows])
    after = np.arange(len(flashes)) >= len(port)
    flashes["energy"] = motion_energy(root, flashes)[1]
    train = np.floor(flashes["in_train"] / 0.1 + 1e-6).astype(int)
    since = np.digitize(flashes["since_exit"], SINCE_EXIT_S)
    cell = (flashes["ifi"] + 10 * train + 1000 * since).to_numpy()
    groups, info = {}, {"trials": len(trials)}
    for rule, keep in {
        "main": flashes["ifi"] >= 4,
        "all IFIs": (train >= 2) & (train < 9),
    }.items():
        keep = keep.to_numpy()
        more = flashes["energy"] >= flashes["energy"][after & keep].median()
        more = more.to_numpy()
        for name_, cells, low, high in (
            (EXIT, flashes["ifi"].to_numpy(), ~after & keep, after & keep),
            (MOTION, cell, after & keep & ~more, after & keep & more),
        ):
            pair = matched_weights(cells, low, high)
            groups[rule, name_] = pair
            info[f"{name_}, {rule}"] = {
                "flashes": [int((w > 0).sum()) for w in pair],
                "trials": [int(flashes["trial"][w > 0].nunique()) for w in pair],
                "motion energy": [
                    float(np.average(flashes["energy"], weights=w)) for w in pair
                ],
            }

    # The non-flash columns of the design in each window, and the trial of each.
    calm_x, first_x = (
        np.asarray(common[r.ravel()][:, columns]) for r in (calm_rows, first_rows)
    )
    first_trial = first_rows[:, 0] // n_bins

    def part(x, rows, trial_of, unit):
        """The non-flash terms of the model in each window, held-out folds."""
        out = np.empty(rows.shape)
        for fold, record in enumerate(records[unit]):
            held = np.repeat(folds[trial_of] == fold, rows.shape[1])
            out.ravel()[held] = raw_contribution(
                x[held],
                np.asarray(record["coefficients"])[columns],
                scaling,
                np.arange(len(columns)),
            )
        return out

    out = {}
    for unit, mean_rate in wanted.items():
        assert len(records[unit]) == fit.CV_FOLDS, (name, unit)
        counts = fit.build_unit_counts(
            prepared["alignments"], np.asarray(spikes[unit], dtype=float)
        ) / (dmat.BINWIDTH_S * mean_rate)

        def binned(values):
            return values.reshape(len(values), -1, 10).mean(-1)

        raw = binned(counts[calm_rows])
        rate = binned(counts[calm_rows] * np.exp(-part(calm_x, calm_rows, trial, unit)))
        first = counts[first_rows] * np.exp(
            -part(first_x, first_rows, first_trial, unit)
        )
        peak, before = held_out_peaks(rate, trial), rate[:, BASELINE].mean(1)
        values = {
            "peak": peak,  # one value for each flash
            "before": before,
            "raw peak": held_out_peaks(raw, trial),
            "long peak": held_out_peaks(rate[long], trial[long]),
            "traces": np.array([w @ rate / w.sum() for w in ends])
            - binned(first)[:, BASELINE].mean(),
            "fifths": np.diff(
                [split_half_peak(rate, trial, CENTERS_MS, flash_weight=w) for w in ends]
            )[0],
        }
        windows = binned(counts[all_rows])
        for (rule, name_), pair in groups.items():
            pre = [w @ windows[:, BASELINE].mean(1) / w.sum() for w in pair]
            top = [
                split_half_peak(
                    windows[w > 0],
                    flashes["trial"].to_numpy()[w > 0],
                    CENTERS_MS,
                    flash_weight=w[w > 0],
                )
                for w in pair
            ]
            assert np.isfinite(top).all(), (name, unit, rule, name_)  # one-trial group
            values[rule, name_, PRE] = pre[1] - pre[0]
            values[rule, name_, PEAK] = top[1] - top[0]
        for key, value in values.items():
            out.setdefault(key, []).append(value)
    out = {k: np.asarray(v) for k, v in out.items()}
    z_long = (z[long] - z[long].mean()) / z[long].std()
    result = {
        PEAK: slopes(z, out["peak"]),
        "check: firing before the flash": slopes(z, out["before"]),
        LOCAL: slopes(z, out["peak"] - out["before"]),
        "check: IFI, time from entry, time in session as predictors": slopes(
            z, out["peak"], predictors
        ),
        "check: raw rate, no model": slopes(z, out["raw peak"]),
        "check: IFI 160 ms or more": slopes(z_long, out["long peak"]),
        "check: highest minus lowest fifth, each at its own peak": out["fifths"],
    }
    rng = np.random.default_rng(0)
    shuffled = np.array([trial_shuffle(z, trial, rng) for _ in range(SHUFFLES)])
    info["p_shuffle"] = {}
    for key, values in ((PEAK, out["peak"]), (LOCAL, out["peak"] - out["before"])):
        mean = values.mean(0)  # over units: the slope is linear in the rate
        null = shuffled @ (mean - mean.mean()) / len(z)
        p = (1 + np.sum(np.abs(null) >= abs(result[key].mean()))) / (1 + SHUFFLES)
        info["p_shuffle"][key] = float(p)
    info["in-port flashes"] = len(z)
    sizes = np.unique(np.unique(trial, return_counts=True)[1], return_counts=True)[1]
    info["in-port trials kept in place by the shuffle"] = int((sizes == 1).sum())
    info["in-port trials"] = int(calm["trial"].nunique())
    info["in-port flashes, IFI 160 ms or more"] = int(long.sum())
    info["flashes of the lowest and highest fifth"] = [
        int((fifth == g).sum()) for g in (0, FIFTHS - 1)
    ]
    info["median peak change at mean movement"] = float(np.median(out["peak"].mean(1)))
    return {
        "subject": subject,
        "info": info,
        "z": z,
        "fifth": fifth,
        "traces": out["traces"],
        "slopes": result,
        "changes": {k: v for k, v in out.items() if isinstance(k, tuple)},
    }


def summary(groups, subjects) -> dict:
    """Mean of the mice with SEM and t interval, and the pooled bootstrap median."""
    mice = np.array([np.mean(g) for g in groups])
    sem = mice.std(ddof=1) / np.sqrt(len(mice))
    half = student.ppf(0.975, len(mice) - 1) * sem
    return {
        "mean of the mice": float(mice.mean()),
        "sem": float(sem),
        "t_interval_95": [float(mice.mean() - half), float(mice.mean() + half)],
        "p_t": float(2 * student.sf(abs(mice.mean() / sem), len(mice) - 1)),
        "mean of each mouse": dict(zip(subjects, mice.tolist(), strict=True)),
        "pooled units": hierarchical_interval(groups),
    }


def units_and_mice(axis, groups, subjects, limit, vertical: bool) -> None:
    """Units as light points, each mouse as an open marker, mean of the mice ± SEM."""
    rng = np.random.default_rng(0)
    side = 0.42 if vertical else -0.5

    def draw(value, across, *args, **kw):
        xy = (across, value) if vertical else (value, across)
        axis.plot(*xy, *args, clip_on=False, **kw)

    for index, (values, subject) in enumerate(zip(groups, subjects, strict=True)):
        marker = mouse_marker(subject, index)
        across = rng.uniform(-0.3, 0.3, len(values))
        out = np.abs(values) > limit
        draw(values[~out], across[~out], marker, ms=3.5, color=OBSERVED_COLOR, alpha=0.25, mew=0)  # fmt: skip
        draw(np.clip(values[out], -limit, limit), across[out], marker, ms=4.5, mfc="none", mec=OBSERVED_COLOR, mew=0.6, alpha=0.6)  # fmt: skip
        step = 0.1 * index if vertical else -0.11 * index
        draw(np.mean(values), side + step, marker, ms=8, color="white", mec="0.35", mew=1.4, zorder=5)  # fmt: skip
    mice = [np.mean(g) for g in groups]
    error = {"yerr" if vertical else "xerr": np.std(mice, ddof=1) / np.sqrt(len(mice))}
    at = 0.95 if vertical else -1.1
    xy = (at, np.mean(mice)) if vertical else (np.mean(mice), at)
    axis.errorbar(
        *xy, **error, fmt="o", ms=8, color="black", capsize=4, lw=1.8, zorder=6
    )


def plot_in_port(data, model):
    subjects = [d["subject"] for d in data]
    with plt.rc_context(SLIDE_STYLE):
        figure, (dist, ax, strip) = plt.subplots(
            1, 3, figsize=(12, 5.25), gridspec_kw={"width_ratios": (1.1, 1.5, 0.95)}
        )
        z = np.concatenate([d["z"] for d in data])
        fifth = np.concatenate([d["fifth"] for d in data])
        edges = np.linspace(-2.5, 6, 35)
        assert edges[0] < z.min(), z.min()
        parts = [fifth == 0, (fifth > 0) & (fifth < FIFTHS - 1), fifth == FIFTHS - 1]
        dist.hist(
            [np.clip(z[p], None, edges[-1] - 1e-6) for p in parts],
            bins=edges, stacked=True, color=[LESS_MORE[0], "0.88", LESS_MORE[1]], lw=0,
        )  # fmt: skip
        for group, text, color, y in (
            (0, "least movement\n(lowest fifth)", "0.45", 0.97),
            (FIFTHS - 1, "most movement\n(highest fifth)", "black", 0.78),
        ):
            dist.text(
                0.98, y, f"{text}\n{int((fifth == group).sum())} flashes", color=color,
                transform=dist.transAxes, ha="right", va="top", fontsize=12,
            )  # fmt: skip
        dist.set_xlabel("motion energy before the flash\n(z-score)")
        dist.set_ylabel("in-port flashes")
        for g, color in enumerate(LESS_MORE):
            curves = np.array([d["traces"][:, g].mean(0) for d in data])
            mean, sem = curves.mean(0), curves.std(0, ddof=1) / np.sqrt(len(curves))
            ax.fill_between(CENTERS_MS, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)  # fmt: skip
            ax.plot(CENTERS_MS, mean, color=color, lw=2.4)
        ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1)
        ax.axhline(0, color=REFERENCE_COLOR, lw=0.8)
        ax.text(0.98, 0.97, "least movement", color="0.45", transform=ax.transAxes, ha="right", va="top")  # fmt: skip
        ax.text(0.98, 0.90, "most movement", transform=ax.transAxes, ha="right", va="top")  # fmt: skip
        ax.set_xlim(-40, 120)
        ax.set_ylim(top=0.72)
        ax.set_xticks([0, 50, 100])
        ax.set_xlabel("time from in-port flash (ms)")
        ax.set_ylabel("firing rate minus pre-stimulus\n(÷ mean firing rate)")
        groups = [d["slopes"][PEAK] for d in data]
        units_and_mice(strip, groups, subjects, SLOPE_LIMIT, vertical=True)
        strip.axhline(0, color=REFERENCE_COLOR, ls="--", lw=1)
        strip.set_xlim(-0.4, 1.1)
        strip.set_ylim(-SLOPE_LIMIT, SLOPE_LIMIT)
        strip.set_xticks([0, 0.57, 0.95], ["units", "mice", "mean"])
        strip.set_ylabel(
            "change of firing at the flash peak\nper SD of motion energy (÷ mean firing rate)"
        )
        figure.tight_layout(w_pad=2)
        label_panels([dist, ax, strip], x=-0.2, size=16)
        return save_figure(figure, OUT / model / "motion_energy_in_port")


def prediction(axis, center, style, text, x, ha) -> None:
    """A predicted distribution of units and its center; only illustrative."""
    grid = np.linspace(-CHANGE_LIMIT, CHANGE_LIMIT, 400)
    bell = np.exp(-0.5 * ((grid - center) / 0.35) ** 2)
    axis.plot(grid, 0.35 - 0.65 * bell, ls=style, color="0.35", lw=1.6, zorder=1)
    axis.plot(center, -1.6, "x", ms=9, color="0.35", mew=2, zorder=1)
    axis.text(x, -1.6, text, color="0.35", ha=ha, va="center", fontsize=12)


def plot_exit(data, model, name: str):
    """The 2 x 2 frame with the predictions; with `data`, the units and mice on it."""
    with plt.rc_context(SLIDE_STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(12, 5.25), sharex=True, sharey=True)
        # Not tight_layout: the points at the display limit are not clipped.
        figure.subplots_adjust(
            left=0.17, right=0.98, bottom=0.14, top=0.9, wspace=0.12, hspace=0.25
        )
        for row, comparison in enumerate((EXIT, MOTION)):
            for col, measure in enumerate((PRE, PEAK)):
                axis = axes[row, col]
                axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1)
                if row == 0:
                    prediction(axis, 0.6, "-", "both: above 0", 0.75, "left")
                else:
                    prediction(axis, 0.6, "--", "movement: above 0", 0.75, "left")
                    prediction(axis, 0, "-", "exit: 0", -0.15, "right")
                if data:
                    units_and_mice(
                        axis, [d["changes"]["main", comparison, measure] for d in data],
                        [d["subject"] for d in data], CHANGE_LIMIT, vertical=False,
                    )  # fmt: skip
                axis.set_xlim(-CHANGE_LIMIT, CHANGE_LIMIT)
                axis.set_ylim(0.42, -1.75)
                axis.set_yticks([])
                axis.spines["left"].set_visible(False)
        rows = [("predicted", -1.6)]
        if data:
            rows += [("mean of mice", -1.1), ("mice", -0.66), ("units", -0.36)]
        for text, y in rows:
            axes[0, 0].text(0.08 - CHANGE_LIMIT, y, text, color="0.35", va="center", fontsize=12)  # fmt: skip
        for col, title in enumerate(("before the flash (−40 to 0 ms)", "at the flash peak")):  # fmt: skip
            axes[0, col].set_title(title, pad=12)
            axes[1, col].set_xlabel("difference in firing rate (÷ mean firing rate)")
        axes[0, 0].set_ylabel("post-exit −\nin-port", labelpad=22)
        axes[1, 0].set_ylabel("post-exit only:\nmore − less\nmovement", labelpad=22)
        label_panels(axes.ravel(), x=-0.05, y=1.0, size=16)
        return save_figure(figure, OUT / model / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="M5")
    parser.add_argument("--replot", action="store_true", help="Draw the saved values.")
    args = parser.parse_args()
    saved = OUT / args.model / "flash_motion_energy.pkl"
    if args.replot:
        data = pickle.loads(saved.read_bytes())
    else:
        checks = pickle.loads((OUT / args.model / "checks_units.pkl").read_bytes())
        wanted = {
            d["subject"]: {
                int(u["id"]): u["mean_rate_hz"]
                for u in d["units"]
                if u["mean_rate_hz"] >= MIN_RATE_HZ
            }
            for d in checks
        }
        data = [session(args.model, s, wanted[s.split("_")[0]]) for s in SESSIONS]
        saved.write_bytes(pickle.dumps(data))
    subjects = [d["subject"] for d in data]
    report = {
        "units": {d["subject"]: len(d["traces"]) for d in data},
        "sessions": {d["subject"]: d["info"] for d in data},
        "in-port, change per SD of motion energy": {
            k: summary([d["slopes"][k] for d in data], subjects)
            for k in data[0]["slopes"]
        },
        "matched groups": {
            ", ".join(k): summary([d["changes"][k] for d in data], subjects)
            for k in data[0]["changes"]
        },
    }
    for rule in ("main", "all IFIs"):
        ratio = []
        for d in data:
            (a, b), (c, e) = (
                d["info"][f"{k}, {rule}"]["motion energy"] for k in (EXIT, MOTION)
            )
            ratio.append((e - c) / (b - a))
        report[f"expected if firing follows motion energy, {rule}"] = {
            measure: summary(
                [
                    r * d["changes"][rule, EXIT, measure]
                    for r, d in zip(ratio, data, strict=True)
                ],
                subjects,
            )
            | {"ratio of the motion energy differences": ratio}
            for measure in (PRE, PEAK)
        }
    output = OUT / args.model / "flash_motion_energy.json"
    output.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(plot_in_port(data, args.model))
    print(plot_exit(data, args.model, "motion_energy_exit"))
    print(plot_exit(None, args.model, "motion_energy_predictions"))


if __name__ == "__main__":
    main()
