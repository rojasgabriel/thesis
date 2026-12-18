"""Test where the model gets the larger flash response after the center exit.

Question (Anne, 2026-12-09, on the VSS abstract): the response to a flash is
larger after the center exit than in the port. Does the model get this from a
larger flash kernel after the exit (a larger gain of the flash itself), or
from its other terms?

Comparison: the flash-aligned firing rate of the later flashes in the port
against the flashes at or after the center exit, for three sources that go
through the same measure, paired by unit (the figure draws the first two):

- observed: the recorded spikes.
- model: the held-out prediction of the model M5 (`models.MODELS`), each
  trial from the fold that did not fit it, with the recorded spikes as history
  (`conditional_dispersion.unit_predictions`).
- model, in-port flash kernel after the exit: the same prediction, but each
  flash after the exit gets the kernel that the same fold learned for the
  later flashes in the port. Every other term keeps its weights and the
  recorded spike history. If the response after the exit stays larger than in
  the port, the larger response does not come from the flash kernel.

No new fit. The counterfactual predictions change the log firing rate of the
fold prediction by the difference of the raw term contributions
(`results.raw_contribution`); `check_swap` tests this against the kernel
placed at each flash.

- Sessions, trials, exclusions and the 1-ms grid: those of `fit.py`, for the
  four sessions of `SESSIONS`. Alignment: the flash.
- Flashes: `checks.py` rules. A later flash in the port is used only if
  its window (-40 to 120 ms) ends before the center exit; a flash after the
  exit only if its window is in the valid bins. The first flash of a trial is
  not used. A unit needs `MIN_FLASHES` flashes in each period.
- Units: the flash-excited units (`peaks.load_excited_units`) with a fit, of
  all mice pooled (the main figure): only these have a peak after a flash.
  The sampling unit is the unit. Two more figures and the JSON give the same
  for all units with a mean firing rate of `MIN_RATE_HZ` or more (the rule of
  `in_port_vs_exit.py`) and for the flash-suppressed units
  (`peaks.load_suppressed_units`).
- Measure: firing rate ÷ the mean firing rate of the unit over its scored
  bins, in 10-ms bins. Pre-flash firing rate = the mean from -40 to 0 ms.
  Peak = `peaks.window_peak` (mean from -10 to +10 ms around the center of the
  largest bin from 0 to 120 ms; until 2026-12-17 ±20 ms, from 30 ms). Split
  halves: the window comes from one half of the trials (odd or even) and the
  value from the other half, averaged over the two directions, so the noise of
  one unit does not make its peak read high. Each model has two values: in the
  window of the observed peak (low if the model peaks at another time), and at
  its own peak. If only the first is low, the model misses the time of the
  peak, not its size.
- Baseline: the shared pre-stimulus baseline (Gabriel, 2026-12-17), the mean
  from -40 to 0 ms before the first flash of the trial over all scored trials,
  the same value for both periods (for a model, the same window of its
  prediction). Response = peak minus this baseline; it cancels in post-exit
  minus in-port. The pre-flash firing rate of the same flashes as the baseline
  is in the JSON as a check ("check: 40 ms before each flash"). No baseline is
  subtracted from the drawn traces, so the pre-flash shift stays visible.
- Kernels: those of the final refit of each unit (`results.fitted_kernels`),
  in Δ log firing rate; exp(kernel) is the factor on the firing rate.
- Kernel peak (panel e): `peaks.window_peak` of each unit's kernel, in-port
  against post-exit; error bars: SD of the same peak over the fold fits, on
  both axes. No split halves here (the fold fits share trials), so the peak of
  a noisy kernel reads high. The dashed line is the diagonal (the same peak).
- Statistics: pooled median of the paired unit differences (after exit minus
  in port) with the hierarchical-bootstrap 95% interval (mice, then units;
  `plotting.hierarchical_interval`).
- Time ranges of the two periods (JSON "periods"), over the trials of each
  session: in port = first flash to center exit; after exit = center exit to
  the end of the flash train (1 s after the first flash) or the side port
  entry, the earlier of the two; and the flashes of a trial in each period.

Writes results/glm/models/M5/exit_flash_gain_units.pkl,
results/glm/models/M5/exit_flash_gain.json and
figures/glm/models/M5/exit_flash_gain.svg (also _all.svg and _suppressed.svg):

    THESIS_GLM_MODEL=M5 uv run python -m thesis.ephys.analyses.glm.exit_flash_gain

`--sessions <one> --part <file>` saves the unit values of one session and
`--merge <files>` joins them (one process for each session); `--replot` draws
from the saved unit values. With THESIS_GLM_LINK=softplus it reads the softplus
fits and adds `_softplus` to every output name.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS, STIM_S
from thesis.ephys.analyses.glm import dmat, fit
from thesis.ephys.analyses.glm.conditional_dispersion import unit_predictions
from thesis.ephys.analyses.glm.flash_recovery import (
    BASELINE,
    CENTERS_S,
    MIN_FLASHES,
    flash_windows,
)
from thesis.ephys.analyses.glm.models import OUT
from thesis.ephys.analyses.glm.peaks import (
    load_excited_units,
    load_suppressed_units,
    window_peak,
)
from thesis.ephys.analyses.glm.results import fitted_kernels
from thesis.plotting import (
    CONCEPT_COLORS,
    FIGURE_STYLE,
    MODEL_COLOR,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    hierarchical_interval,
    label_panels,
    save_figure,
    unit_curves,
)

PERIODS = ("in-port", "post-exit")
TERMS = {"in-port": dmat.FLASH_LATER_IN_PORT, "post-exit": dmat.FLASH_POST_EXIT}
SOURCES = ("observed", "model", "in-port flash kernel")
CENTERS_MS = 1000 * CENTERS_S
MIN_RATE_HZ = 2.0  # `in_port_vs_exit.py`: the measure divides by the mean rate
GROUPS = {  # unit group: (label, rule); the first is the main figure
    "excited": ("flash-excited units", lambda u: u["excited"]),
    "all": ("units", lambda u: u["mean_rate_hz"] >= MIN_RATE_HZ),
    "suppressed": ("flash-suppressed units", lambda u: u["suppressed"]),
}
SOURCE_COLORS = (OBSERVED_COLOR, MODEL_COLOR)  # the sources drawn
STRIP_LIMITS = (-1.0, 1.5)  # display only; the statistics use every unit


def term_columns(names, term: str) -> np.ndarray:
    return np.array([i for i, c in enumerate(names) if c.startswith(f"{term}_basis")])


def check_swap(raw_exit, weights, kernel, flash_s, alignments, centers) -> float:
    """Return the largest |swapped contribution - in-port kernel at each flash
    after the exit|, relative to the largest kernel value."""
    step = centers[1] - centers[0]
    got = (raw_exit @ weights).reshape(len(alignments), len(centers))
    expected = np.zeros_like(got)
    start = np.round((flash_s[None] - alignments[:, None] - centers[0]) / step)
    for row, at in zip(*np.nonzero((start > -len(kernel)) & (start < len(centers)))):
        s = int(start[row, at])
        lo, hi = max(s, 0), min(s + len(kernel), len(centers))
        expected[row, lo:hi] += kernel[lo - s : hi - s]
    return float(np.abs(got - expected).max() / np.abs(kernel).max())


def binned_mean(sources, rows) -> np.ndarray:
    """Return the mean of each source over the flashes `rows`, in 10-ms bins."""
    return np.stack([v[rows].mean(0).reshape(-1, 10).mean(-1) for v in sources])


def split_peak(halves: np.ndarray, source: int | None = None) -> np.ndarray:
    """Return the window peak, the window from one half of the trials and the
    value from the other, averaged over the two directions.

    `halves`: units x period x half x source x bins. The window comes from
    `source` for every source, or from each source itself (None).
    """
    pick = halves if source is None else halves[..., source : source + 1, :]
    return window_peak(halves, CENTERS_MS, latency_from=pick[:, :, ::-1]).mean(2)


def session(model: str, name: str) -> dict:
    """Return the flash traces and kernels of each unit of one session."""
    root = OUT / model / name
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    centers, alignments = prepared["relative_centers"], prepared["alignments"]
    n_bins = len(centers)
    exit_s = trials["center_exit_s"].to_numpy(float) - alignments

    port, _ = flash_windows(prepared, trials)
    port = np.concatenate([np.asarray(v) for k, v in port.items() if np.isfinite(k)])
    after, _ = flash_windows(prepared, trials, after_exit=True)
    windows = {
        "in-port": port[centers[port[:, -1] % n_bins] < exit_s[port[:, 0] // n_bins]],
        "post-exit": np.concatenate([np.asarray(v) for v in after.values()]),
    }

    metadata = json.loads((root / "common_design_me.json").read_text())
    if metadata["model"] != model:
        raise ValueError(f"{root} is not a fit of {model}.")
    names = metadata["column_names"]
    mean, scale = (
        np.asarray(metadata[k], float) for k in ("training_mean", "training_scale")
    )
    common = np.load(root / "common_design_me.npy", mmap_mode="r", allow_pickle=False)
    in_port, post = (term_columns(names, TERMS[p]) for p in PERIODS)
    if len(in_port) != len(post):
        raise ValueError(f"{name}: the two flash bases differ.")
    # The raw regressor ÷ the scale of its column (`results.raw_contribution`).
    raw_post = np.asarray(common[:, post]) + mean[post] / scale[post]
    rescale = scale[post] / scale[in_port]

    valid = dmat._valid_bin_mask(prepared)
    parts = fit.cross_validation_partitions(len(alignments), n_bins, valid)
    checkpoints = root / f"all_fit_me{fit.LINK_SUFFIX}/checkpoints"
    folds = {
        int(r["unit_id"]): r["folds"]
        for r in fit.load_unit_records(checkpoints, "unit_*_folds.json")
    }
    final = {
        int(r["unit_id"]): r
        for r in fit.load_unit_records(checkpoints, "unit_*_final.json")
    }
    prestim = (centers >= -0.04 - 1e-9) & (centers < -1e-9)
    assert prestim.sum() == 40, "the 40 ms before the first flash"
    ones = np.ones(dmat.HISTORY_COLUMNS)  # the history kernel is not used
    excited = set(load_excited_units()[name])
    suppressed = set(load_suppressed_units().get(name, []))

    flashes = dmat.flash_events(trials)
    post_flashes = next(
        flashes[mask]
        for term, mask, _ in dmat.flash_classes(trials)
        if term == dmat.FLASH_POST_EXIT
    )
    error, units = None, []
    for unit in unit_predictions(Path("."), name, root):
        uid = unit["unit_id"]
        y, mu = unit["y"].ravel(), unit["mu"].ravel()
        scored = unit["scored"].ravel()
        swap, scale = np.zeros(len(y)), np.ones(len(y))
        eligible = [part for part in parts if y[part["test"]].sum() > 0]
        for part, fold in zip(eligible, folds[uid], strict=True):
            test, coef = part["test"], np.asarray(fold["coefficients"])
            scale[test] = fold.get("softplus_scale", 1.0)
            swap[test] = raw_post[test] @ (coef[in_port] * rescale - coef[post])
        scale_y = y[scored].mean()
        # exp link: mu * exp(swap); the same on the scale of any link.
        rates = (y, mu, fit.inverse_link(fit.link(mu, scale) + swap, scale))
        sources = [v / scale_y for v in rates]
        kernels = fitted_kernels(final[uid], metadata, ones)
        before = scored.reshape(-1, n_bins)[:, prestim].all(1)
        values = {
            "id": uid,
            "excited": uid in excited,
            "suppressed": uid in suppressed,
            "mean_rate_hz": scale_y / dmat.BINWIDTH_S,
            "prestim": np.array(
                [v.reshape(-1, n_bins)[before][:, prestim].mean() for v in sources]
            ),
            "kernel": {p: kernels[TERMS[p]][1] for p in PERIODS},
            "kernel_ms": kernels[TERMS["in-port"]][0],
            "kernel_folds": {  # the kernel of each cross-validation fold fit
                p: np.stack(
                    [
                        fitted_kernels(
                            {**final[uid], "coefficients": f["coefficients"]},
                            metadata,
                            ones,
                        )[TERMS[p]][1]
                        for f in folds[uid]
                    ]
                )
                for p in PERIODS
            },
        }
        for period, rows in windows.items():
            rows = rows[scored[rows].all(1)]
            values["flashes", period] = len(rows)
            if len(rows) < MIN_FLASHES:
                values["trace", period] = np.full(
                    (len(sources), len(CENTERS_MS)), np.nan
                )
                continue
            values["trace", period] = binned_mean(sources, rows)
            odd = rows[:, 0] // n_bins % 2 == 1  # the halves are trials, not flashes
            if min(odd.sum(), (~odd).sum()) == 0:
                raise ValueError(f"{name} unit {uid}: no {period} flash in one half.")
            values["halves", period] = np.stack(
                [binned_mean(sources, rows[half]) for half in (~odd, odd)]
            )
        if error is None:  # one unit of the session
            coef = np.asarray(final[uid]["coefficients"])
            error = check_swap(
                raw_post,
                coef[in_port] * rescale,
                kernels[TERMS["in-port"]][1],
                post_flashes,
                alignments,
                centers,
            )
            if error > 1e-4:
                raise ValueError(f"{name}: swapped kernel and design differ: {error}")
        units.append(values)

    first = alignments
    exits = trials["center_exit_s"].to_numpy(float)
    side = trials["response_port_entry_s"].to_numpy(float)
    times = [np.asarray(t, float) for t in trials["stim_pulse_times_s"]]
    return {
        "subject": name.split("_")[0],
        "units": units,
        "check": error,
        "in_port_s": exits - first,
        "after_exit_s": np.clip(np.minimum(first + STIM_S, side) - exits, 0, None),
        "flashes_in_port": np.array([(t < e).sum() for t, e in zip(times, exits)]),
        "flashes_after_exit": np.array([(t >= e).sum() for t, e in zip(times, exits)]),
    }


def measures(data, group: str) -> dict:
    """Return the values of the units of one group, one array for each mouse.

    "trace": units x period x source x bins; "pre" (40 ms before each flash),
    "response" (window of the observed peak), "response_own" (window of the own
    peak of each source) and "response_check" ("response" from "pre", not from
    the pre-stimulus baseline): units x period x source; "kernel": units x period x lags; "kernel_peak" and
    "kernel_peak_sd" (over the fold fits): units x period.
    """
    rule = GROUPS[group][1]
    out = {
        k: []
        for k in (
            "trace",
            "pre",
            "response",
            "response_own",
            "response_check",
            "kernel",
            "kernel_peak",
            "kernel_peak_sd",
        )
    }
    for d in data:
        units = [
            u
            for u in d["units"]
            if rule(u) and all(np.isfinite(u["trace", p]).all() for p in PERIODS)
        ]
        trace = np.stack([[u["trace", p] for p in PERIODS] for u in units])
        pre = trace[..., BASELINE].mean(-1)
        halves = np.stack([[u["halves", p] for p in PERIODS] for u in units])
        prestim = np.stack([u["prestim"] for u in units])[:, None]
        peak = split_peak(halves, source=0)
        out["trace"].append(trace)
        out["pre"].append(pre)
        out["response"].append(peak - prestim)
        out["response_own"].append(split_peak(halves) - prestim)
        out["response_check"].append(peak - pre)
        kernel = np.stack([[u["kernel"][p] for p in PERIODS] for u in units])
        folds = np.stack([[u["kernel_folds"][p] for p in PERIODS] for u in units])
        lags = units[0]["kernel_ms"]
        out["kernel"].append(kernel)
        out["kernel_peak"].append(window_peak(kernel, lags))
        out["kernel_peak_sd"].append(window_peak(folds, lags).std(-1))
    out["subjects"] = [d["subject"] for d in data]
    return out


def report(model: str, data) -> dict:
    """Return the statistics of every unit group and the times of the periods."""
    stats = {
        "model": model,
        "min_mean_rate_hz_of_all": MIN_RATE_HZ,
        "measure": "firing rate ÷ unit mean firing rate; response = split-half "
        "window peak (0 to 120 ms, window of the observed peak) minus the "
        "pre-stimulus baseline (-40 to 0 ms before the first flash)",
        "swap_check_relative_error": {d["subject"]: d["check"] for d in data},
        "periods": {},
    }
    for d in data:
        stats["periods"][d["subject"]] = {
            "trials": len(d["in_port_s"]),
            "in_port_s_5_50_95": np.percentile(d["in_port_s"], [5, 50, 95]).tolist(),
            "after_exit_s_5_50_95": np.percentile(
                d["after_exit_s"], [5, 50, 95]
            ).tolist(),
            "flashes_in_port_median": float(np.median(d["flashes_in_port"])),
            "flashes_after_exit_median": float(np.median(d["flashes_after_exit"])),
        }
    pooled = {
        k: np.concatenate([d[k] for d in data]) for k in ("in_port_s", "after_exit_s")
    }
    stats["periods"]["all trials"] = {
        "trials": len(pooled["in_port_s"]),
        "in_port_s_5_50_95": np.percentile(pooled["in_port_s"], [5, 50, 95]).tolist(),
        "after_exit_s_5_50_95": np.percentile(
            pooled["after_exit_s"], [5, 50, 95]
        ).tolist(),
    }
    for group in GROUPS:
        m = measures(data, group)
        entry = {
            "units_of_each_mouse": ", ".join(
                f"{s} {len(v)}" for s, v in zip(m["subjects"], m["pre"], strict=True)
            )
        }
        for key, name in (
            ("pre", "pre_flash"),
            ("response", "response"),
            ("response_own", "response at the own peak"),
            ("response_check", "response (check: 40 ms before each flash)"),
        ):
            values = np.concatenate(m[key])
            for i, source in enumerate(SOURCES):
                entry[f"{name}, {source}"] = {
                    "mean_in_port": float(values[:, 0, i].mean()),
                    "mean_after_exit": float(values[:, 1, i].mean()),
                    "after_exit_minus_in_port": hierarchical_interval(
                        [v[:, 1, i] - v[:, 0, i] for v in m[key]]
                    ),
                }
        entry["response after exit, model minus in-port flash kernel"] = (
            hierarchical_interval([v[:, 1, 1] - v[:, 1, 2] for v in m["response"]])
        )
        kernels = np.concatenate(m["kernel"]).mean(0)
        entry["kernel_peak_of_mean, in port | after exit"] = kernels.max(-1).tolist()
        entry["kernel_peak, post-exit minus in-port"] = hierarchical_interval(
            [k[:, 1] - k[:, 0] for k in m["kernel_peak"]]
        )
        peak = np.concatenate(m["kernel_peak"])
        entry["kernel_peak, correlation in-port vs post-exit"] = float(
            np.corrcoef(peak.T)[0, 1]
        )
        entry["kernel_mean_0_150_ms, after exit minus in port"] = hierarchical_interval(
            [k[:, 1].mean(-1) - k[:, 0].mean(-1) for k in m["kernel"]]
        )
        stats[group] = entry
    return stats


def end_labels(axis, items, x) -> None:
    """Write a label right of each line end, moved apart so that they do not touch.

    `items`: (y of the line end, text, color).
    """
    low, high = axis.get_ylim()
    last = -np.inf
    for y, text, color in sorted(items):
        last = max(y, last + 0.09 * (high - low))
        axis.text(x, last, text, color=color, va="center", ha="left", fontsize=7)


def strip(axis, position, groups, color) -> tuple[dict, int]:
    """Draw the units of all mice in one column and the pooled median.

    A value past `STRIP_LIMITS` is an open circle at the edge and stays in the
    statistics. Returns the statistics and the number of values at the edge.
    """
    values = np.concatenate(groups)
    x = position + np.random.default_rng(0).uniform(-0.17, 0.17, len(values))
    inside = (values >= STRIP_LIMITS[0]) & (values <= STRIP_LIMITS[1])
    axis.scatter(x[inside], values[inside], s=6, color=color, alpha=0.3, lw=0)
    axis.scatter(
        x[~inside],
        np.clip(values[~inside], *STRIP_LIMITS),
        s=9,
        facecolor="white",
        edgecolor=color,
        lw=0.6,
        clip_on=False,
    )
    stats = hierarchical_interval(groups)
    low, high = stats["interval_95"]
    axis.errorbar(
        position,
        stats["median"],
        yerr=[[stats["median"] - low], [high - stats["median"]]],
        fmt="o",
        ms=5,
        color="black",
        elinewidth=1.3,
        capsize=3,
        zorder=4,
    )
    return stats, int((~inside).sum())


def plot(data, group: str):
    m = measures(data, group)
    units = sum(len(v) for v in m["pre"])
    lags = data[0]["units"][0]["kernel_ms"]
    with plt.rc_context(FIGURE_STYLE):
        figure = plt.figure(figsize=(9.6, 6.6), layout="constrained")
        top, bottom = figure.subfigures(2, 1)
        rate_port, rate_exit = top.subplots(1, 2, sharex=True)
        strip_axis, kernel_axis, peak_axis = bottom.subplots(
            1, 3, width_ratios=(0.8, 1.1, 1)
        )
        axes = [rate_port, rate_exit, strip_axis, kernel_axis, peak_axis]
        # a, b: the flash-aligned firing rate of each period.
        for i, (axis, period) in enumerate(zip((rate_port, rate_exit), PERIODS)):
            labels = []
            for source in (1, 0):
                curve = unit_curves(
                    axis,
                    CENTERS_MS,
                    [t[:, i, source] for t in m["trace"]],
                    SOURCE_COLORS[source],
                )
                labels.append((curve[-1], SOURCES[source], SOURCE_COLORS[source]))
            axis.set_title(period, fontsize=8)
            axis.set_xlabel("time from flash (ms)")
        rate_exit.sharey(rate_port)
        end_labels(rate_exit, labels, CENTERS_MS[-1] + 6)
        rate_port.set_ylabel("firing rate (÷ mean), mean ± SEM")
        rate_port.text(
            0.03,
            0.97,
            f"{units} {GROUPS[group][0]}, {len(data)} mice",
            transform=rate_port.transAxes,
            va="top",
            fontsize=7,
        )
        # d: the two flash kernels.
        labels = []
        for i, (period, style) in enumerate(zip(PERIODS, ("-", "--"))):
            curve = unit_curves(
                kernel_axis,
                lags,
                [k[:, i] for k in m["kernel"]],
                CONCEPT_COLORS["visual"],
            )
            kernel_axis.lines[-1].set(ls=style)
            mark = "— " if style == "-" else "-- "
            labels.append((curve[-1], mark + period, CONCEPT_COLORS["visual"]))
        end_labels(kernel_axis, labels, lags[-1] + 5)
        kernel_axis.axhline(0, color=REFERENCE_COLOR, lw=0.8, ls="--", zorder=0)
        kernel_axis.set_xlabel("time from flash (ms)")
        kernel_axis.set_ylabel("flash kernel (Δ log firing rate)")
        kernel_axis.set_title("flash kernels", fontsize=8)
        for axis in (rate_port, rate_exit, kernel_axis):
            axis.axvline(0, color=REFERENCE_COLOR, lw=0.8, ls="--", zorder=0)
        # e: the kernel peak of each unit, ± SD over the fold fits.
        peak = np.concatenate(m["kernel_peak"])
        spread = np.concatenate(m["kernel_peak_sd"])
        color = CONCEPT_COLORS["visual"]
        peak_axis.errorbar(
            *peak.T,
            xerr=spread[:, 0],
            yerr=spread[:, 1],
            fmt="o",
            ms=3,
            color=color,
            alpha=0.6,
            elinewidth=0.5,
        )
        low, high = min((peak - spread).min(), 0), (peak + spread).max()
        limits = (low - 0.05 * (high - low), high + 0.05 * (high - low))
        peak_axis.set(xlim=limits, ylim=limits, aspect="equal")
        peak_axis.axline((0, 0), slope=1, color=REFERENCE_COLOR, lw=0.8, ls="--")
        peak_axis.set_xlabel("in-port kernel peak\n(Δ log firing rate)")
        peak_axis.set_ylabel("post-exit kernel peak\n(Δ log firing rate)")
        peak_axis.set_title("flash kernel peak", fontsize=8)
        # c: the change of the response of each unit.
        edge = 0
        shown = (("response", 0), ("response", 1), ("response_own", 1))
        for i, (key, source) in enumerate(shown):
            _, n = strip(
                strip_axis,
                i,
                [v[:, 1, source] - v[:, 0, source] for v in m[key]],
                SOURCE_COLORS[source],
            )
            edge += n
        strip_axis.axhline(0, color=REFERENCE_COLOR, lw=0.8, ls="--", zorder=0)
        strip_axis.set(ylim=STRIP_LIMITS, xlim=(-0.6, len(shown) - 0.4))
        strip_axis.set_xticks(
            range(len(shown)),
            ["observed", "model,\nobserved\npeak time", "model,\nown\npeak"],
            fontsize=7,
        )
        strip_axis.set_ylabel("flash response (÷ mean)\npost-exit − in-port")
        strip_axis.set_title("change of the\nflash response", fontsize=8)
        if edge:
            strip_axis.text(
                0,
                -0.3,
                f"open circles: {edge} values past the axis,\nkept in the statistics",
                transform=strip_axis.transAxes,
                ha="left",
                va="top",
                fontsize=6.5,
            )
        label_panels(axes, x=-0.25)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sessions", nargs="+", default=SESSIONS)
    parser.add_argument("--part", type=Path, help="only save the unit values here")
    parser.add_argument(
        "--merge", type=Path, nargs="+", help="unit values saved with --part"
    )
    parser.add_argument(
        "--replot", action="store_true", help="draw from the saved unit values"
    )
    args = parser.parse_args()
    model = dmat.MODEL
    if model is None:
        raise SystemExit("Set THESIS_GLM_MODEL to a model of models.MODELS.")
    cache = OUT / model / f"exit_flash_gain{fit.LINK_SUFFIX}_units.pkl"
    if args.replot:
        data = pickle.loads(cache.read_bytes())
    elif args.merge:
        data = [d for path in args.merge for d in pickle.loads(path.read_bytes())]
    else:
        data = [session(model, name) for name in args.sessions]
    if args.part:
        args.part.write_bytes(pickle.dumps(data))
        return
    cache.write_bytes(pickle.dumps(data))
    stats = report(model, data)
    output = OUT / model / f"exit_flash_gain{fit.LINK_SUFFIX}.json"
    output.write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(output)
    for group in GROUPS:
        name = f"exit_flash_gain{fit.LINK_SUFFIX}" + (
            "" if group == "excited" else f"_{group}"
        )
        print(save_figure(plot(data, group), OUT / model / name))


if __name__ == "__main__":
    main()
