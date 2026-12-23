"""Explain how V1 flash responses change at the center exit.

Question: when flash peaks are larger after the exit, what changes?
How much of that is a gain on all activity (state), how much is the gap from
the flash before (adaptation), and what is left for the first flash after the
exit?

Comparison: observed responses, and the held-out GLM as a reference; no new
fit. Each flash is grouped by period and rank (in port; the first flash at or
after the exit; later flashes after the exit) and by the gap from the flash
before (`GAPS`). The first flash of a trial (no flash before) is the
unadapted reference. Short-gap flashes (`dmat.short_gap_s()` or less) are
left out: the response to the flash before falls into their windows.

- Trials, alignment and bins: the completed trials of the GLM on its 1-ms
  grid; a window must lie fully inside the valid interval.
- Measures, per unit and group, from the trial mean in 10-ms bins: the rate
  before the flash (mean from -40 to 0 ms), the peak above it (since
  2026-11-15 `peaks.window_peak`: the mean over ±10 ms around the largest bin
  from 0 to 120 ms, minus that rate; before, the largest bin), and the model
  miss (observed peak minus
  the mean peak of `DRAWS` Poisson draws of the held-out model rate of the
  same bins, which carries the same noise bias). Values are divided by the
  mean observed rate of the unit over all valid bins. Latency: the peak bin of
  the pooled mean trace. The rate before each flash, not the pre-stimulus
  baseline (Gabriel, 2026-12-17), is used on purpose: the gain test (panel c)
  needs the level before the flash and the peak above it as two measures. For
  the first flash of a trial the rate before it is the pre-stimulus rate.
- Gain test (panel c): for an after-exit group at a gap, the peak and the
  rate before the flash, each over the in-port value at the same gap. A pure
  gain on all activity puts the point on the identity line. The report says
  if the interval of the in-port peak (or dip) includes 0; then the ratios of
  that gap are not stable.
- Group (`--group`): "excited" (default), the flash-excited units of
  `flash_excited_units.json` (`peaks.excited_units`); "flash-suppressed", the units whose
  flash weights are below 0 (`flash_weight_check.json`, weight + 1.96 SE < 0),
  with the dip (the rate before the flash minus the mean over ±10 ms around
  the smallest bin from 0 to 120 ms) in place of the peak; outputs with
  `_flash_suppressed`.
- Units: the units of the group,
  pooled over eligible mice in each group. Intervals: hierarchical bootstrap (mice, then units),
  95%; ratios are of pooled means. The sampling unit is the unit.
- Talk figure (`exit_flash_relative`): the pooled flash PSTH of each group
  divided by its own pooled rate before the flash (1 = that rate), one row per
  gap class (50-100 and 100-200 ms); bands are hierarchical bootstrap 95%.
  Under one gain on all activity the curves of a row lie on each other. The
  report also gives, per after-exit group and gap, the growth of the peak over
  the growth of the rate before it; the talk figure `exit_flash_beyond_gain`
  draws it (1 = one gain on all activity), with its hierarchical bootstrap
  95% interval.
- Panels: a, flash peak by gap; b, latency by gap; c, the gain test; d, the
  model miss by gap. No axis limit hides a point. A ratio whose in-port peak
  (or dip) interval includes 0 is not drawn in c or in
  `exit_flash_beyond_gain` (Gabriel, 2026-11-15: with the window peak the
  in-port response at 50-100 ms is about 0, and its ratios run to ±150); a
  note in each figure names it, and its value stays in the JSON.

The script writes `exit_flash_responses.svg`, `exit_flash_relative.svg` and
`exit_flash_beyond_gain.svg` (figures/glm) and
`exit_flash_responses.json` (results/glm).

    THESIS_CACHE_DIR=figures/cache nice -n 10 uv run python -m \\
        thesis.ephys.analyses.glm.exit_flash_responses
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.ephys.analyses.glm import dmat, peaks
from thesis.ephys.analyses.glm.fit import (
    build_unit_counts,
    cross_validation_partitions,
    load_unit_records,
)
from thesis.ephys.analyses.glm.flash_kernels import SESSIONS
from thesis.ephys.analyses.glm.peaks import LAGS_MS
from thesis.ephys.analyses.glm.results import raw_contribution
from thesis.ephys.units import fetch_unit_table
from thesis.plotting import (
    FIGURE_STYLE,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    label_panels,
    save_figure,
)

OUT = Path("results/glm")
GAPS = ((0.05, 0.1), (0.1, 0.2), (0.2, np.inf))
GAP_LABELS = ("50–100", "100–200", "200+")
# The gap in the gain test (panel c) is the dot size: a larger dot, a longer gap.
# Shapes are kept for the mice (`plotting.MOUSE_MARKERS`).
SIZES = (3.5, 5.5, 7.5)
GROUPS = ("in port", "later after exit", "1st after exit")
# The period colors (`PERIOD_COLORS`): in port the task color, after the exit
# the motion color; the first flash after the exit a dark shade of it.
COLORS = {
    "in port": PERIOD_COLORS["in port"],
    "later after exit": PERIOD_COLORS["after exit"],
    "1st after exit": "#005A43",
}
FIRST = "first of trial"
DRAWS = 30
SEED = 6
BOOTSTRAPS = 2000
MIN_FLASHES = 12
CENTERS_S = (LAGS_MS.reshape(-1, 10).mean(-1) + 0.5) / 1000
BASELINE = (CENTERS_S >= -0.04) & (CENTERS_S < 0)
PEAK = (CENTERS_S >= 0) & (CENTERS_S < 0.12)  # the peak search of `peaks`


def held_out_rates(
    counts, raw_history, common, metadata, record, partitions, requested
):
    """Reconstruct saved fold predictions and remove only the raw interaction."""
    width = int(metadata["base_columns"]) + int(record["components"])
    removed = [
        i
        for i, name in enumerate(metadata["column_names"])
        if name.startswith(f"{dmat.FLASH_AFTER_EXIT}_basis")
    ]
    if not removed:
        raise ValueError("The saved design has no flash × exit block.")
    predicted = np.full((2, len(counts)), np.nan)
    folds = iter(record["folds"])
    for part in partitions:
        spikes = counts[part["test"]].sum()
        if spikes <= 0:
            continue
        fold = next(folds, None)
        if fold is None or not np.isclose(spikes, fold["test"]["observed_spikes"]):
            raise ValueError("Saved fold and observed test spikes differ.")
        weights = np.asarray(fold["coefficients"], dtype=float)
        if len(weights) != width + dmat.HISTORY_COLUMNS:
            raise ValueError("Saved fold and design dimensions differ.")
        rows = part["test"] & requested
        if not rows.any():
            continue
        history, _, _ = dmat.training_zscore(raw_history, part["fit"])
        design = np.asarray(common[rows, :width])
        log_rate = (
            float(fold["intercept"])
            + design @ weights[:width]
            + history[rows] @ weights[width:]
        )
        contribution = raw_contribution(design, weights, metadata, removed)
        predicted[0, rows] = np.exp(log_rate)
        predicted[1, rows] = np.exp(log_rate - contribution)
    if next(folds, None) is not None:
        raise ValueError("Too many saved folds for the reconstructed trial split.")
    if not np.isfinite(predicted[:, requested]).all():
        raise ValueError("A selected flash window has no finite held-out prediction.")
    return predicted


def trace(rate: np.ndarray) -> np.ndarray:
    """Return the event mean of (event, 1-ms bin) rates in 10-ms bins."""
    return rate.mean(0).reshape(-1, 10).mean(-1)


def above(traces: np.ndarray, before: np.ndarray, dip: bool) -> np.ndarray:
    """Return the window peak of 10-ms traces above `before` (with `dip`, the window dip below it)."""
    centers_ms = 1000 * CENTERS_S
    if dip:
        return before + peaks.window_peak(-traces, centers_ms)
    return peaks.window_peak(traces, centers_ms) - before


def before_and_peak(rate: np.ndarray, dip: bool) -> tuple[float, float]:
    """Return the rate before the flash and the peak above it (with `dip`, the dip below it)."""
    values = trace(rate)
    before = values[BASELINE].mean()
    return float(before), float(above(values, before, dip))


def events(trials, prepared) -> dict:
    """Return the window bins (event, bin) of each (group, gap index) and FIRST."""
    n_bins = len(prepared["relative_centers"])
    valid = dmat._valid_bin_mask(prepared).reshape(len(trials), -1)
    found = {}
    for row, (_, trial) in enumerate(trials.iterrows()):
        times = np.asarray(trial["stim_pulse_times_s"], dtype=float)
        leave = trial["center_exit_s"]
        gaps = np.diff(times, prepend=-np.inf)
        rank = np.cumsum(times >= leave)
        for time, gap, after in zip(times, gaps, rank, strict=True):
            start = time - prepared["alignments"][row] - prepared["relative_centers"][0]
            columns = int(np.rint(start / dmat.BINWIDTH_S)) + LAGS_MS
            if columns[0] < 0 or columns[-1] >= n_bins or not valid[row, columns].all():
                continue
            if not np.isfinite(gap):
                key = FIRST
            elif gap <= dmat.short_gap_s():
                continue
            else:
                index = next(i for i, (lo, hi) in enumerate(GAPS) if lo < gap <= hi)
                group = GROUPS[0] if time < leave else GROUPS[2 if after == 1 else 1]
                key = (group, index)
            found.setdefault(key, []).append(row * n_bins + columns)
    return {k: np.asarray(v) for k, v in found.items() if len(v) >= MIN_FLASHES}


def rows_before_and_peak(
    traces: np.ndarray, dip: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return `before_and_peak` of each row of 10-ms traces, (..., bin)."""
    before = traces[..., BASELINE].mean(-1)
    return before, above(traces, before, dip)


def session_values(
    session: str,
    excited: list[int],
    dip: bool,
    grouping=None,
    trial_draws: int = 0,
) -> dict:
    """Return per-unit measures and traces of each event group of one session.

    `grouping(trials, prepared)` gives the window bins of each group (default
    `events`). "model_before" and "model_peak" are the rate before the flash
    of the held-out model and the mean peak of its Poisson draws. With
    `trial_draws`, each of "before", "peak", "model_before" and "model_peak"
    also has "<name>_draws", (unit, draw): the same measure when the trials
    are drawn with replacement, one draw shared by all units and groups (a
    trial brings all its flashes, so the groups stay paired).
    """
    root = OUT / session
    metadata = json.loads((root / "common_design_me.json").read_text())
    records = {
        int(item["unit_id"]): item
        for item in load_unit_records(
            root / "all_fit_me/checkpoints", "unit_*_folds.json"
        )
    }
    subject, stamp = session.split("_", 1)
    table = fetch_unit_table(subject, stamp, 1, 0, include_metrics=False).set_index(
        "unit_id"
    )
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    windows = (grouping or events)(trials, prepared)
    common = np.load(root / "common_design_me.npy", mmap_mode="r", allow_pickle=False)
    valid = dmat._valid_bin_mask(prepared)
    partitions = cross_validation_partitions(
        len(trials), len(prepared["relative_centers"]), valid
    )
    requested = np.zeros(len(valid), dtype=bool)
    requested[np.concatenate([w.ravel() for w in windows.values()])] = True
    rng = np.random.default_rng(SEED)
    # Its own generator: the point values do not change with `trial_draws`.
    boot_rng = np.random.default_rng([SEED, 1])
    n_trials, n_bins = len(trials), len(prepared["relative_centers"])
    pool = np.unique(np.concatenate([w[:, 0] // n_bins for w in windows.values()]))
    times_drawn = np.asarray(
        [
            np.bincount(boot_rng.choice(pool, len(pool)), minlength=n_trials)
            for _ in range(trial_draws)
        ]
    )  # (draw, trial)
    values = {
        key: {
            "before": [],
            "peak": [],
            "miss": [],
            "trace": [],
            "model_before": [],
            "model_peak": [],
        }
        for key in windows
    }
    for unit_id in sorted(set(excited) & set(records)):
        spikes = table.loc[unit_id, "spike_times_s"]
        counts = build_unit_counts(prepared["alignments"], spikes)
        history = dmat.build_unit_history(prepared["alignments"], spikes)
        predicted = held_out_rates(
            counts, history, common, metadata, records[unit_id], partitions, requested
        )[0]
        scale = (counts * valid).sum() / (valid.sum() * dmat.BINWIDTH_S)
        to_rate = 1 / (dmat.BINWIDTH_S * scale)
        for key, window in windows.items():
            before, peak = before_and_peak(counts[window] * to_rate, dip)
            noise = np.mean(
                [
                    before_and_peak(rng.poisson(predicted[window]) * to_rate, dip)[1]
                    for _ in range(DRAWS)
                ]
            )
            values[key]["before"].append(before)
            values[key]["peak"].append(peak)
            values[key]["miss"].append(peak - noise)
            values[key]["model_before"].append(
                before_and_peak(predicted[window] * to_rate, dip)[0]
            )
            values[key]["model_peak"].append(noise)
            values[key]["trace"].append(trace(counts[window] * to_rate))
            if trial_draws:
                weights = times_drawn[:, window[:, 0] // n_bins]  # (draw, flash)
                weights = weights / np.maximum(weights.sum(1, keepdims=True), 1)
                weights[weights.sum(1) == 0] = np.nan  # a draw with no flash
                shape = (len(window), -1, 10)
                observed = counts[window].reshape(shape).mean(-1) * to_rate
                model = predicted[window].reshape(shape).mean(-1) * to_rate
                noisy = (
                    boot_rng.poisson(
                        np.broadcast_to(predicted[window], (DRAWS, *window.shape))
                    )
                    .reshape(DRAWS, *shape)
                    .mean(-1)
                    * to_rate
                )  # (Poisson draw, flash, bin)
                before_b, peak_b = rows_before_and_peak(weights @ observed, dip)
                model_b = rows_before_and_peak(weights @ model, dip)[0]
                noise_b = rows_before_and_peak(
                    np.einsum("bf,dfk->dbk", weights, noisy, optimize=True), dip
                )[1].mean(0)
                for name, draw in (
                    ("before", before_b),
                    ("peak", peak_b),
                    ("model_before", model_b),
                    ("model_peak", noise_b),
                ):
                    values[key].setdefault(f"{name}_draws", []).append(draw)
        print(f"{session}: unit {unit_id}", flush=True)
    return {
        "subject": subject,
        "flashes": {str(k): len(w) for k, w in windows.items()},
        "values": {
            key: {name: np.asarray(v) for name, v in measures.items()}
            for key, measures in values.items()
        },
    }


def draws(sessions: list[dict], seed: int = 0) -> list[list[np.ndarray]]:
    """Return hierarchical bootstrap indices: for each draw, the units of each mouse.

    A draw picks mice with replacement, then units of each picked mouse. The
    indices are shared by every group, so the groups stay paired.
    """
    rng = np.random.default_rng(seed)
    counts = [len(next(iter(s["values"].values()))["peak"]) for s in sessions]
    out = []
    for _ in range(BOOTSTRAPS):
        mice = rng.integers(0, len(sessions), len(sessions))
        out.append([(m, rng.integers(0, counts[m], counts[m])) for m in mice])
    return out


def pooled(sessions, key, name, picks=None) -> float:
    """Return the mean over the pooled units (or one bootstrap draw) of a measure."""
    if picks is None:
        return float(np.concatenate([s["values"][key][name] for s in sessions]).mean())
    return float(
        np.concatenate([sessions[m]["values"][key][name][i] for m, i in picks]).mean()
    )


def interval(sessions, function, boot) -> list[float]:
    """Return the 95% bootstrap interval of a function of a draw."""
    return np.percentile([function(picks) for picks in boot], [2.5, 97.5]).tolist()


def latency(sessions, key, dip: bool, picks=None) -> float:
    """Return the peak time (ms) of the pooled mean trace (with `dip`, of its lowest bin)."""
    if picks is None:
        traces = np.concatenate([s["values"][key]["trace"] for s in sessions])
    else:
        traces = np.concatenate(
            [sessions[m]["values"][key]["trace"][i] for m, i in picks]
        )
    mean = traces.mean(0)
    if dip:
        return float(1000 * CENTERS_S[np.argmin(np.where(PEAK, mean, np.inf))])
    return float(1000 * CENTERS_S[np.argmax(np.where(PEAK, mean, -np.inf))])


def relative_curve(sessions, key, picks=None) -> np.ndarray:
    """Pooled mean trace over the pooled mean rate before the flash (1 = baseline)."""
    if picks is None:
        traces = np.concatenate([s["values"][key]["trace"] for s in sessions])
    else:
        traces = np.concatenate(
            [sessions[m]["values"][key]["trace"][i] for m, i in picks]
        )
    mean = traces.mean(0)
    return mean / mean[BASELINE].mean()


def relative_figure(sessions, boot, keys):
    """Flash PSTHs, each divided by its own rate before the flash (talk).

    Under one gain on all activity the curves of a row lie on each other.
    """
    rows = [i for i in (0, 1) if all((g, i) in keys for g in GROUPS)]
    if not rows:
        raise ValueError("No gap class has flashes of every group.")
    figure, axes = plt.subplots(
        len(rows),
        1,
        figsize=(3.8, 2.4 * len(rows)),
        sharex=True,
        sharey=True,
        layout="constrained",
        squeeze=False,
    )
    for axis, index in zip(axes[:, 0], rows, strict=True):
        for group in GROUPS:
            key = (group, index)
            curve = relative_curve(sessions, key)
            band = np.percentile(
                [relative_curve(sessions, key, picks) for picks in boot], [2.5, 97.5], 0
            )
            x = 1000 * CENTERS_S
            axis.fill_between(x, *band, color=COLORS[group], alpha=0.15, lw=0)
            axis.plot(x, curve, color=COLORS[group], lw=1.4)
        axis.axhline(1, color=REFERENCE_COLOR, lw=0.6)
        axis.axvline(0, color=REFERENCE_COLOR, lw=0.6, ls="--")
        axis.set_title(f"gap from the flash before {GAP_LABELS[index]} ms", fontsize=8)
        axis.set_ylabel("rate ÷ rate before the flash")
    for row, group in enumerate(GROUPS):
        name = {
            "in port": "in the port",
            "later after exit": "later flashes after leaving",
            "1st after exit": "first flash after leaving",
        }[group]
        axes[0, 0].text(
            0.03,
            0.95 - 0.1 * row,
            name,
            color=COLORS[group],
            transform=axes[0, 0].transAxes,
            va="top",
            fontsize=7,
        )
    axes[-1, 0].set_xlabel("time from the flash (ms)")
    return figure


def drawable(gain: dict) -> tuple[dict, str]:
    """Return the gain-test entries to draw, and a note naming the others.

    An entry over an in-port response whose interval includes 0 is not drawn.
    """
    drawn = {k: g for k, g in gain.items() if not g["in_port_peak_interval_includes_0"]}
    left = [k for k in gain if k not in drawn]
    if not left:
        return drawn, ""
    names = []
    for key_text in left:
        group = next(g for g in GROUPS if g in key_text)
        index = int(key_text.rstrip(")").split(",")[-1])
        names.append(f"{group}, {GAP_LABELS[index]} ms")
    return drawn, "not drawn, in-port\nresponse not above 0:\n" + "\n".join(names)


def beyond_gain_figure(gain: dict, dip: bool):
    """Growth of the flash peak over the growth of the rate before it, by gap (talk).

    1 is one gain on all activity; bars are hierarchical bootstrap 95%.
    """
    full = gain
    gain, note = drawable(gain)
    figure, axis = plt.subplots(figsize=(4.2, 3.2), layout="constrained")
    axis.axhline(1, color=REFERENCE_COLOR, lw=0.8, ls="--")
    # A gap with no drawn ratio gets its note in its own (empty) column;
    # any other ratio not drawn is named in a corner note.
    placed = []
    for index in range(len(GAPS)):
        keys = [str((g, index)) for g in GROUPS[1:] if str((g, index)) in full]
        if keys and not any(k in gain for k in keys):
            placed += keys
            axis.text(
                index,
                0.5,
                "not drawn:\nin-port\nresponse\nnot above 0",
                color="0.4",
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="center",
                fontsize=6,
            )
    if any(k not in gain and k not in placed for k in full):
        axis.text(
            0.02,
            0.98,
            note,
            color="0.4",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6,
        )
    for group in GROUPS[1:]:
        xs, ys, lo, hi = [], [], [], []
        for index in range(len(GAPS)):
            entry = gain.get(str((group, index)))
            if entry is None:
                continue
            value, (low, high) = (
                entry["beyond_gain"]["ratio"],
                entry["beyond_gain"]["interval"],
            )
            xs.append(index)
            ys.append(value)
            lo.append(value - low)
            hi.append(high - value)
        axis.errorbar(
            xs, ys, yerr=[lo, hi], fmt="o-", color=COLORS[group], ms=4, capsize=2, lw=1
        )
    # 0 is shown; a negative ratio (a dip that turns into a peak) stays in view.
    low = min([0.0] + [g["beyond_gain"]["interval"][0] for g in gain.values()])
    axis.set_ylim(bottom=1.1 * low)
    bottom, top = axis.get_ylim()
    # The labels go where the line at 1 is not: at the top unless it is high.
    rows = (0.97, 0.89) if (1 - bottom) / (top - bottom) < 0.7 else (0.12, 0.04)
    for y, group in zip(rows, GROUPS[1:], strict=True):
        name = group.replace("1st", "first flash").replace("later", "later flashes")
        axis.text(
            0.98,
            y,
            name.replace("exit", "leaving"),
            color=COLORS[group],
            transform=axis.transAxes,
            ha="right",
            va="bottom" if y < 0.5 else "top",
            fontsize=7,
        )
    axis.text(
        0.98,
        0.95,
        "one gain\non all activity",
        color=REFERENCE_COLOR,
        transform=axis.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=6,
    )
    axis.set_xticks(np.arange(len(GAPS)), GAP_LABELS)
    axis.set_xlim(-0.4, len(GAPS) - 0.6 + 0.8)
    axis.set_xlabel("gap from the flash before (ms)")
    word = "dip" if dip else "peak"
    axis.set_ylabel(f"growth of the flash {word}\n÷ growth of the rate before it")
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--group", choices=("excited", "flash-suppressed"), default="excited"
    )
    group = parser.parse_args().group
    dip = group == "flash-suppressed"
    suffix = "_flash_suppressed" if dip else ""
    if dip:
        check = json.loads((OUT / "flash_weight_check.json").read_text())
        units = {
            s: check[s]["weights"]["units_by_model_class"]["suppressed"]
            for s in SESSIONS
            if s in check
        }
    else:
        units = peaks.load_excited_units()
    # A session of `SESSIONS` with no fit yet has no units here (GRB061 on
    # 2026-11-15); it is skipped and named.
    skipped = [s for s in SESSIONS if s not in units]
    if skipped:
        print(f"No units yet, skipped: {', '.join(skipped)}")
    sessions = [
        session_values(s, sorted(units[s]), dip) for s in SESSIONS if s in units
    ]
    keys = [k for k in sessions[0]["values"] if all(k in s["values"] for s in sessions)]
    boot = draws(sessions)
    stats = {"flashes": {s["subject"]: s["flashes"] for s in sessions}, "groups": {}}
    for key in keys:
        entry = {}
        for name in ("before", "peak", "miss"):
            entry[name] = pooled(sessions, key, name)
            entry[f"{name}_interval"] = interval(
                sessions, lambda p, k=key, n=name: pooled(sessions, k, n, p), boot
            )
        entry["latency_ms"] = latency(sessions, key, dip)
        entry["latency_interval_ms"] = interval(
            sessions, lambda p, k=key: latency(sessions, k, dip, p), boot
        )
        stats["groups"][str(key)] = entry
    gain = {}
    for group in GROUPS[1:]:
        for index in range(len(GAPS)):
            key, port = (group, index), (GROUPS[0], index)
            if key not in keys or port not in keys:
                continue

            def ratio(picks, name, key=key, port=port):
                return pooled(sessions, key, name, picks) / pooled(
                    sessions, port, name, picks
                )

            gain[str(key)] = {
                name: {
                    "ratio": ratio(None, name),
                    "interval": interval(sessions, lambda p, n=name: ratio(p, n), boot),
                }
                for name in ("before", "peak")
            }

            def beyond(picks, ratio=ratio):
                return ratio(picks, "peak") / ratio(picks, "before")

            # A ratio over an in-port response whose interval includes 0 is
            # not stable: the report says so.
            low, high = stats["groups"][str(port)]["peak_interval"]
            gain[str(key)]["in_port_peak_interval_includes_0"] = bool(low <= 0 <= high)
            # How much more the response grew than the rate before it; 1 = one gain.
            gain[str(key)]["beyond_gain"] = {
                "ratio": beyond(None),
                "interval": interval(sessions, beyond, boot),
            }
    stats["gain_test"] = gain
    gap_x = np.arange(len(GAPS))
    with plt.rc_context(FIGURE_STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), layout="constrained")
        peak_axis, latency_axis, gain_axis, miss_axis = axes.flat
        # (axis, value key, interval key) of each by-gap panel.
        for axis, name, band in (
            (peak_axis, "peak", "peak_interval"),
            (latency_axis, "latency_ms", "latency_interval_ms"),
            (miss_axis, "miss", "miss_interval"),
        ):
            for offset, group in zip((-0.12, 0, 0.12), GROUPS, strict=True):
                xs, ys, lo, hi = [], [], [], []
                for index in range(len(GAPS)):
                    entry = stats["groups"].get(str((group, index)))
                    if entry is None:
                        continue
                    xs.append(index + offset)
                    ys.append(entry[name])
                    lo.append(entry[name] - entry[band][0])
                    hi.append(entry[band][1] - entry[name])
                axis.errorbar(
                    xs,
                    ys,
                    yerr=[lo, hi],
                    fmt="o-",
                    color=COLORS[group],
                    ms=4,
                    capsize=2,
                    lw=1,
                )
            first = stats["groups"].get(FIRST)
            if first is not None:
                axis.errorbar(
                    [len(GAPS) + 0.2],
                    [first[name]],
                    yerr=[
                        [first[name] - first[band][0]],
                        [first[band][1] - first[name]],
                    ],
                    fmt="s",
                    color=COLORS["in port"],
                    mfc="white",
                    ms=5,
                    capsize=2,
                    lw=1,
                )
            axis.set_xticks([*gap_x, len(GAPS) + 0.2], [*GAP_LABELS, "first\nof trial"])
            axis.set_xlabel("gap from the flash before (ms)")
        word = "dip" if dip else "peak"
        peak_axis.set_ylabel(f"flash {word} (÷ mean)")
        latency_axis.set_ylabel(f"{word} latency (ms)")
        miss_axis.set_ylabel(f"observed − model + noise\n{word} (÷ mean)")
        miss_axis.axhline(0, color=REFERENCE_COLOR, lw=0.8)
        for row, group in enumerate(GROUPS):
            peak_axis.text(
                0.03,
                0.97 - 0.09 * row,
                group,
                color=COLORS[group],
                transform=peak_axis.transAxes,
                va="top",
            )
        shown, note = drawable(gain)
        x_limit = 1.15 * max(g["before"]["interval"][1] for g in shown.values())
        y_limit = 1.3 * max(
            g["peak"]["interval"][1] for g in shown.values()
        )  # key room
        limit = max(x_limit, y_limit)
        gain_axis.plot([0, limit], [0, limit], color=REFERENCE_COLOR, lw=0.8, ls="--")
        if note:
            # Above the panel, where no point or bar can be.
            gain_axis.set_title(note, loc="right", color="0.4", fontsize=6)
        for key_text, entry in shown.items():
            group = next(g for g in GROUPS if g in key_text)
            index = int(key_text.rstrip(")").split(",")[-1])
            x, y = entry["before"], entry["peak"]
            gain_axis.errorbar(
                [x["ratio"]],
                [y["ratio"]],
                xerr=[[x["ratio"] - x["interval"][0]], [x["interval"][1] - x["ratio"]]],
                yerr=[[y["ratio"] - y["interval"][0]], [y["interval"][1] - y["ratio"]]],
                fmt="o",
                color=COLORS[group],
                ms=SIZES[index],
                capsize=2,
                lw=0.8,
            )
        # 0 is shown; a negative ratio stays in view.
        x_low = min([0.0] + [g["before"]["interval"][0] for g in shown.values()])
        y_low = min([0.0] + [g["peak"]["interval"][0] for g in shown.values()])
        gain_axis.set(xlim=(1.1 * x_low, x_limit), ylim=(1.1 * y_low, y_limit))
        gain_axis.set_xlabel("rate before the flash,\nafter exit / in port")
        gain_axis.set_ylabel(f"flash {word}, after exit / in port")
        gain_axis.text(
            0.03,
            0.97,
            "dashed: one gain on all activity",
            transform=gain_axis.transAxes,
            ha="left",
            va="top",
            fontsize=6,
        )
        for row, (size, label) in enumerate(zip(SIZES, GAP_LABELS, strict=True)):
            y = 0.86 - 0.065 * row
            gain_axis.plot(
                0.06, y, "o", ms=size, color="0.4", transform=gain_axis.transAxes
            )
            gain_axis.text(
                0.11,
                y,
                f"{label} ms gap",
                transform=gain_axis.transAxes,
                va="center",
                fontsize=6,
            )
        label_panels(axes.flat, x=-0.22, y=1.05)
        print(save_figure(figure, OUT / f"exit_flash_responses{suffix}"))
        print(
            save_figure(
                relative_figure(sessions, boot, keys),
                OUT / f"exit_flash_relative{suffix}",
            )
        )
        print(
            save_figure(
                beyond_gain_figure(gain, dip), OUT / f"exit_flash_beyond_gain{suffix}"
            )
        )
    (OUT / f"exit_flash_responses{suffix}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats["gain_test"], indent=1))


if __name__ == "__main__":
    main()
