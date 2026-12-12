"""Show how the observed flash response changes with the time of the flash in the train.

Question: does the response of a V1 unit to a flash change with the time of
the flash from the first flash of the train? The answer sets how many flash
kernels the model needs: one, a few categories, or one for each time bin. No
model here: the observed rate only.

Comparison: the window peak of each unit for flashes in time bins from the
first flash (`--bin-ms`, default 200 ms), in each period, against the bin
before and against the first flash of the trial. The comparisons are paired
within a unit; the sampling unit is the unit, and the units of all mice are
pooled (pooled median with the hierarchical-bootstrap 95% interval: mice,
then units).

- Trials: the GLM trials of each session of `SESSIONS` (`dmat` windows).
- Flashes: the modeled flashes (center entry to response entry, as
  `dmat.flash_events`). The first flash of a trial is its own group, the
  reference; its window (`flash_by_gap.LAGS_MS`) must end before the center
  exit. Every other flash is selected and given a period as in
  `flash_by_gap.flashes_by_period`: "in port" when its window ends before the
  center exit; "after exit" when it and the flash before are at or after the
  center exit and its window ends before the response entry. The first flash
  after the exit (flash before in the port) and flashes whose window holds the
  exit are not used. As in `flash_recovery.py`, the window from -40 to 120 ms
  must lie in the valid bins of the model grid.
- Groups: the first flash, and for each period and time bin (time from the
  first flash) the flashes with any gap ("all"), a 40-ms gap, an 80-ms gap,
  a gap of 80 ms or more ("80+"), of 120 or 160 ms ("120-160"), and of 200 ms
  or more ("200+"). Only "40" and "80" are fixed gaps: in the other groups a
  later bin can hold longer gaps (the JSON gives the median gap of each
  group). The fixed-gap check is the 40-ms and the 80-ms series.
- Confound: time in the train, the gap, and the period go together (GRB006
  has a fixed 0.5-s wait, so its in-port flashes end near 500 ms), and with a
  40-ms gap the baseline and peak windows hold the response to the flash
  before. Hence the split by period and gap, and the paired differences
  within a unit, so that a change of the mice in a bin cannot make a step.
- Minimum: a group needs `MIN_FLASHES` flashes in a session. The flashes are
  the same for all units of a session, so a group under the minimum drops all
  units of that session from that group; the JSON lists the dropped
  (session, group, flashes).
- Response (as `flash_recovery.py`): the trial-mean rate in 10-ms bins,
  divided by the mean rate of the unit over all valid bins; the window peak
  (`peaks.window_peak`: the mean within 20 ms of the largest bin from 30 to
  120 ms) minus the mean of the same group from -40 to 0 ms. Flash-suppressed
  units get the dip (the same window around the lowest bin), in the JSON only.
- Units: the flash-excited units of `flash_excited_units.json`
  (`peaks.load_excited_units`), and the flash-suppressed units of
  `flash_suppressed_units.json` for the dip.
- Event alignment: the flash; the time bins are from the first flash.

Panels: a, the flash-aligned rate by time bin, in port (all gaps); b, the
same after exit; c, the window peak of each unit against the time bin, both
periods; d and e, the pooled median at a 40-ms, 80-ms and 80+ ms gap, in port
and after exit. The first flash is the reference in each panel.

Second figure, `flash_by_time_gaps.svg`: the flash-aligned rate of a and b,
one column for each gap from the flash before (40, 80, 120-160, 200 ms or
more), one row for each period, for the flash-excited units (a) and the
flash-suppressed units (b). It shows if a change through the train stays when
the gap is fixed. A panel shows only the groups with `MIN_FLASHES` flashes in
a session; the number of units of each group is in the JSON.

The script writes `flash_by_time.svg` and `flash_by_time_gaps.svg`
(figures/glm/models) and `flash_by_time.json` (results/glm/models).

    uv run python -m thesis.ephys.analyses.glm.flash_by_time --bin-ms 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from scipy.ndimage import gaussian_filter1d

from thesis.ephys.analyses.glm import dmat, flash_by_gap
from thesis.ephys.analyses.glm.fit import build_unit_counts
from thesis.ephys.analyses.glm.flash_by_gap import PERIODS, SMOOTH_MS, flashes_by_period
from thesis.ephys.analyses.glm.flash_kernels import SESSIONS
from thesis.ephys.analyses.glm.flash_recovery import BASELINE, CENTERS_S, MIN_FLASHES
from thesis.ephys.analyses.glm.models import OUT as MODELS_OUT
from thesis.ephys.analyses.glm.peaks import (
    LAGS_MS,
    load_excited_units,
    load_suppressed_units,
    window_peak,
)
from thesis.ephys.units import fetch_unit_table
from thesis.plotting import (
    FIGURE_STYLE,
    OBSERVED_COLOR,
    PERIOD_COLORS,
    POINT_ALPHA,
    REFERENCE_COLOR,
    hierarchical_interval,
    label_panels,
    median_marker,
    mouse_marker,
    save_figure,
)

# In 40-ms slots.
GAPS = {
    "all": None,
    "40": (1, 1),
    "80": (2, 2),
    "80+": (2, np.inf),
    "120-160": (3, 4),
    "200+": (5, np.inf),
}
# Rows of the second figure, and its two unit classes.
TRACE_GAPS = {
    "40": "40 ms",
    "80": "80 ms",
    "120-160": "120-160 ms",
    "200+": "200 ms or more",
}
KINDS = {"excited": "flash-excited", "suppressed": "flash-suppressed"}
FIRST = "first"
CENTERS_MS = 1000 * CENTERS_S
# Gap labels of panels d and e (flash peak units): the smallest distance
# between two labels, and between a label and the dashed line at 0.
LABEL_GAP = 0.17
LABEL_CLEAR = 0.08


def key(period: str, bin_index: int, gap: str) -> str:
    return f"{period}|{bin_index}|{gap}"


def session_groups(session: str, bin_ms: int) -> dict:
    """Return the peak, dip and trace of each unit in each group of one session."""
    root = Path("results/glm") / session
    subject, stamp = session.split("_", 1)
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    alignments, relative = prepared["alignments"], prepared["relative_centers"]
    n_bins = len(relative)
    valid = dmat._valid_bin_mask(prepared)
    first_times = trials["stim_pulse_times_s"].str[0].to_numpy(dtype=float)
    if not np.allclose(first_times, alignments):
        raise ValueError(f"{session}: the alignment is not the first flash.")
    # The later flashes (flash_by_gap) and the first flash of each trial.
    table = flashes_by_period(trials)
    first_rows = np.flatnonzero(
        first_times + flash_by_gap.LAGS_MS[1] / 1000
        <= trials["center_exit_s"].to_numpy(dtype=float)
    )
    rows = np.concatenate([table["row"], first_rows])
    times = np.concatenate([table["time"], first_times[first_rows]])
    slots = np.concatenate(
        [np.rint(table["gap"] / (1000 * dmat.FLASH_SLOT_S)), np.zeros(len(first_rows))]
    )
    period = np.concatenate([table["period"], np.full(len(first_rows), -1)])
    since_first = 1000 * (times - alignments[rows])
    starts = np.rint((times - alignments[rows] - relative[0]) / dmat.BINWIDTH_S)
    columns = starts.astype(int)[:, None] + LAGS_MS[None, :]
    inside = (columns >= 0).all(1) & (columns < n_bins).all(1)
    flat = rows[:, None] * n_bins + np.clip(columns, 0, n_bins - 1)
    inside &= valid[flat].all(1)
    flat, period, slots, since_first = (
        flat[inside],
        period[inside],
        slots[inside],
        since_first[inside],
    )
    bins = (since_first // bin_ms).astype(int)
    masks = {FIRST: period == -1}
    for p, name in enumerate(PERIODS):
        for b in range(int(bins[period >= 0].max()) + 1):
            for gap, limits in GAPS.items():
                mask = (period == p) & (bins == b)
                if limits is not None:
                    mask &= (slots >= limits[0]) & (slots <= limits[1])
                masks[key(name, b, gap)] = mask
    counts = {k: int(m.sum()) for k, m in masks.items()}
    used = {k: m for k, m in masks.items() if counts[k] >= MIN_FLASHES}
    gap_ms = 1000 * dmat.FLASH_SLOT_S * slots
    table_units = fetch_unit_table(subject, stamp, 1, 0, include_metrics=False)
    table_units = table_units.set_index("unit_id")
    out = {}
    for kind, units, sign in (
        ("excited", load_excited_units()[session], 1),
        ("suppressed", load_suppressed_units().get(session, []), -1),
    ):
        values, traces = [], []
        for unit_id in sorted(units):
            spikes = np.asarray(table_units.loc[unit_id, "spike_times_s"], dtype=float)
            unit_counts = build_unit_counts(alignments, spikes)
            scale = (unit_counts * valid).sum() / (valid.sum() * dmat.BINWIDTH_S)
            windows = unit_counts[flat] / dmat.BINWIDTH_S / scale
            row, trace_row = {}, {}
            for k, mask in used.items():
                trace = windows[mask].mean(0)
                binned = trace.reshape(-1, 10).mean(-1)
                peak = sign * window_peak(sign * binned, CENTERS_MS)
                row[k] = float(peak - binned[BASELINE].mean())
                trace_row[k] = trace
            values.append(row)
            traces.append(trace_row)
        out[kind] = {"values": values, "traces": traces}
    return {
        "subject": subject,
        "counts": counts,
        "used": set(used),
        "median_gap_ms": {
            k: float(np.median(gap_ms[m])) for k, m in used.items() if k != FIRST
        },
        **out,
    }


def pooled(sessions: list[dict], kind: str, value) -> tuple[list, list]:
    """Return the per-mouse arrays of `value(unit row)` (finite only) and their mice."""
    groups, mice = [], []
    for data in sessions:
        values = np.asarray(
            [value(row) for row in data[kind]["values"]], dtype=float
        ).reshape(-1)
        values = values[np.isfinite(values)]
        if len(values):
            groups.append(values)
            mice.append(data["subject"])
    return groups, mice


def summary(groups: list, mice: list) -> dict | None:
    if not groups:
        return None
    return {
        **hierarchical_interval(groups),
        "units": {m: len(g) for m, g in zip(mice, groups, strict=True)},
    }


def statistics(sessions: list[dict], kind: str, n_bins: int) -> dict:
    """Return the pooled peak of each group and the paired differences."""

    def get(k):
        return lambda row: row.get(k, np.nan)

    stats = {"first flash": summary(*pooled(sessions, kind, get(FIRST)))}
    for name in PERIODS:
        for gap in GAPS:
            series = {}
            for b in range(n_bins):
                k = key(name, b, gap)
                series[str(b)] = {
                    "peak": summary(*pooled(sessions, kind, get(k))),
                    "minus first flash": summary(
                        *pooled(
                            sessions, kind, lambda r, k=k: get(k)(r) - get(FIRST)(r)
                        )
                    ),
                    "minus bin before": None
                    if b == 0
                    else summary(
                        *pooled(
                            sessions,
                            kind,
                            lambda r, k=k, b=b: (
                                get(k)(r) - get(key(name, b - 1, gap))(r)
                            ),
                        )
                    ),
                }
            stats[f"{name}, gap {gap}"] = series
    return stats


def shade(color, fraction: float):
    """Return `color` mixed with white by `fraction` (0: the color)."""
    return tuple(c + (1 - c) * fraction for c in to_rgb(color))


def bin_color(name: str, b: int, n_bins: int):
    """Return the color of time bin `b` of a period: later bins are darker."""
    return shade(PERIOD_COLORS[name], 0.6 * (1 - b / max(n_bins - 1, 1)))


def plot_traces(axis, sessions, kind: str, name: str, gap: str, n_bins: int) -> list:
    """Draw the mean rate ± SEM over units of the first flash and of each time bin.

    Returns (time bin or None for the first flash, color, units) of each trace.
    """
    drawn = []
    for b in [None, *range(n_bins)]:
        k = FIRST if b is None else key(name, b, gap)
        units = np.asarray(
            [t[k] for data in sessions for t in data[kind]["traces"] if k in t]
        )
        if not len(units):
            continue
        color = OBSERVED_COLOR if b is None else bin_color(name, b, n_bins)
        units = gaussian_filter1d(units, SMOOTH_MS, axis=-1)
        mean = units.mean(0)
        sem = units.std(0, ddof=1) / np.sqrt(len(units))
        axis.fill_between(
            LAGS_MS, mean - sem, mean + sem, color=color, alpha=0.15, lw=0
        )
        axis.plot(LAGS_MS, mean, color=color, lw=1.4 if b is None else 1.1)
        drawn.append((b, color, len(units)))
    axis.axvline(0, color=OBSERVED_COLOR, ls="--", lw=0.7)
    axis.set_xlim(LAGS_MS[0], LAGS_MS[-1])
    return drawn


def draw(sessions: list[dict], stats: dict, bin_ms: int, n_bins: int, output: Path):
    labels = [f"{b * bin_ms}-{(b + 1) * bin_ms} ms" for b in range(n_bins)]
    mice = len(sessions)
    with plt.rc_context(FIGURE_STYLE):
        figure = plt.figure(figsize=(7.4, 8.4))
        grid = figure.add_gridspec(3, 2, hspace=0.55, wspace=0.75, right=0.86)
        trace_axes = [figure.add_subplot(grid[0, p]) for p in range(2)]
        trace_axes[1].sharey(trace_axes[0])
        strip = figure.add_subplot(grid[1, :])
        gap_axes = [figure.add_subplot(grid[2, p]) for p in range(2)]
        gap_axes[1].sharey(gap_axes[0])

        # a, b: the mean rate (÷ mean) ± SEM over units, by time bin.
        for axis, name in zip(trace_axes, PERIODS, strict=True):
            drawn = plot_traces(axis, sessions, "excited", name, "all", n_bins)
            for line, (b, color, units) in enumerate(drawn):
                axis.text(
                    1.02,
                    1.0 - 0.075 * line,
                    ("first flash" if b is None else labels[b]) + f" ({units})",
                    color=color,
                    transform=axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize=6,
                )
            axis.set_xlabel("time from the flash (ms)")
            axis.set_title(f"{name}, all gaps", fontsize=8, color=PERIOD_COLORS[name])
        trace_axes[0].set_ylabel("firing rate (÷ mean)")

        # c: the peak of each unit by time bin, both periods.
        width = 0.18 * bin_ms
        first = stats["first flash"]
        for axis in [strip, *gap_axes]:
            axis.errorbar(
                0,
                first["median"],
                yerr=[
                    [first["median"] - first["interval_95"][0]],
                    [first["interval_95"][1] - first["median"]],
                ],
                fmt="s",
                ms=5,
                color=OBSERVED_COLOR,
                capsize=2,
                zorder=4,
            )
            axis.axhline(0, color=OBSERVED_COLOR, ls="--", lw=0.6)
        rng = np.random.default_rng(0)
        firsts, _ = pooled(sessions, "excited", lambda r: r.get(FIRST, np.nan))
        values = np.concatenate(firsts)
        strip.scatter(
            rng.uniform(-width / 2, width / 2, len(values)),
            values,
            s=6,
            color=OBSERVED_COLOR,
            alpha=POINT_ALPHA,
            lw=0,
        )
        for p, name in enumerate(PERIODS):
            color = PERIOD_COLORS[name]
            offset = (p - 0.5) * 1.1 * width
            xs, ys = [], []
            for b in range(n_bins):
                k = key(name, b, "all")
                groups, mice_in = pooled(
                    sessions, "excited", lambda r, k=k: r.get(k, np.nan)
                )
                if not groups:
                    continue
                x = (b + 0.5) * bin_ms + offset
                values = np.concatenate(groups)
                strip.scatter(
                    x + rng.uniform(-width / 2, width / 2, len(values)),
                    values,
                    s=6,
                    color=color,
                    alpha=POINT_ALPHA,
                    lw=0,
                    zorder=2,
                )
                for g, subject in zip(groups, mice_in, strict=True):
                    median_marker(
                        strip,
                        x + 0.55 * width,
                        np.median(g),
                        mouse_marker(subject),
                        color,
                        4.5,
                    )
                s = stats[f"{name}, gap all"][str(b)]["peak"]
                strip.errorbar(
                    x,
                    s["median"],
                    yerr=[
                        [s["median"] - s["interval_95"][0]],
                        [s["interval_95"][1] - s["median"]],
                    ],
                    fmt="o",
                    ms=5,
                    color=color,
                    mec="white",
                    mew=0.5,
                    capsize=2,
                    zorder=4,
                )
                xs.append(x)
                ys.append(s["median"])
            strip.plot(xs, ys, color=color, lw=1)
            strip.text(
                0.99,
                0.97 - 0.08 * p,
                name,
                color=color,
                transform=strip.transAxes,
                ha="right",
                va="top",
            )
        strip.text(
            0,
            1.02,
            f"{sum(len(g) for g in firsts)} flash-excited units, {mice} mice;"
            " open markers: the median of each mouse",
            transform=strip.transAxes,
            va="bottom",
            fontsize=6.5,
        )
        strip.set_ylabel("flash peak (÷ mean)")

        # d, e: the pooled median at each gap.
        styles = {"40": ("-", "full"), "80": ("--", "none"), "80+": (":", "full")}
        for axis, name in zip(gap_axes, PERIODS, strict=True):
            color = PERIOD_COLORS[name]
            ends = []
            for j, (gap, (style, fill)) in enumerate(styles.items()):
                xs, ys, lows, highs = [], [], [], []
                for b in range(n_bins):
                    s = stats[f"{name}, gap {gap}"][str(b)]["peak"]
                    if s is None:
                        continue
                    xs.append((b + 0.5) * bin_ms + (j - 1) * 0.12 * bin_ms)
                    ys.append(s["median"])
                    lows.append(s["median"] - s["interval_95"][0])
                    highs.append(s["interval_95"][1] - s["median"])
                if not xs:
                    continue
                axis.errorbar(
                    xs,
                    ys,
                    yerr=[lows, highs],
                    fmt="o",
                    ls=style,
                    fillstyle=fill,
                    ms=4,
                    lw=1,
                    color=color,
                    mfc=color if fill == "full" else "white",
                    capsize=1.5,
                )
                ends.append((ys[-1], xs[-1], gap))
            # Each label right of the data, at the height of the last point of
            # its own line; at least LABEL_GAP apart, and off the line at 0.
            top = max(x for _, x, _ in ends)
            placed = []
            for y, _, gap in sorted(ends):
                p = max(y, placed[-1] + LABEL_GAP) if placed else y
                if abs(p) < LABEL_CLEAR:
                    below = p < 0 and (
                        not placed or placed[-1] <= -LABEL_CLEAR - LABEL_GAP
                    )
                    p = -LABEL_CLEAR if below else max(LABEL_CLEAR, p)
                placed.append(p)
                axis.annotate(
                    f"{gap} ms",
                    (top, p),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    color=color,
                    fontsize=6,
                )
            axis.set_title(f"{name}, by gap", fontsize=8, color=color)
            axis.set_ylabel("flash peak (÷ mean)")
        for axis in [strip, *gap_axes]:
            axis.set_xlim(-0.5 * bin_ms, (n_bins + 0.4) * bin_ms)
            ticks = np.arange(0, n_bins * bin_ms + 1, 200)
            axis.set_xticks(ticks, ["0\nfirst flash", *[f"{t}" for t in ticks[1:]]])
            axis.set_xlabel("time of the flash from the first flash (ms)")
        label_panels([*trace_axes, strip, *gap_axes], x=-0.12, y=1.06)
        print(save_figure(figure, output))


def draw_gap_block(figure, sessions, kind: str, n_bins: int, labels, legend=True):
    """Draw one unit class: a row for each period, a column for each gap.

    Returns the top left axis. `figure` is a figure or a subfigure.
    """
    axes = figure.subplots(2, len(TRACE_GAPS), sharex=True, squeeze=False)
    figure.subplots_adjust(
        left=0.11, right=0.84, top=0.8, bottom=0.17, hspace=0.2, wspace=0.12
    )
    for r, name in enumerate(PERIODS):
        shown = set()  # time bins with a trace in this row
        for c, (gap, text) in enumerate(TRACE_GAPS.items()):
            axis = axes[r][c]
            if (r, c) != (0, 0):
                axis.sharey(axes[0][0])
            drawn = plot_traces(axis, sessions, kind, name, gap, n_bins)
            shown.update(b for b, _, _ in drawn if b is not None)
            if len(drawn) < 2:
                axis.text(
                    0.97,
                    0.95,
                    f"under {MIN_FLASHES} flashes",
                    transform=axis.transAxes,
                    ha="right",
                    va="top",
                    fontsize=6,
                    color=REFERENCE_COLOR,
                )
            axis.tick_params(labelleft=c == 0)
            if r == 0:
                axis.set_title(text, fontsize=8)
        axes[r][0].set_ylabel(name, color=PERIOD_COLORS[name])
        if not legend:
            continue
        # The time of the flash from the first flash, right of its row.
        lines = [("time in the train:", OBSERVED_COLOR)] + [
            (labels[b], bin_color(name, b, n_bins)) for b in sorted(shown)
        ]
        if r == 0:
            lines.insert(0, ("first flash", OBSERVED_COLOR))
        for line, (text, color) in enumerate(lines):
            axes[r][-1].text(
                1.08,
                1.0 - 0.12 * line,
                text,
                color=color,
                transform=axes[r][-1].transAxes,
                ha="left",
                va="top",
                fontsize=6,
            )
    units = sum(len(data[kind]["values"]) for data in sessions)
    figure.suptitle(
        f"{KINDS[kind]} units ({units} units, {len(sessions)} mice),"
        " by the gap from the flash before",
        fontsize=8,
    )
    figure.supylabel("firing rate (÷ mean)", fontsize=8)
    figure.supxlabel("time from the flash (ms)", fontsize=8)
    return axes[0][0]


def draw_gaps(sessions: list[dict], bin_ms: int, n_bins: int, output: Path):
    """Draw the flash-aligned rate by time bin, gap and period, for each unit class."""
    labels = [f"{b * bin_ms}-{(b + 1) * bin_ms} ms" for b in range(n_bins)]
    with plt.rc_context(FIGURE_STYLE):
        figure = plt.figure(figsize=(7.4, 6.6))
        firsts = [
            draw_gap_block(
                sub, sessions, kind, n_bins, labels, legend=kind == "excited"
            )
            for sub, kind in zip(figure.subfigures(2, 1), KINDS, strict=True)
        ]
        label_panels(firsts, x=-0.5, y=1.2)
        print(save_figure(figure, output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=MODELS_OUT)
    parser.add_argument("--bin-ms", type=int, default=200)
    args = parser.parse_args()
    if args.out.resolve() == Path("results/glm").resolve():
        raise ValueError("Write under results/glm/models, not results/glm.")
    sessions = [session_groups(s, args.bin_ms) for s in SESSIONS]
    n_bins = max(
        int(k.split("|")[1]) + 1
        for data in sessions
        for k in data["counts"]
        if "|" in k
    )
    report = {
        "bin_ms": args.bin_ms,
        "min_flashes": MIN_FLASHES,
        "flashes": {s: d["counts"] for s, d in zip(SESSIONS, sessions, strict=True)},
        "dropped (under min_flashes, but not empty)": [
            [s, k, n]
            for s, d in zip(SESSIONS, sessions, strict=True)
            for k, n in d["counts"].items()
            if 0 < n < MIN_FLASHES
        ],
        "median_gap_ms": {
            s: d["median_gap_ms"] for s, d in zip(SESSIONS, sessions, strict=True)
        },
        "units": {
            kind: {d["subject"]: len(d[kind]["values"]) for d in sessions}
            for kind in ("excited", "suppressed")
        },
        "excited (peak)": statistics(sessions, "excited", n_bins),
        "suppressed (dip)": statistics(sessions, "suppressed", n_bins),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "flash_by_time.json").write_text(json.dumps(report, indent=1))
    draw(
        sessions,
        report["excited (peak)"],
        args.bin_ms,
        n_bins,
        args.out / "flash_by_time",
    )
    draw_gaps(sessions, args.bin_ms, n_bins, args.out / "flash_by_time_gaps")


if __name__ == "__main__":
    main()
