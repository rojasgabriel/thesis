"""Test if the first response of a trial follows the first flash or the center entry.

Question: the first flash comes 24 to 153 ms after the mouse enters the center
port. Is the change of the firing rate at the start of a trial a response to
the flash, or to the entry? Alex (2026-12-01): is the suppression "related to
entry into the port"? No model here: the observed firing rate only.

Comparison: trials with a short against trials with a long delay from the
center entry to the first flash (split at the median of each session). The
half-change time of the mean firing rate is measured in each group, with the
trials aligned to the first flash and again aligned to the center entry. A
response to the flash has the same half-change time in both groups when
aligned to the flash, and it moves by the difference of the delays when
aligned to the entry; a response to the entry does the opposite. The
comparison is paired within a unit (each unit gives a trace to both groups).

- Trials: the GLM trials of each session of `SESSIONS` (`dmat` windows).
- Units: the flash-excited units (`peaks.load_excited_units`) and the
  flash-suppressed units (`peaks.load_suppressed_units`), each class apart.
  The sampling unit is the unit; the units of all mice are pooled.
- Event alignment: the first flash, and the center entry of the same trials.
- Response: the trial-mean firing rate in `BIN_MS` bins from `WINDOW_MS`,
  divided by the mean firing rate of the unit over all valid bins; then the
  mean ± SEM over units.
- Baseline: no subtraction. The half-change time is where the mean trace of a
  group is half way from its level before the event (`BEFORE_MS`) to its
  extreme after it (`AFTER_MS`: the largest value for excited units, the
  smallest for suppressed units), with linear interpolation between bins.
- Statistic: the half-change time of the long-delay group minus that of the
  short-delay group, on the pooled mean trace, with a hierarchical-bootstrap
  95% interval (mice, then units). The same difference for each mouse is an
  open marker. Reference: the difference of the median delays of the two
  groups (mean over sessions, weighted by units).
- Exclusions: none. Each unit of a class is in both groups.

Panels: a, flash-excited units aligned to the first flash; b, the same
trials aligned to the center entry; c, the difference of the half-change times for
each alignment; d to f, the same for the flash-suppressed units.

The script writes `flash_or_entry.svg` (figures/glm_lean) and
`flash_or_entry.json` (results/glm_lean).

    uv run python -m thesis.ephys.analyses.glm.flash_or_entry
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.fit import build_unit_counts
from thesis.ephys.analyses.glm.flash_kernels import SESSIONS
from thesis.ephys.analyses.glm.peaks import load_excited_units, load_suppressed_units
from thesis.ephys.units import fetch_unit_table
from thesis.plotting import (
    BOOTSTRAPS,
    FIGURE_STYLE,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    label_panels,
    median_marker,
    mouse_marker,
    save_figure,
)

WINDOW_MS = (-150, 250)
BIN_MS = 5
BEFORE_MS = (-150, -50)
AFTER_MS = 30
CENTERS = np.arange(*WINDOW_MS, BIN_MS) + BIN_MS / 2
KINDS = {"excited": ("flash-excited", 1), "suppressed": ("flash-suppressed", -1)}
ALIGNMENTS = {"flash": "first flash", "entry": "center entry"}
GROUPS = {"short": "-", "long": "--"}


def session_traces(session: str) -> dict:
    """Return the mean trace of each unit for each alignment and delay group."""
    subject, stamp = session.split("_", 1)
    prepared = dmat._load_windows(
        Path("results/glm") / session / "stimulus_windows_me.npz"
    )
    trials = dmat._load_selected_trials(prepared)
    alignments, relative = prepared["alignments"], prepared["relative_centers"]
    valid = dmat._valid_bin_mask(prepared)
    first = trials["stim_pulse_times_s"].str[0].to_numpy(dtype=float)
    if not np.allclose(first, alignments):
        raise ValueError(f"{session}: the alignment is not the first flash.")
    delay = first - trials["center_entry_s"].to_numpy(dtype=float)
    masks = {"short": delay <= np.median(delay)}
    masks["long"] = ~masks["short"]
    lags = np.arange(*WINDOW_MS)
    columns = {}
    for name, offset in (("flash", np.zeros(len(delay))), ("entry", -delay)):
        starts = np.rint((offset - relative[0]) / dmat.BINWIDTH_S).astype(int)
        columns[name] = starts[:, None] + lags[None, :]
        if columns[name].min() < 0 or columns[name].max() >= len(relative):
            raise ValueError(f"{session}: the {name} window leaves the model grid.")
    rows = np.arange(len(delay))[:, None]
    units = fetch_unit_table(subject, stamp, 1, 0, include_metrics=False)
    units = units.set_index("unit_id")
    out = {
        "subject": subject,
        "trials": {g: int(m.sum()) for g, m in masks.items()},
        "median_delay_ms": {
            g: float(1000 * np.median(delay[m])) for g, m in masks.items()
        },
    }
    for kind, ids in (
        ("excited", load_excited_units()[session]),
        ("suppressed", load_suppressed_units()[session]),
    ):
        traces = {key: [] for key in ((a, g) for a in ALIGNMENTS for g in GROUPS)}
        for unit_id in sorted(ids):
            spikes = np.asarray(units.loc[unit_id, "spike_times_s"], dtype=float)
            counts = build_unit_counts(alignments, spikes)
            scale = (counts * valid).sum() / (valid.sum() * dmat.BINWIDTH_S)
            counts = counts.reshape(len(delay), -1)
            for (name, group), rows_of in traces.items():
                windows = counts[rows, columns[name]][masks[group]].mean(0)
                rows_of.append(
                    windows.reshape(-1, BIN_MS).mean(-1) / dmat.BINWIDTH_S / scale
                )
        out[kind] = {key: np.asarray(value) for key, value in traces.items()}
    return out


def half_time(trace: np.ndarray, sign: int) -> float:
    """Return the time (ms) at which `trace` is half way to its extreme after 0."""
    before = trace[(CENTERS > BEFORE_MS[0]) & (CENTERS < BEFORE_MS[1])].mean()
    change = sign * (trace - before)
    target = 0.5 * change[CENTERS > AFTER_MS].max()
    start = np.searchsorted(CENTERS, BEFORE_MS[1])
    i = start + int(np.argmax(change[start:] > target))
    # Linear interpolation between the bin before and the first bin above.
    fraction = (target - change[i - 1]) / (change[i] - change[i - 1])
    return float(CENTERS[i - 1] + fraction * BIN_MS)


def shift(short: np.ndarray, long: np.ndarray, sign: int) -> float:
    """Return the half-change time of the long-delay group minus the short one."""
    return half_time(long.mean(0), sign) - half_time(short.mean(0), sign)


def statistics(sessions: list[dict], kind: str) -> dict:
    """Return the half-change times and their difference for each alignment."""
    sign = KINDS[kind][1]
    rng = np.random.default_rng(0)
    counts = np.array([len(d[kind]["flash", "short"]) for d in sessions])
    stats = {
        "units": {d["subject"]: int(n) for d, n in zip(sessions, counts, strict=True)},
        "delay_difference_ms": float(
            np.average(
                [
                    d["median_delay_ms"]["long"] - d["median_delay_ms"]["short"]
                    for d in sessions
                ],
                weights=counts,
            )
        ),
    }
    for name in ALIGNMENTS:
        pairs = [(d[kind][name, "short"], d[kind][name, "long"]) for d in sessions]
        boot = np.empty(BOOTSTRAPS)
        for b in range(BOOTSTRAPS):
            picked = []
            for m in rng.integers(0, len(pairs), len(pairs)):
                units = rng.integers(0, len(pairs[m][0]), len(pairs[m][0]))
                picked.append((pairs[m][0][units], pairs[m][1][units]))
            boot[b] = shift(*map(np.concatenate, zip(*picked, strict=True)), sign)
        short, long = map(np.concatenate, zip(*pairs, strict=True))
        stats[name] = {
            "half_time_ms": {
                "short": half_time(short.mean(0), sign),
                "long": half_time(long.mean(0), sign),
            },
            "long_minus_short_ms": shift(short, long, sign),
            "interval_95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "each_mouse": {
                d["subject"]: shift(*pair, sign)
                for d, pair in zip(sessions, pairs, strict=True)
            },
        }
    return stats


def draw(sessions: list[dict], stats: dict, output: Path, figsize=(7.4, 4.3)) -> None:
    delays = {
        g: np.average(
            [d["median_delay_ms"][g] for d in sessions],
            weights=[sum(d["trials"].values()) for d in sessions],
        )
        for g in GROUPS
    }
    with plt.rc_context(FIGURE_STYLE):
        figure = plt.figure(figsize=figsize)
        grid = figure.add_gridspec(
            2, 3, width_ratios=[2, 2, 1.3], hspace=0.8, wspace=0.5
        )
        axes = []
        for r, (kind, (text, _)) in enumerate(KINDS.items()):
            row = [figure.add_subplot(grid[r, c]) for c in range(3)]
            row[1].sharey(row[0])
            axes.extend(row)
            for axis, (name, event) in zip(row, ALIGNMENTS.items(), strict=False):
                for group, style in GROUPS.items():
                    units = np.concatenate([d[kind][name, group] for d in sessions])
                    mean = units.mean(0)
                    sem = units.std(0, ddof=1) / np.sqrt(len(units))
                    axis.fill_between(
                        CENTERS,
                        mean - sem,
                        mean + sem,
                        color=OBSERVED_COLOR,
                        alpha=0.15,
                        lw=0,
                    )
                    axis.plot(CENTERS, mean, color=OBSERVED_COLOR, ls=style, lw=1.2)
                axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
                axis.set_xlim(*WINDOW_MS)
                axis.set_xlabel(f"time from the {event} (ms)")
            units = sum(stats[kind]["units"].values())
            row[0].set_title(f"{text} units ({units})", fontsize=8, loc="left")
            row[0].set_ylabel("firing rate\n÷ mean firing rate")
            # The difference of the half-change times, for each alignment.
            axis = row[2]
            axis.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
            expected = stats[kind]["delay_difference_ms"]
            axis.axhline(expected, color=REFERENCE_COLOR, ls="--", lw=0.8)
            if r == 0:
                axis.text(
                    1.03,
                    expected,
                    "delay\ndifference",
                    transform=axis.get_yaxis_transform(),
                    va="center",
                    fontsize=6,
                    color=REFERENCE_COLOR,
                )
            for x, name in enumerate(ALIGNMENTS):
                s = stats[kind][name]
                for offset, (subject, value) in zip(
                    np.linspace(-0.24, 0.24, len(s["each_mouse"])),
                    s["each_mouse"].items(),
                    strict=True,
                ):
                    median_marker(
                        axis, x + offset, value, mouse_marker(subject), "0.4", 4.5
                    )
                value = s["long_minus_short_ms"]
                axis.errorbar(
                    x,
                    value,
                    yerr=[
                        [value - s["interval_95"][0]],
                        [s["interval_95"][1] - value],
                    ],
                    fmt="o",
                    ms=5,
                    color=OBSERVED_COLOR,
                    capsize=2,
                    zorder=6,
                )
            axis.set_xlim(-0.5, 1.5)
            axis.set_xticks([0, 1], [] if r == 0 else ["first\nflash", "center\nentry"])
            if r == 1:
                axis.set_xlabel("aligned to the")
            axis.set_ylabel("half-change time,\nlong − short delay (ms)")
        axes[1].set_title(
            "delay from the entry to the first flash\n"
            f"solid {delays['short']:.0f} ms, dashed {delays['long']:.0f} ms",
            fontsize=6.5,
        )
        axes[5].text(
            0.04,
            0.4,
            "open markers:\neach mouse",
            transform=axes[5].transAxes,
            va="center",
            fontsize=6,
        )
        label_panels(axes, x=-0.2, y=1.05)
        print(save_figure(figure, output))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("results/glm_lean"))
    args = parser.parse_args()
    if args.out.resolve() == Path("results/glm").resolve():
        raise ValueError("Write under results/glm_lean, not results/glm.")
    sessions = [session_traces(s) for s in SESSIONS]
    stats = {kind: statistics(sessions, kind) for kind in KINDS}
    report = {
        "window_ms": WINDOW_MS,
        "bin_ms": BIN_MS,
        "trials": {s: d["trials"] for s, d in zip(SESSIONS, sessions, strict=True)},
        "median_delay_ms": {
            s: d["median_delay_ms"] for s, d in zip(SESSIONS, sessions, strict=True)
        },
        **stats,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "flash_or_entry.json").write_text(json.dumps(report, indent=1))
    draw(sessions, stats, args.out / "flash_or_entry")


if __name__ == "__main__":
    main()
