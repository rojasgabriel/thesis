"""The observed flash response by inter-flash interval (IFI), in-port and post-exit.

Question (committee, 2026-12-11): how does the response to a flash change with
the IFI, and is it larger post-exit than in-port at the same IFI? The PSTHs and
the per-IFI numbers of the committee deck did not agree at the ≥280 ms IFI.
Here the traces and the numbers come from the same units, the same traces and
the same measure, so that a reader can find each number on its trace.

Comparison: post-exit against in-port flashes of the same IFI group, paired by
unit; and the IFI groups against each other. Observed data only, no model.

- Units, trials, alignment and exclusions: those of `checks.py` (the fitted
  units of the four sessions; its flash windows: an in-port flash only if its
  window ends before the center exit, a post-exit flash at or after the exit
  in the valid bins). A unit enters if its mean firing rate is
  `in_port_vs_exit.MIN_RATE_HZ` or more. No split by response class.
- IFI groups: the gap from the flash before, in 40-ms slots (`checks`
  keys 1 to 7); the last group holds every IFI of 280 ms or more (median
  about 320-400 ms by session; post-exit IFIs a little longer than in-port).
  For a post-exit flash the flash before can be in the port.
- Paired unit set: in one IFI group a unit is used only if it has
  `flash_recovery.MIN_FLASHES` flashes in both periods, so all panels of one
  IFI hold the same units. An IFI group is shown only if these units come from
  all mice; the others (post-exit 200 and 240 ms: one mouse) are listed in
  the JSON under "dropped".
- Firing rate ÷ the mean firing rate of the unit, 10-ms bins, flash at 0.
- Baseline: the pre-stimulus rate of each unit, the mean from -40 to 0 ms
  before the first flash of the trial (mouse at rest in the port; the
  first-flash windows of `checks`). The same baseline is taken off the in-port
  and the post-exit traces (the rule of `peaks.py`), so the higher rate
  before a post-exit flash stays visible as a shift of the trace above 0.
- Response: `peaks.window_peak` of each unit's trace (the mean within ±20 ms
  of its largest 10-ms bin with a center from 30 to 120 ms) minus the
  baseline. Summary: mean ± SEM over units (the sampling unit is the unit; the
  units of all mice are pooled; per-mouse counts are in the JSON).
- Why the number is not the top of the mean trace: each unit has its own
  peak bin, the peak is a 40-ms mean and not one bin, and the search starts
  at 30 ms. Post-exit, many units peak at 20-30 ms, before the search window,
  so the tallest bin of the mean trace there is not in the measure. The dotted
  line in a, b marks the start of the search; the dot next to each trace is
  the value of c, at the median peak latency of the units. The dots sit above
  the mean traces: each unit's own largest bin is taken, which noise biases
  upward (some units peak at the 115-ms edge).

Panels: a, b, mean ± SEM over units of the trace of each IFI, in-port and
post-exit (light to full period color: short to long IFI); c, the response of
each IFI, in-port and post-exit.

Writes results/glm/models/<model>/flash_by_ifi.json and
figures/glm/models/<model>/flash_by_ifi.svg; run `checks` first:

    uv run python -m thesis.ephys.analyses.glm.flash_by_ifi
"""

from __future__ import annotations

import argparse
import json
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from thesis.ephys.analyses.glm.checks import CENTERS_MS, OUT
from thesis.ephys.analyses.glm.flash_recovery import BASELINE
from thesis.ephys.analyses.glm.in_port_vs_exit import MIN_RATE_HZ
from thesis.ephys.analyses.glm.peaks import PEAK_MS, window_peak
from thesis.plotting import (
    FIGURE_STYLE,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    label_panels,
    save_figure,
)

IFIS = {k: f"{40 * k}" for k in range(1, 7)} | {7: "≥280"}  # `checks` gap keys
PERIODS = {  # name: (color, `checks` key of an IFI group)
    "in-port": (PERIOD_COLORS["in port"], lambda k: k),
    "post-exit": (PERIOD_COLORS["after exit"], lambda k: ("after", k)),
}
SEARCH = (CENTERS_MS >= PEAK_MS[0] - 1e-6) & (CENTERS_MS < PEAK_MS[1] - 1e-6)


def shade(color, k: int):
    """The period color mixed with white: IFI 40 ms lightest (45 %), ≥280 ms the full color."""
    f = 0.45 + 0.55 * (k - 1) / 6
    return tuple(1 - f * (1 - c) for c in to_rgb(color))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="M5")
    model = parser.parse_args().model
    data = pickle.loads((OUT / model / "checks_units.pkl").read_bytes())
    units = [
        (d["subject"], u)
        for d in data
        for u in d["units"]
        if u["mean_rate_hz"] >= MIN_RATE_HZ
    ]
    mice = sorted({d["subject"] for d in data})
    subjects = np.array([s for s, _ in units])
    prestim = np.array(
        [u["trace", "first flash"][0][BASELINE].mean() for _, u in units]
    )

    groups, report = {}, {"model": model, "dropped": {}, "ifi": {}}
    for k, label in IFIS.items():
        # unit, period, bin; minus the pre-stimulus baseline of the unit
        traces = np.array(
            [[u["trace", get(k)][0] for _, get in PERIODS.values()] for _, u in units]
        )
        traces -= prestim[:, None, None]
        keep = np.isfinite(traces).all((1, 2)) & np.isfinite(prestim)
        present = sorted(set(subjects[keep]))
        if present != mice:
            report["dropped"][label] = {
                p: sorted(set(subjects[np.isfinite(traces[:, i]).all(1)]))
                for i, p in enumerate(PERIODS)
            }
            continue
        traces = traces[keep]
        peak = window_peak(traces, CENTERS_MS)  # unit, period
        latency = CENTERS_MS[SEARCH][traces[..., SEARCH].argmax(-1)]
        sem = peak.std(0, ddof=1) / np.sqrt(len(peak))
        change = peak[:, 1] - peak[:, 0]
        groups[k] = (traces, peak, latency)
        report["ifi"][label] = {
            "units": ", ".join(f"{m} {int((subjects[keep] == m).sum())}" for m in mice),
            "n_units": int(keep.sum()),
            "post-exit minus in-port": {
                "mean": float(change.mean()),
                "sem": float(change.std(ddof=1) / np.sqrt(len(change))),
            },
            **{
                p: {
                    "response_mean": float(peak[:, i].mean()),
                    "response_sem": float(sem[i]),
                    "pre-flash_level_mean": float(traces[:, i, BASELINE].mean()),
                    "median_peak_latency_ms": float(np.median(latency[:, i])),
                    "mean_trace": traces[:, i].mean(0).round(4).tolist(),
                    "sem_trace": (traces[:, i].std(0, ddof=1) / np.sqrt(len(traces)))
                    .round(4)
                    .tolist(),
                }
                for i, p in enumerate(PERIODS)
            },
        }
    report["pre-stimulus baseline"] = "-40 to 0 ms before the first flash, per unit"
    report["centers_ms"] = CENTERS_MS.tolist()

    with plt.rc_context(FIGURE_STYLE):
        figure = plt.figure(figsize=(7.6, 2.5))
        grid = figure.add_gridspec(1, 3, wspace=1.0)
        trace_axes = [figure.add_subplot(grid[0, i]) for i in range(2)]
        trace_axes[1].sharey(trace_axes[0])
        summary = figure.add_subplot(grid[0, 2])
        for i, (axis, (name, (color, _))) in enumerate(
            zip(trace_axes, PERIODS.items(), strict=True)
        ):
            lines = [("IFI", "0.3")]
            for k, (traces, peak, latency) in groups.items():
                c = shade(color, k)
                mean = traces[:, i].mean(0)
                sem = traces[:, i].std(0, ddof=1) / np.sqrt(len(traces))
                axis.fill_between(
                    CENTERS_MS, mean - sem, mean + sem, color=c, alpha=0.2, lw=0
                )
                axis.plot(CENTERS_MS, mean, color=c, lw=1.2)
                axis.plot(
                    np.median(latency[:, i]), peak[:, i].mean(), "o", ms=4,
                    mfc=c, mec="white", mew=0.6, zorder=5,
                )  # fmt: skip
                lines.append((f"{IFIS[k]} ms", c))
            lines.append(("dot: value\nin c", "0.3"))
            for row, (text, c) in enumerate(lines):
                axis.text(
                    1.03, 1.0 - 0.1 * row, text, color=c,
                    transform=axis.transAxes, ha="left", va="top", fontsize=6.5,
                )  # fmt: skip
            axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.7)
            axis.axvline(PEAK_MS[0], color=REFERENCE_COLOR, ls=":", lw=0.8)
            axis.axhline(0, color=REFERENCE_COLOR, lw=0.6)
            axis.set_xlim(CENTERS_MS[0] - 5, CENTERS_MS[-1] + 5)
            axis.set_xlabel("time from the flash (ms)")
            axis.set_title(f"{name} flashes", color=color, fontsize=8)
        trace_axes[0].text(
            PEAK_MS[0] + 2, 0.02, "peak search\nfrom 30 ms", color="0.45",
            transform=trace_axes[0].get_xaxis_transform(), fontsize=6, va="bottom",
        )  # fmt: skip
        trace_axes[0].set_ylabel("firing rate ÷ mean,\nminus pre-stimulus")

        x = np.arange(len(groups))
        for i, (name, (color, _)) in enumerate(PERIODS.items()):
            values = [g[1][:, i] for g in groups.values()]
            mean = [v.mean() for v in values]
            sem = [v.std(ddof=1) / np.sqrt(len(v)) for v in values]
            summary.errorbar(
                x + (i - 0.5) * 0.12, mean, sem, color=color, marker="o", ms=4,
                lw=1.2, capsize=0,
            )  # fmt: skip
        summary.text(
            0.03, 0.97, "post-exit", color=PERIODS["post-exit"][0],
            transform=summary.transAxes, va="top", fontsize=7,
        )  # fmt: skip
        summary.text(
            0.97, 0.04, "in-port", color=PERIODS["in-port"][0],
            transform=summary.transAxes, ha="right", va="bottom", fontsize=7,
        )  # fmt: skip
        summary.axhline(0, color=REFERENCE_COLOR, lw=0.6)
        summary.set_xticks(x, [IFIS[k] for k in groups], fontsize=7)
        summary.set_xlabel("inter-flash interval (ms)")
        summary.set_ylabel("flash response (window peak\nminus pre-stimulus)")
        counts = {v["n_units"] for v in report["ifi"].values()}
        summary.set_title(
            f"{counts.pop()} units, {len(mice)} mice, mean ± SEM"
            if len(counts) == 1
            else "units: see JSON",
            color="0.3", fontsize=6.5,
        )  # fmt: skip
        label_panels([*trace_axes, summary], x=-0.3, y=1.08)
        print(save_figure(figure, OUT / model / "flash_by_ifi"))
    output = OUT / model / "flash_by_ifi.json"
    output.write_text(json.dumps(report, indent=1))
    print(output)
    for label, v in report["ifi"].items():
        print(label, v["units"], *(f"{p} {v[p]['response_mean']:.2f}" for p in PERIODS))


if __name__ == "__main__":
    main()
