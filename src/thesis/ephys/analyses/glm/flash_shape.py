"""Does the population flash response get earlier and sharper after center exit?

Comparison: in-port against post-exit flashes, paired within each mouse.
Sessions: the main session of each mouse (`trials.SESSIONS`), given as
`GRB*.npz` + `events_GRB*.npy` in the directory given as argument.
Units: the >=2 Hz quality-passing units of both signs; each unit is divided by
its mean rate (`rate`), and units get equal weights. Exclusions: nonfirst
flashes after >=280 ms gaps, with complete -40 to 120 ms windows through
response entry and no in-port window crossing exit. Alignment: the flash.
Baseline: the pre-stimulus rate of each unit (-40 to 0 ms before the first flash
of the trial, `peaks.prestim_rate` from `prestim/<session>.npz`), the same for
both contexts. With it a firing level before the flash that differs from the
pre-stimulus rate adds to the evoked sum and moves the time; the printed check
"local_baseline" takes the -40 to 0 ms mean of each flash instead. This data
has no empty slots, so flash minus empty slot is in `flash_gain_latency`.

Measures, on the raw mean trace (1 ms bins) of each mouse and context:
- time: `peaks.evoked_time(0.25)`, when 25 % of the evoked spikes from 0 to
  80 ms have arrived. One gain for all units does not
  move it (different gains of early and late units can). A response that
  only narrows around the same peak also gives an earlier 25 % time.
- duration: `evoked_time(0.75) - evoked_time(0.25)`.
- peak: mean of the 10 ms bins within 20 ms of the largest bin from 20 ms on
  (`peaks.window_peak`, search from 20 ms: the post-exit peak is near 25 ms).
- mean: the mean evoked firing from 15 to 120 ms.
Nothing is measured on smoothed data. The traces in panel a are smoothed with
a 2 ms Gaussian for display only.

The post-exit trace falls below the baseline after the peak. `evoked_time` uses
the largest value of the running sum, so this dip does not change the times.

Sampling unit: the mouse. Intervals per mouse (csv, printout) are 95 %
percentile intervals over 3000 trial resamples. The figure shows the mean of
the mice +- SEM between mice; single mice are light markers. Printed checks:
fraction 0.10 / 0.50, end 70 / 100 ms, and isolated flashes (no next flash
within 119 ms).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import peaks
from thesis.plotting import (
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_marker,
)

START_MS = 20
BIN_MS = np.arange(-35, 120, 10)  # centers of the 10 ms bins
METRICS = ["time_ms", "duration_ms", "peak", "mean"]
CONTEXTS = ["in-port", "post-exit"]
# analysis: (fraction, end_ms, isolated only, baseline = 40 ms before each flash)
CHECKS = {
    "main": (0.25, 80, False, False),
    "isolated": (0.25, 80, True, False),
    "fraction_0.10": (0.10, 80, False, False),
    "fraction_0.50": (0.50, 80, False, False),
    "end_70": (0.25, 70, False, False),
    "end_100": (0.25, 100, False, False),
    "local_baseline": (0.25, 80, False, True),
}


def window_peak(binned):
    """Return the `peaks.window_peak` measure with the search from `START_MS`."""
    # Local copy: switch to `peaks.window_peak(start_ms=...)` once it is merged.
    search = (BIN_MS >= START_MS) & (BIN_MS < peaks.PEAK_MS[1])
    at = BIN_MS[search][np.argmax(binned[..., search], axis=-1)]
    near = np.abs(BIN_MS - at[..., None]) <= peaks.PEAK_HALF_MS
    return (binned * near).sum(-1) / near.sum(-1)


def measure(traces, fraction=0.25, end_ms=80):
    """Return time, duration, peak and mean of raw traces (draw, 1 ms bin)."""
    time, start, stop = (
        peaks.evoked_time(traces, f, end_ms, baseline=0) for f in (fraction, 0.25, 0.75)
    )
    peak = window_peak(traces.reshape(len(traces), -1, 10).mean(-1))
    return np.column_stack([time, stop - start, peak, traces[:, 55:].mean(1)])


def run(root):
    rng = np.random.default_rng(20261215)
    rows, curves = [], {}
    for f in sorted(root.glob("GRB*.npz")):
        data = np.load(f)
        events = np.load(root / f"events_{f.stem}.npy")
        tr, after, gap, nxt, _ = events.T
        np.testing.assert_array_equal(
            events[:, :3], np.column_stack([data[k] for k in ("trial", "after", "gap")])
        )
        y = (data["spikes"] / data["rate"][:, None, None]).mean(0) * 1000
        session = next(s for s in SESSIONS if s.startswith(f.stem))
        prestim = peaks.prestim_rate(root / "prestim" / f"{session}.npz").mean()
        shared, local = y - prestim, y - y[:, :40].mean(1, keepdims=True)
        _, tr = np.unique(tr, return_inverse=True)
        n = tr.max() + 1
        w = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, 3000)])
        for label, (fraction, end_ms, isolated, own) in CHECKS.items():
            y = local if own else shared
            values = []
            for j in (0, 1):
                mask = (gap == 7) & (after == j) & ((nxt > 119) | (not isolated))
                total = np.zeros((n, y.shape[1]))
                np.add.at(total, tr[mask], y[mask])
                ww = w if label == "main" else w[:1]
                traces = (ww @ total) / (ww @ np.bincount(tr[mask], minlength=n))[
                    :, None
                ]
                if label == "main":
                    curves.setdefault(f.stem, []).append(traces[0])
                values.append(measure(traces, fraction, end_ms))
            for k, metric in enumerate(METRICS):
                a, b = values[0][:, k], values[1][:, k]
                delta = b - a
                lo, hi = (
                    np.nanpercentile(delta[1:], [2.5, 97.5])
                    if label == "main"
                    else (np.nan, np.nan)
                )
                valid = np.isfinite(delta[1:]).sum()
                rows.append(
                    [f.stem, label, metric, a[0], b[0], delta[0], lo, hi, valid]
                )
    df = pd.DataFrame(
        rows,
        columns=[
            "mouse",
            "analysis",
            "metric",
            "in_port",
            "post_exit",
            "difference",
            "lo",
            "hi",
            "valid_draws",
        ],
    )
    df.to_csv(root / "shape.csv", index=False)
    for metric, g in df[df.analysis == "main"].groupby("metric", sort=False):
        both = g.dropna(subset=["difference"])  # paired: mice with both values
        d = both.difference
        print(
            metric,
            f"mean of {len(d)} mice (in-port, post-exit, difference):",
            both[["in_port", "post_exit", "difference"]].mean().round(3).values,
            "SEM",
            round(d.sem(), 3),
            "t 95%",
            np.round(t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.sem()), 3),
        )
        print(g.round(3).to_string(index=False))
    print("difference, mean of mice:")
    print(df.groupby(["analysis", "metric"], sort=False).difference.mean().unstack())
    print("difference per mouse:")
    print(
        df.pivot_table(
            index=["analysis", "mouse"],
            columns="metric",
            values="difference",
            sort=False,
        ).round(3)
    )
    return df, curves


def plot(out, df, curves):
    df = df[df.analysis == "main"]
    colors = list(PERIOD_COLORS.values())
    x = np.arange(-40, 120)
    with plt.rc_context(SLIDE_STYLE):
        fig = plt.figure(figsize=(18, 4.2))
        grid = fig.add_gridspec(1, 5, width_ratios=[2, 1.3, 1.3, 1.3, 1.3], wspace=0.75)
        axes = [fig.add_subplot(grid[0, i]) for i in range(5)]
        ax = axes[0]
        ax.axvline(0, c=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        ax.axhline(0, c=REFERENCE_COLOR, lw=1, zorder=0)
        for j, color in enumerate(colors):
            z = gaussian_filter1d(np.array([c[j] for c in curves.values()]), 2, axis=1)
            m, s = z.mean(0), z.std(0, ddof=1) / np.sqrt(len(z))
            ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0)
            ax.plot(x, m, color=color, lw=2.2)
            ax.text(
                0.97,
                0.95 - 0.12 * j,
                CONTEXTS[j],
                color=color,
                ha="right",
                va="top",
                transform=ax.transAxes,
            )
        ax.set(
            xlim=(-30, 119),
            xticks=[0, 50, 100],
            xlabel="time from flash (ms)",
            ylabel="change from pre-stimulus\n(÷ mean rate)",
        )
        for ax, (metric, label) in zip(
            axes[1:],
            [
                ("time_ms", "time to 25 % of\nevoked spikes (ms)"),
                ("duration_ms", "duration, 25-75 %\nof evoked spikes (ms)"),
                ("peak", "peak (÷ mean rate)"),
                ("mean", "mean, 15-120 ms\n(÷ mean rate)"),
            ],
            strict=True,
        ):
            g = df[df.metric == metric]
            both = g.dropna(subset=["difference"])  # paired: mice with both values
            for r in g.itertuples():
                ax.plot(
                    [0, 1], [r.in_port, r.post_exit], color="0.75", lw=0.8, zorder=1
                )
                for xi, v in ((0, r.in_port), (1, r.post_exit)):
                    ax.plot(
                        xi,
                        v,
                        mouse_marker(r.mouse),
                        mfc="none",
                        mec="0.6",
                        ms=7,
                        zorder=2,
                    )
            for xi, col, color in (
                (0, "in_port", colors[0]),
                (1, "post_exit", colors[1]),
            ):
                v = both[col]
                ax.errorbar(
                    xi,
                    v.mean(),
                    v.sem(),
                    fmt="o",
                    color=color,
                    ms=9,
                    lw=2.2,
                    capsize=0,
                    zorder=3,
                )
            ax.set(xlim=(-0.5, 1.5), xticks=[0, 1], xticklabels=CONTEXTS, ylabel=label)
            ax.locator_params(axis="y", nbins=4)
        label_panels(axes[:1], x=-0.12, y=1.06, size=17)
        label_panels([None, *axes[1:]], x=-0.25, y=1.06, size=17)
        fig.savefig(out / "shape.svg", bbox_inches="tight")
        fig.savefig(out / "shape.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plot(root, *run(root))
