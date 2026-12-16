"""Compare population flash timing, width and amplitude across center exit.

Run with the latency analysis directory as argument. Each mouse contributes
one paired contrast. Use the same >=2 Hz quality-passing neurons and nonfirst
flashes following >=280 ms gaps, with complete -40 to 120 ms windows through
response entry and no in-port window crossing exit. Subtract each flash's
-40 to 0 ms mean. Use equal neuron weights and 1 ms bins. Check sensitivity
to smoothing and to excluding subsequent flashes in the response window.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from thesis.plotting import FIGURE_STYLE, PERIOD_COLORS, REFERENCE_COLOR, mouse_marker


def measure(y, trials, weights, sigma=3, radius=5):
    """Bootstrap trial means and score amplitude using other trials for timing."""
    ids, inverse = np.unique(trials, return_inverse=True)
    w = weights[:, ids]
    total = np.zeros((len(ids), y.shape[1]))
    np.add.at(total, inverse, y)
    count = np.bincount(inverse)
    n = w @ count
    smooth = gaussian_filter1d(total, sigma, axis=1)
    traces = (w @ smooth) / n[:, None]
    peak = 55 + traces[:, 55:110].argmax(1)
    height = traces[np.arange(len(peak)), peak]
    below = traces < height[:, None] / 2
    x = np.arange(y.shape[1])
    left = np.where(below & (x < peak[:, None]), x, -1).max(1)
    right = np.where(below & (x > peak[:, None]), x, len(x)).min(1)
    width = (right - left - 1).astype(float)
    width[(left < 40) | (right == len(x)) | (height <= 0)] = np.nan
    # Drop all copies of each test trial before selecting the peak.
    local = smooth[:, 55:110]
    pooled = w @ local
    amplitude = np.zeros(len(n))
    cumulative = np.pad(total.cumsum(1), ((0, 0), (1, 0)))
    for i in range(len(ids)):
        center = 55 + (pooled - w[:, i, None] * local[i]).argmax(1)
        amplitude += w[:, i] * (
            cumulative[i, center + radius + 1] - cumulative[i, center - radius]
        )
    amplitude /= n * (2 * radius + 1)
    area = (w @ total[:, 55:].sum(1)) / n / 1000
    return np.column_stack([peak - 40, width, amplitude, area]), traces


def run(root):
    rng = np.random.default_rng(20261215)
    rows = []

    for f in sorted(root.glob("GRB*.npz")):
        data = np.load(f)
        events = np.load(root / f"events_{f.stem}.npy")
        tr, after, gap, nxt, _ = events.T
        np.testing.assert_array_equal(
            events[:, :3], np.column_stack([data[k] for k in ("trial", "after", "gap")])
        )
        y = data["spikes"].mean(0) * 1000
        y -= y[:, :40].mean(1, keepdims=True)
        _, tr = np.unique(tr, return_inverse=True)
        n = tr.max() + 1
        w = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, 3000)])
        for label, sigma, radius in [
            ("main", 3, 5),
            ("isolated", 3, 5),
            ("narrow", 2, 5),
            ("broad", 5, 5),
            ("wide_peak", 3, 10),
        ]:
            values = []
            curves = []
            for j in (0, 1):
                mask = (gap == 7) & (after == j)
                if label == "isolated":
                    mask &= nxt > 119
                result, trace = measure(
                    y[mask], tr[mask], w if label == "main" else w[:1], sigma, radius
                )
                values.append(result)
                curves.append(trace)
            if label == "main":
                np.savez_compressed(
                    root / f"shape_{f.stem}.npz", values=values, curves=curves
                )
            for k, metric in enumerate(
                ["peak_ms", "width_ms", "amplitude_hz", "net_spikes"]
            ):
                a, b = np.array(values)[:, :, k]
                delta = b - a
                lo, hi = (
                    np.nanpercentile(delta[1:], [2.5, 97.5])
                    if label == "main"
                    else (np.nan, np.nan)
                )
                rows.append(
                    [
                        f.stem,
                        label,
                        metric,
                        a[0],
                        b[0],
                        delta[0],
                        lo,
                        hi,
                        np.isfinite(delta[1:]).sum(),
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns=[
            "mouse",
            "analysis",
            "metric",
            "in_port",
            "after_exit",
            "difference",
            "lo",
            "hi",
            "valid_draws",
        ],
    )
    df.to_csv(root / "shape.csv", index=False)
    for metric, g in df[df.analysis == "main"].groupby("metric"):
        d = g.difference
        print(
            metric,
            g[["in_port", "after_exit", "difference"]].mean().values,
            np.round(t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.sem()), 4),
        )
        print(g.round(3).to_string(index=False))
    print(df.groupby(["analysis", "metric"]).difference.mean().unstack())
    print(
        df[df.analysis == "isolated"].pivot(
            index="mouse", columns="metric", values="difference"
        )
    )
    return df


def plot(out, df):
    df = df[df.analysis == "main"]
    colors = list(PERIOD_COLORS.values())
    x = np.arange(-40, 120)
    with plt.rc_context(
        {
            **FIGURE_STYLE,
            "font.size": 14,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
        }
    ):
        fig = plt.figure(figsize=(14, 7.4))
        grid = fig.add_gridspec(
            2,
            4,
            left=0.085,
            right=0.987,
            bottom=0.12,
            top=0.89,
            hspace=0.68,
            wspace=0.34,
        )
        for i, m in enumerate(df.mouse.unique()):
            ax = fig.add_subplot(grid[0, i])
            ax.text(
                -0.18,
                1.08,
                "abcd"[i],
                transform=ax.transAxes,
                weight="bold",
                fontsize=17,
            )
            ax.set_title(m, fontsize=15)
            ax.axvline(0, c=REFERENCE_COLOR, ls="--", lw=1)
            ax.axhline(0, c=REFERENCE_COLOR, lw=1)
            d = np.load(out / f"shape_{m}.npz")
            for j, color in enumerate(colors):
                z = d["curves"][j]
                lo, hi = np.percentile(z[1:], [2.5, 97.5], axis=0)
                ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0)
                ax.plot(x, z[0], color=color, lw=2.2)
                k = int(d["values"][j, 0, 0]) + 40
                h = z[0, k] / 2
                left = np.where(z[0, :k] < h)[0][-1] + 1
                r = np.where(z[0, k:] < h)[0][0] + k
                ax.plot(
                    [x[left], x[r]],
                    [h, h],
                    color=color,
                    lw=2.2,
                    marker="|",
                    ms=9,
                    mew=1.6,
                )
                ax.plot(x[k], z[0, k], "o", color=color, ms=7, mec="white")
            ax.set(xlim=(-30, 119), xticks=[0, 50, 100], xlabel="time from flash (ms)")
            if i == 0:
                ax.set_ylabel("change in rate (spikes/s)")
        for j, label in enumerate(["in port", "after exit"]):
            fig.text(
                0.44 + 0.15 * j,
                0.99,
                label,
                color=colors[j],
                ha="center",
                va="top",
                weight="bold",
                fontsize=16,
            )
        for i, (metric, title, unit) in enumerate(
            [
                ("peak_ms", "time to peak", "ms"),
                ("width_ms", "width at half peak", "ms"),
                ("amplitude_hz", "held-out peak", "spikes/s"),
                ("net_spikes", "net spikes", "spikes/neuron"),
            ]
        ):
            ax = fig.add_subplot(grid[1, i])
            ax.text(
                -0.18,
                1.06,
                "efgh"[i],
                transform=ax.transAxes,
                weight="bold",
                fontsize=17,
            )
            ax.axvline(0, c=REFERENCE_COLOR, ls="--", lw=1)
            data = df[df.metric == metric]
            for j, r in enumerate(data.itertuples()):
                ax.hlines(j, r.lo, r.hi, color="0.32", lw=1.6)
                ax.plot(
                    r.difference,
                    j,
                    marker=mouse_marker(r.mouse),
                    mec="black",
                    mfc="white",
                    ms=9,
                    mew=1.8,
                )
            ax.set(
                yticks=range(4),
                yticklabels=data.mouse if i == 0 else [],
                ylim=(3.5, -0.5),
                xlabel=unit,
            )
            ax.margins(x=0.1)
            ax.locator_params(axis="x", nbins=4)
            ax.set_title(title, fontsize=15)
        fig.text(0.53, 0.005, "after exit − in port", ha="center", fontsize=15)
        fig.savefig(out / "shape.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plot(root, run(root))
