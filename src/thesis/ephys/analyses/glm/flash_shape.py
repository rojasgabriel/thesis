"""Compare population flash timing, width and amplitude across center exit.

Run with the latency analysis directory as argument. Each mouse contributes
one paired contrast. Use the same >=2 Hz quality-passing units and nonfirst
flashes following >=280 ms gaps, with complete -40 to 120 ms windows through
response entry and no in-port window crossing exit. Subtract each flash's
-40 to 0 ms mean. Divide each unit by its mean rate (`rate`), then use equal
unit weights and 1 ms bins. Check sensitivity
to smoothing and to excluding subsequent flashes in the response window.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from thesis.plotting import (
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_marker,
)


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
    area = (w @ total[:, 55:].mean(1)) / n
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
        y = (data["spikes"] / data["rate"][:, None, None]).mean(0) * 1000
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
            for k, metric in enumerate(["peak_ms", "width_ms", "peak", "mean"]):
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
    mice = list(df.mouse.unique())
    x = np.arange(-40, 120)
    with plt.rc_context(SLIDE_STYLE):
        fig = plt.figure(figsize=(14, 7.8))
        grid = fig.add_gridspec(2, 4, hspace=0.5, wspace=0.2)
        top = [fig.add_subplot(grid[0, 0])]
        top += [fig.add_subplot(grid[0, i], sharey=top[0]) for i in range(1, 4)]
        low = [fig.add_subplot(grid[1, i]) for i in range(4)]
        for i, (ax, m) in enumerate(zip(top, mice, strict=True)):
            ax.set_title(m, pad=8)
            ax.axvline(0, c=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.axhline(0, c=REFERENCE_COLOR, lw=1, zorder=0)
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
                if i == 0:
                    ax.text(
                        0.97,
                        0.97 - 0.12 * j,
                        ["in-port", "post-exit"][j],
                        color=color,
                        ha="right",
                        va="top",
                        transform=ax.transAxes,
                    )
            ax.set(xlim=(-30, 119), xticks=[0, 50, 100], xlabel="time from flash (ms)")
        top[0].set_ylabel("change from pre-flash\n(÷ mean rate)")
        for i, (ax, (metric, label)) in enumerate(
            zip(
                low,
                [
                    ("peak_ms", "time to peak (ms)"),
                    ("width_ms", "width at half peak (ms)"),
                    ("peak", "peak (÷ mean rate)"),
                    ("mean", "mean, 15-120 ms\n(÷ mean rate)"),
                ],
                strict=True,
            )
        ):
            ax.axvline(0, c=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            data = df[df.metric == metric]
            for j, r in enumerate(data.itertuples()):
                ax.hlines(j, r.lo, r.hi, color="black", lw=1.6)
                marker = mouse_marker(r.mouse)
                ax.plot(
                    r.difference, j, marker, mec="black", mfc="white", ms=9, mew=1.8
                )
            ax.set(
                yticks=range(4),
                yticklabels=mice if i == 0 else [],
                ylim=(3.5, -0.5),
                xlabel=f"post-exit minus in-port,\n{label}",
            )
            ax.margins(x=0.1)
            ax.locator_params(axis="x", nbins=4)
        label_panels([*top, *low], x=-0.16, y=1.04, size=17)
        fig.savefig(out / "shape.svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plot(root, run(root))
