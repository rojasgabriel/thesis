"""Ask why the population flash response is sharper after the center exit.

Two explanations: each unit responds more sharply, or the units respond more
nearly at the same time. Run with the latency analysis directory as argument.

Comparison: post-exit against in-port flashes in the same units (a paired
contrast for each mouse). Units: >=2 spikes/s. Flashes: nonfirst, after a gap
of >=280 ms, with a complete window before the response entry; no in-port
window crosses the exit. Time is aligned to the flash; the response window is
15-70 ms. Baseline: the mean of each unit 40-0 ms before the flash, as in
flash_shape. The "centered" control removes the mean of the response window
instead, so an offset after the flash cannot count as a response; it makes
every width look shorter. Sampling unit: the mouse. Intervals of one mouse
resample its trials and its units (1000 draws); for synchrony, a jackknife over
trials with a normal approximation.

Every product multiplies two different trials, so spiking noise adds no bias:
- own size: the RMS response of a unit, from products of the unit with itself.
- own width: the time shift that halves the match of a unit's response with
  itself. A latency difference between units does not change it.
- alignment: the product between different units divided by the product of a
  unit with itself. 1 means the same time course in all units, 0 means none shared.
- synchrony: the excess of spike pairs of two units within 2 ms on the same
  flash, over pairs from different trials, per 1000 unit pairs and flash.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from thesis.plotting import FIGURE_STYLE, PERIOD_COLORS, REFERENCE_COLOR, mouse_marker

LAGS = 40
DRAWS = 1000
METRICS = ["own_size", "own_width", "alignment", "synchrony"]
# label: (start ms, stop ms, remove the window mean, only flashes with no flash for 120 ms)
ANALYSES = {
    "main": (15, 70, False, False),
    "isolated": (15, 70, False, True),
    "centered": (15, 70, True, False),
    "wide": (0, 100, False, False),
}


def lag_products(x):
    """Return the mean product of the last axis with itself at each time shift."""
    n = x.shape[-1]
    return np.stack(
        [(x[..., : n - k] * x[..., k:]).sum(-1) / n for k in range(LAGS)], -1
    )


def half_width(curve):
    """Return the first time shift (ms, interpolated) at half of the zero-shift value."""
    below = np.flatnonzero(curve < curve[0] / 2)
    if curve[0] <= 0 or not len(below):
        return np.nan
    k = below[0]
    return k - 1 + (curve[k - 1] - curve[0] / 2) / (curve[k - 1] - curve[k])


def prepare(spikes, trials, start, stop, center):
    """Sum the flashes of each trial and remove the baseline."""
    _, ids = np.unique(trials, return_inverse=True)
    totals = np.zeros((ids.max() + 1, spikes.shape[0], spikes.shape[2]))
    np.add.at(totals, ids, spikes.transpose(1, 0, 2) * 1000.0)
    x = gaussian_filter1d(totals, 2, axis=2)[..., 40 + start : 40 + stop]
    baseline = x if center else totals[..., :40]
    return x - baseline.mean(-1, keepdims=True), np.bincount(ids)


def shape(x, flashes, w, v, own_trial):
    """Own and between-unit lag products; w and v weight the trials and the units.

    The terms of w**2 and v**2 remove products of a trial, or a unit, with a
    copy of itself.
    """
    pairs = (w @ flashes) ** 2 - w**2 @ flashes**2
    total = np.tensordot(w, x, 1)
    own = (lag_products(total) - np.tensordot(w**2, own_trial, 1)) / pairs
    population = v @ x
    both = (lag_products(w @ population) - w**2 @ lag_products(population)) / pairs
    between = (both - v**2 @ own) / (v.sum() ** 2 - v @ v)
    return own, v @ own / v.sum(), between


def synchrony(spikes, trials, lag=2):
    """Excess same-flash pairs within `lag` ms, per 1000 unit pairs and flash."""
    _, ids = np.unique(trials, return_inverse=True)
    y = spikes[..., 55:110].astype(float)
    x = np.zeros((ids.max() + 1, y.shape[0], y.shape[2]))
    np.add.at(x, ids, y.transpose(1, 0, 2))
    near = np.abs(np.subtract.outer(np.arange(55), np.arange(55))) <= lag

    def count(z):  # group x unit x time -> pairs of different units in a group
        p = z.sum(1)
        return ((p @ near) * p).sum() - ((z @ near) * z).sum()

    n = y.shape[1]
    flashes = np.bincount(ids)
    same = count(y.transpose(1, 0, 2)) / n
    shuffled = (count(x.sum(0)[None]) - count(x)) / (n**2 - flashes @ flashes)
    return 1000 * (same - shuffled) / (len(y) * (len(y) - 1))


def run(root):
    rng = np.random.default_rng(20261216)
    rows, unit_rows = [], []
    curves = {}
    for f in sorted(root.glob("GRB*.npz")):
        data = np.load(f)
        trial, after, gap, following, _ = np.load(root / f"events_{f.stem}.npy").T
        spikes = data["spikes"]
        for label, (start, stop, center, isolated) in ANALYSES.items():
            v = np.ones((DRAWS + 1, len(spikes)))
            v[1:] = rng.multinomial(len(spikes), v[0] / len(spikes), DRAWS)
            draws = DRAWS if label == "main" else 0
            values = np.full((2, draws + 1, len(METRICS)), np.nan)
            own_power = []
            for j in (0, 1):
                keep = (gap == 7) & (after == j)
                if isolated:
                    keep &= following > 119
                y, ids = spikes[:, keep], trial[keep]
                x, flashes = prepare(y, ids, start, stop, center)
                own_trial = lag_products(x)
                n = len(x)
                w = np.ones((draws + 1, n))
                w[1:] = rng.multinomial(n, np.ones(n) / n, draws)
                own_curves = []
                for b in range(draws + 1):
                    units, own, between = shape(x, flashes, w[b], v[b], own_trial)
                    own_curves.append(own)
                    values[j, b, :3] = [
                        np.sqrt(max(own[0], 0)),
                        half_width(own),
                        between[0] / own[0] if own[0] > 0 else np.nan,
                    ]
                    if b == 0:
                        own_power.append(units[:, 0])
                values[j, 0, 3] = synchrony(y, ids)
                # `synchrony` takes no trial weights, so leave out one trial at a time.
                if label == "main":
                    names = np.unique(ids)
                    jack = np.array(
                        [synchrony(y[:, ids != i], ids[ids != i]) for i in names]
                    )
                    error = np.sqrt((n - 1) * jack.var())
                    values[j, 1:, 3] = values[j, 0, 3] + error * rng.standard_normal(
                        draws
                    )
                    curves[f"{f.stem}_{j}"] = np.array(own_curves)
            delta = values[1] - values[0]
            for k, metric in enumerate(METRICS):
                lo, hi = (
                    np.nanpercentile(delta[1:, k], [2.5, 97.5])
                    if draws
                    else [np.nan] * 2
                )
                valid = np.isfinite(delta[1:, k]).sum()
                rows.append(
                    [
                        f.stem,
                        label,
                        metric,
                        *values[:, 0, k],
                        delta[0, k],
                        lo,
                        hi,
                        valid,
                    ]
                )
            if label == "main":
                for i, (a, b) in enumerate(zip(*own_power)):
                    unit_rows.append([f.stem, i, a, b])
    df = pd.DataFrame(
        rows,
        columns="mouse analysis metric in_port post_exit difference lo hi valid_draws".split(),
    )
    units = pd.DataFrame(unit_rows, columns=["mouse", "index", "in_port", "post_exit"])
    df.to_csv(root / "synchrony.csv", index=False)
    units.to_csv(root / "synchrony_units.csv", index=False)
    np.savez_compressed(root / "synchrony_curves.npz", **curves)
    return df, units


def report(df, units):
    for metric in METRICS:
        g = df[(df.analysis == "main") & (df.metric == metric)]
        d = g.difference
        print(metric, np.round(t.interval(0.95, len(d) - 1, d.mean(), d.sem()), 3))
        print(g.drop(columns=["analysis", "metric"]).round(3).to_string(index=False))
    print(
        df.pivot(
            index=["metric", "analysis"], columns="mouse", values="difference"
        ).round(3)
    )
    for mouse, g in units.groupby("mouse"):
        d = (g.post_exit - g.in_port).sort_values()
        trimmed = d.iloc[: -max(1, len(d) // 10)]
        print(
            mouse,
            len(d),
            "units larger",
            (d > 0).sum(),
            "median",
            round(d.median(), 1),
            "mean",
            round(d.mean(), 1),
            "mean without top 10%",
            round(trimmed.mean(), 1),
        )


def plot(root, df):
    df = df[df.analysis == "main"]
    curves = np.load(root / "synchrony_curves.npz")
    colors = list(PERIOD_COLORS.values())
    names = ["in-port", "post-exit"]
    style = {"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 12}
    with plt.rc_context({**FIGURE_STYLE, **style, "ytick.labelsize": 12}):
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.4))
        fig.subplots_adjust(
            left=0.085, right=0.987, bottom=0.12, top=0.93, hspace=0.55, wspace=0.34
        )
        for i, ax in enumerate(axes.flat):
            ax.text(
                -0.18,
                1.08,
                "abcdefgh"[i],
                transform=ax.transAxes,
                weight="bold",
                fontsize=17,
            )
        for i, (ax, mouse) in enumerate(zip(axes[0], df.mouse.unique())):
            ax.set_title(mouse, fontsize=15)
            ax.axhline(0.5, c=REFERENCE_COLOR, ls="--", lw=1)
            for j, color in enumerate(colors):
                c = curves[f"{mouse}_{j}"]
                c = c[c[:, 0] > 0]
                c = c / c[:, :1]
                lo, hi = np.percentile(c[1:], [2.5, 97.5], axis=0)
                ax.fill_between(range(LAGS), lo, hi, color=color, alpha=0.15, lw=0)
                ax.plot(c[0], color=color, lw=2.2)
                if i == 0:
                    ax.text(
                        0.98,
                        0.98 - 0.12 * j,
                        names[j],
                        color=color,
                        weight="bold",
                        ha="right",
                        va="top",
                        transform=ax.transAxes,
                    )
            ax.set(xlim=(0, 30), ylim=(-0.25, 1.3), xlabel="time shift (ms)")
            ax.set_yticks([0, 0.5, 1])
        axes[0, 0].set_ylabel("match of a unit's\nresponse with itself")
        labels = [
            ("response size\nof each unit", "spikes/s"),
            ("response width\nof each unit", "ms"),
            ("alignment\nbetween units", "shared fraction"),
            ("synchrony on\nthe same flash", "excess pairs (per 1000)"),
        ]
        for i, (ax, metric, (title, unit)) in enumerate(zip(axes[1], METRICS, labels)):
            ax.axvline(0, c=REFERENCE_COLOR, ls="--", lw=1)
            data = df[df.metric == metric]
            for k, row in enumerate(data.itertuples()):
                ax.hlines(k, row.lo, row.hi, color="0.32", lw=1.6)
                marker = mouse_marker(row.mouse)
                ax.plot(
                    row.difference, k, marker, mec="black", mfc="white", ms=9, mew=1.8
                )
            ax.set(
                yticks=range(4),
                yticklabels=data.mouse if i == 0 else [],
                ylim=(3.5, -0.5),
                xlabel=unit,
            )
            ax.margins(x=0.1)
            ax.locator_params(axis="x", nbins=5)
            ax.set_title(title, fontsize=15)
        fig.text(
            0.53, 0.005, "post-exit \N{MINUS SIGN} in-port", ha="center", fontsize=15
        )
        fig.savefig(root / "synchrony.svg", bbox_inches="tight")
        fig.savefig(root / "synchrony.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def demo():
    """Check on synthetic units that each measure finds its own change."""
    rng = np.random.default_rng(0)
    time = np.arange(-40, 120)
    result = {}
    for name, width, spread in [("start", 9, 9), ("sharper", 5, 9), ("aligned", 9, 0)]:
        latency = 42 + spread * rng.standard_normal((150, 1)).clip(-2, 2)
        rate = 0.01 + 0.06 * np.exp(-((time - latency) ** 2) / (2 * width**2))
        y = rng.random((150, 60, 160)) < rate[:, None]
        x, flashes = prepare(y, np.arange(60), 15, 70, False)
        _, own, between = shape(x, flashes, np.ones(60), np.ones(150), lag_products(x))
        result[name] = half_width(own), between[0] / own[0], synchrony(y, np.arange(60))
        # Independent units: no excess beyond sampling noise (chance is >100 pairs).
        assert abs(result[name][2]) < 3
    print(result)
    assert result["sharper"][0] < result["start"][0] - 2
    assert abs(result["aligned"][0] - result["start"][0]) < 1.5
    assert result["aligned"][1] > result["start"][1] + 0.2


if __name__ == "__main__":
    demo()
    root = Path(sys.argv[1])
    df, units = run(root)
    report(df, units)
    plot(root, df)
