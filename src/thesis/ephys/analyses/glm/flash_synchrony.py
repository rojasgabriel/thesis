"""Ask why the population flash response is sharper after the center exit.

Two explanations: each unit responds more sharply, or the units respond more
nearly at the same time. Run with the latency analysis directory as argument.

Comparison: post-exit against in-port flashes in the same units (a paired
contrast for each mouse). Data: `sessions/*.npz` in the directory given as
argument, only the analyzed session of each mouse (`SESSIONS`). Units: >=2
spikes/s, each divided by its mean rate (synchrony counts spikes). Flashes: the
set of flash_exit_matched (nonfirst, gap of >=160 ms, -480 to -40 ms and 0 to
160 ms from the exit, complete window before the response entry), with equal
numbers of in-port and post-exit flashes in each gap class (160, 200-240,
>=280 ms; a random choice). "long gap" keeps only gaps of >=280 ms; "all gaps"
also keeps 120 ms gaps (a printed check). The response
window is 15-70 ms. Baseline: the pre-stimulus rate of each unit
(`peaks.prestim_rate`, -40 to 0 ms before the first flash of the trial, all
trials), the same for both periods (Gabriel, 2026-12-17). A higher firing level
post-exit then counts in the size, width and alignment of each unit; "40 ms
before each flash" (the mean of each unit 40-0 ms before the flash) is the
check without that level. The "centered" control removes the mean of the
response window instead, so an offset after the flash cannot count as a
response; it makes every width look shorter. Synchrony counts spike pairs and
has no baseline. Sampling unit: the mouse; the figure shows the mean
and the SEM between mice. The printed intervals of one mouse resample its trials
and its units together (1000 draws), corrected because this counts the noise of
each unit in each trial 3 times (`plotting.crossed_factor`; width_both is the
width before the correction). For synchrony, a jackknife over trials with a
normal approximation.

No measure uses smoothed data. Size, width and alignment use spike counts in 5 ms
bins, because products of 1 ms bins are noisy; "1 ms bins" and "10 ms bins" show
the effect of that choice (bins widen the width a little, the same in both
periods). Synchrony uses 1 ms bins.

Every product multiplies two different trials, so spiking noise adds no bias:
- own size: the RMS response of a unit (÷ its mean rate), from products of the unit with itself.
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
from scipy.stats import t

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.flash_exit_matched import figure, mouse_means
from thesis.ephys.analyses.glm.peaks import prestim_rate
from thesis.plotting import PERIOD_COLORS, SLIDE_STYLE, crossed_factor

LAGS = 40  # at most this many time shifts (bins)
DRAWS = 1000
METRICS = ["own_size", "own_width", "alignment", "synchrony"]
# label: (start ms, stop ms, baseline, only flashes with no flash for 120 ms, count
# bin ms); baseline: "prestim", "flash" (40 ms before each flash) or "window" mean
ANALYSES = {
    "main": (15, 70, "prestim", False, 5),
    "40 ms before each flash": (15, 70, "flash", False, 5),
    "isolated": (15, 70, "prestim", True, 5),
    "centered": (15, 70, "window", False, 5),
    "wide": (0, 100, "prestim", False, 5),
    "long gap": (15, 70, "prestim", False, 5),
    "all gaps": (15, 70, "prestim", False, 5),
    "1 ms bins": (15, 70, "prestim", False, 1),
    "10 ms bins": (20, 70, "prestim", False, 10),
}


def flashes_of(events, rng, min_slots=4):
    """Return the flash indices of each period, with the same mix of gaps."""
    gap = np.digitize(events[:, 2], [4, 5, 7])
    on, ms = (events[:, 3] == 1) & (events[:, 2] >= min_slots), events[:, 5]
    chosen = [[], []]
    for g in range(4):
        rows = [
            np.flatnonzero(on & (gap == g) & (ms >= lo) & (ms < hi))
            for lo, hi in [(-480, -40), (0, 160)]
        ]
        n = min(map(len, rows))
        for j in (0, 1):
            chosen[j].extend(rng.permutation(rows[j])[:n])
    return [np.sort(c) for c in chosen]


def lag_products(x):
    """Return the mean product of the last axis with itself at each time shift."""
    n = x.shape[-1]
    return np.stack(
        [(x[..., : n - k] * x[..., k:]).sum(-1) / n for k in range(min(LAGS, n))], -1
    )


def half_width(curve):
    """Return the first time shift (bins, interpolated) at half of the zero-shift value."""
    below = np.flatnonzero(curve < curve[0] / 2)
    if curve[0] <= 0 or not len(below):
        return np.nan
    k = below[0]
    return k - 1 + (curve[k - 1] - curve[0] / 2) / (curve[k - 1] - curve[k])


def prepare(spikes, trials, start, stop, base, bin_ms, rate=1.0, prestim=0.0):
    """Sum the flashes of each trial in count bins, ÷ mean rate, minus the baseline."""
    _, ids = np.unique(trials, return_inverse=True)
    totals = np.zeros((ids.max() + 1, spikes.shape[0], spikes.shape[2]))
    np.add.at(totals, ids, spikes.transpose(1, 0, 2) * 1000.0)
    totals /= np.reshape(rate, (-1, 1))
    x = totals[..., 40 + start : 40 + stop]
    x = x.reshape(*x.shape[:2], -1, bin_ms).mean(-1)
    flashes = np.bincount(ids)
    if base == "prestim":  # summed over the flashes of the trial
        return x - flashes[:, None, None] * np.reshape(prestim, (1, -1, 1)), flashes
    baseline = x if base == "window" else totals[..., :40]
    return x - baseline.mean(-1, keepdims=True), flashes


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
    for name in sorted(SESSIONS):
        mouse = name[:6]
        data = np.load(root / "sessions" / f"{name}.npz")
        events, spikes = data["events"], data["spikes"]
        prestim = prestim_rate(root / "prestim" / f"{name}.npz")
        rows_of = flashes_of(events, rng)
        all_rows = flashes_of(events, rng, 3)
        print(
            mouse,
            "flashes in each period",
            len(rows_of[0]),
            "all gaps",
            len(all_rows[0]),
        )
        for label, (start, stop, base, isolated, bin_ms) in ANALYSES.items():
            v = np.ones((DRAWS + 1, len(spikes)))
            v[1:] = rng.multinomial(len(spikes), v[0] / len(spikes), DRAWS)
            draws = DRAWS if label == "main" else 0
            # resampled: trials and units, trials only, units only
            values = np.full((3, 2, draws + 1, len(METRICS)), np.nan)
            own_power = []
            for j in (0, 1):
                keep = (all_rows if label == "all gaps" else rows_of)[j]
                if isolated:
                    keep = keep[events[keep, 4] > 119]
                if label == "long gap":
                    keep = keep[events[keep, 2] >= 7]
                y, ids = spikes[:, keep], events[keep, 0]
                x, flashes = prepare(
                    y, ids, start, stop, base, bin_ms, data["rate"], prestim
                )
                own_trial = lag_products(x)
                n = len(x)
                w = np.ones((draws + 1, n))
                w[1:] = rng.multinomial(n, np.ones(n) / n, draws)
                for b in range(draws + 1):
                    for m, (wb, vb) in enumerate(
                        [(w[b], v[b]), (w[b], v[0]), (w[0], v[b])]
                    ):
                        units, own, between = shape(x, flashes, wb, vb, own_trial)
                        values[m, j, b, :3] = [
                            np.sqrt(max(own[0], 0)),
                            half_width(own) * bin_ms,
                            between[0] / own[0] if own[0] > 0 else np.nan,
                        ]
                        if b == 0:  # the observed value, the same in all three
                            values[:, j, 0] = values[0, j, 0]
                            own_power.append(units[:, 0])
                            break
                values[:, j, 0, 3] = synchrony(y, ids)
                # `synchrony` takes no trial weights, so leave out one trial at a time.
                if label == "main":
                    names = np.unique(ids)
                    jack = np.array(
                        [synchrony(y[:, ids != i], ids[ids != i]) for i in names]
                    )
                    error = np.sqrt((n - 1) * jack.var())
                    values[0, j, 1:, 3] = values[
                        0, j, 0, 3
                    ] + error * rng.standard_normal(draws)
            delta = values[:, 1] - values[:, 0]
            for k, metric in enumerate(METRICS):
                value, interval, width = delta[0, 0, k], np.full(2, np.nan), np.nan
                if draws:
                    interval = np.nanpercentile(delta[0, 1:, k], [2.5, 97.5])
                    width = np.ptp(interval)
                    if metric != "synchrony":
                        one = np.nanpercentile(delta[1:, 1:, k], [2.5, 97.5], axis=1)
                        factor = crossed_factor(*np.ptp(one, axis=0), width)
                        interval = value + factor * (interval - value)
                valid = np.isfinite(delta[0, 1:, k]).sum()
                rows.append(
                    [
                        mouse,
                        label,
                        metric,
                        *values[0, :, 0, k],
                        value,
                        *interval,
                        width,
                        valid,
                    ]
                )
            if label == "main":
                for i, (a, b) in enumerate(zip(*own_power)):
                    unit_rows.append([mouse, i, a, b])
    df = pd.DataFrame(
        rows,
        columns="mouse analysis metric in_port post_exit difference lo hi width_both valid_draws".split(),
    )
    units = pd.DataFrame(unit_rows, columns=["mouse", "index", "in_port", "post_exit"])
    df.to_csv(root / "synchrony.csv", index=False)
    units.to_csv(root / "synchrony_units.csv", index=False)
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
    """Plot means of the mice; every error is the SEM between mice."""
    df = df[df.analysis == "main"]
    colors = list(PERIOD_COLORS.values())
    labels = [
        "response size of each\nunit (÷ mean rate)",
        "response width of\neach unit (ms)",
        "alignment between units\n(shared fraction)",
        "synchrony, excess pairs\n(per 1000 pairs and flash)",
    ]
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = figure(4, (15.5, 4.3), left=0.06, wspace=0.42)
        for ax, metric, text in zip(axes, METRICS, labels):
            g = df[df.metric == metric]
            for j, (side, color) in enumerate(zip(["in_port", "post_exit"], colors)):
                mouse_means(ax, j, g.mouse, g[side], color)
            ax.set(xlim=(-0.5, 1.5), ylabel=text)
            ax.set_xticks([0, 1], ["in-port", "post-exit"])
        fig.savefig(root / "synchrony.svg", bbox_inches="tight")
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
        x, flashes = prepare(y, np.arange(60), 15, 70, "flash", 5)
        _, own, between = shape(x, flashes, np.ones(60), np.ones(150), lag_products(x))
        result[name] = (
            half_width(own) * 5,
            between[0] / own[0],
            synchrony(y, np.arange(60)),
        )
        # Independent units: no excess beyond sampling noise (chance is >100 pairs).
        assert abs(result[name][2]) < 3
    print(result)
    assert result["sharper"][0] < result["start"][0] - 2
    assert abs(result["aligned"][0] - result["start"][0]) < 1.5
    assert result["aligned"][1] > result["start"][1] + 0.2


if __name__ == "__main__":
    demo()
    # Unit x trial noise only: each simple bootstrap has variance 1, both 3, true 1.
    assert np.isclose(crossed_factor(1, 1, 3**0.5), 3**-0.5)
    root = Path(sys.argv[1])
    df, units = run(root)
    report(df, units)
    plot(root, df)
