"""Does the flash response decline with time since center exit at fixed IFI?

Use all 30 flash_context sessions. Stable quality-1 units >=2 Hz, both signs,
fit exclusions, completed nonoverlapping trials, valid -40 to 120 ms windows
ending before choice. Exclude in-port and trial-first flashes. For each
post-exit flash, average unit-normalized firing over 30 to 120 ms and subtract
the local -40 to 0 ms baseline. Also analyze the two windows separately.
Primary: continuous time slope per 100 ms with categorical preceding IFI
(40/80/120 ms) within session. Average sessions within mouse, then mice.
Two-sided t intervals and tests use the four independent mouse estimates.

Check early versus late slopes with a continuous knot at 120 ms (longest
included IFI), later flashes only, within-trial change, and common time
coverage. These are exploratory. Exit is a task event, not a measure of speed.
Run flash_context --extract into results/exit_time.jsonl first.
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path("results")
GAPS = np.array([40, 80, 120])
METRICS = ("rise", "pre", "post")


def load_sessions():
    ref = {
        (r["mouse"], r["date"]): r
        for r in map(
            json.loads, (ROOT / "flash_context.jsonl").read_text().splitlines()
        )
        if "error" not in r
    }
    sessions = {}
    for row in map(json.loads, (ROOT / "exit_time.jsonl").read_text().splitlines()):
        key = row["mouse"], row["date"]
        if key not in ref:
            continue
        if key in sessions or "error" in row:
            raise ValueError((key, row.get("error")))
        old = ref[key]
        for field in ("counts", "trials", "units"):
            if row[field] != old[field]:
                raise ValueError((key, field))
        np.testing.assert_allclose(row["psth"], old["psth"], atol=1e-8)
        e = np.array(row["events"])
        # Verify event-level rates reconstruct every prior context mean.
        for i, gap in enumerate(GAPS):
            for j in range(3):
                x = e[(e[:, 2] == gap) & (np.minimum(e[:, 1], 2) == j)]
                target = np.array(old["psth"][3 * i + j])
                np.testing.assert_allclose(
                    x[:, 6:].mean(0), [target[:4].mean(), target[7:].mean()], atol=1e-8
                )
        sessions[key] = e[e[:, 1] > 0]
    if sessions.keys() != ref.keys():
        raise ValueError(ref.keys() - sessions.keys())
    return sessions


def regress(x, y):
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1]:
        raise ValueError("Rank deficient timing model")
    return beta


def within(x, trial):
    _, inv = np.unique(trial, return_inverse=True)
    sums = np.zeros((inv.max() + 1, x.shape[1]))
    np.add.at(sums, inv, x)
    return x - (sums / np.bincount(inv)[:, None])[inv]


def estimate(e, edges):
    trial, order, gap, ms, _, _, pre, post = e.T
    y = np.column_stack((post - pre, pre, post))
    t = ms / 100
    group = (gap[:, None] == GAPS).astype(float)
    x = np.column_stack((group, t))
    later = order > 1
    common = ms < edges[-1]
    slopes = {
        "all": regress(x, y)[-1],
        "later": regress(x[later], y[later])[-1],
        "common": regress(x[common], y[common])[-1],
        "within_trial": regress(within(x[:, 1:], trial), within(y, trial))[-1],
    }
    # Each slope uses its own time segment, joined at 120 ms.
    hinge = np.column_stack((group, np.minimum(t, 1.2), np.maximum(t - 1.2, 0)))
    early, late = regress(hinge, y)[-2:]
    slopes.update(early=early, late=late, early_minus_late=early - late)
    for g in GAPS:
        mask = gap == g
        slopes[str(g)] = regress(
            np.column_stack((np.ones(mask.sum()), t[mask])), y[mask]
        )[-1]
    # Fit one intercept per time bin and two IFI offsets. Standardize to
    # equal proportions of each IFI, holding the mix fixed across bins.
    bins = (ms[:, None] >= edges[:-1]) & (ms[:, None] < edges[1:])
    beta = regress(np.column_stack((bins, group[:, 1:]))[common], y[common])
    curve = beta[:-2] + beta[-2:].sum(0) / 3
    return slopes, curve, bins.sum(0)


def summarize(values):
    avg = values.mean(0)
    sem = stats.sem(values, axis=0)
    ci = stats.t.interval(0.95, len(values) - 1, loc=avg, scale=sem)
    p = stats.ttest_1samp(values, 0, axis=0).pvalue
    return {
        name: dict(
            mean=avg[j], ci=[ci[0][j], ci[1][j]], p=p[j], mice=values[:, j].tolist()
        )
        for j, name in enumerate(METRICS)
    }


def main():
    sessions = load_sessions()
    mice = sorted({m for m, _ in sessions})
    edges = np.arange(0, 321, 40)
    fits = [estimate(e, edges) for e in sessions.values()]

    def by_mouse(a):
        return np.stack([a[[s == m for s, _ in sessions]].mean(0) for m in mice])

    slopes = {
        name: summarize(by_mouse(np.array([s[name] for s, _, _ in fits])))
        for name in fits[0][0]
    }
    curves = by_mouse(np.array([c for _, c, _ in fits]))
    report = dict(
        mice=mice,
        edges=edges.tolist(),
        curves=curves.tolist(),
        slopes=slopes,
        sessions=[
            dict(
                mouse=m,
                date=d,
                n=len(e),
                bin_counts=b.tolist(),
                slopes={k: v.tolist() for k, v in s.items()},
            )
            for ((m, d), e), (s, _, b) in zip(sessions.items(), fits, strict=True)
        ],
    )
    (ROOT / "flash_exit_time.json").write_text(json.dumps(report, indent=2))
    plot(mice, edges, curves, report)


def plot(mice, edges, curves, report):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(11, 3.65), gridspec_kw={"width_ratios": [1, 1, 1.06]}
    )
    fig.subplots_adjust(left=0.076, right=0.98, bottom=0.23, top=0.84, wspace=0.46)
    blue, green = "#0072B2", "#009E73"
    styles = {
        "GRB006": ("o", "-"),
        "GRB064": ("^", "--"),
        "GRB061": ("s", ":"),
        "GRB068": ("D", "-."),
    }
    mid = (edges[1:] + edges[:-1]) / 2
    for ax, letter in zip((a, b, c), "abc", strict=True):
        ax.text(-0.20, 1.11, letter, transform=ax.transAxes, fontsize=15, weight="bold")
        ax.tick_params(direction="out", length=3)
    for ax in a, b:
        ax.set(xlim=(0, 320), xticks=edges[::2], xlabel="Time from center exit (ms)")
    a.axhline(0, color=".7", lw=0.8)
    for m, curve in zip(mice, curves, strict=True):
        marker, ls = styles[m]
        a.plot(
            mid,
            curve[:, 0],
            color=blue,
            marker=marker,
            ls=ls,
            lw=0.95,
            ms=3,
            alpha=0.63,
        )
    a.plot(mid, curves.mean(0)[:, 0], color=blue, lw=2.6)
    a.set_ylabel("Post − pre (normalized rate)")
    a.text(0, 1.07, "Flash response", color=blue, weight="bold", transform=a.transAxes)
    for j, color, label, left in [
        (2, blue, "Post-flash", 0),
        (1, green, "Pre-flash", 0.55),
    ]:
        for m, curve in zip(mice, curves, strict=True):
            marker, ls = styles[m]
            b.plot(mid, curve[:, j], color=color, lw=0.8, alpha=0.45, ls=ls)
        b.plot(mid, curves.mean(0)[:, j], color=color, lw=2.6)
        b.text(left, 1.07, label, color=color, weight="bold", transform=b.transAxes)
    b.set_ylabel("Normalized firing rate")
    c.axvline(0, color=".7", lw=0.8)
    c.text(0, 1.07, "Full time range", transform=c.transAxes, weight="bold")
    for i, m in enumerate(mice):
        vals = sorted(
            row["slopes"]["all"][0] for row in report["sessions"] if row["mouse"] == m
        )
        offsets = np.resize([-0.21, 0.21, -0.36, 0.36], len(vals))
        c.scatter(vals, i + offsets, s=17, facecolors="white", edgecolors=blue, lw=0.9)
        c.scatter(
            np.mean(vals),
            i,
            s=54,
            c=blue,
            marker=styles[m][0],
            edgecolor="white",
            zorder=4,
        )
    overall = report["slopes"]["all"]["rise"]
    c.plot(overall["ci"], [4, 4], color="black", lw=1.5)
    c.plot(overall["mean"], 4, "o", color="black")
    c.set(
        yticks=range(5),
        yticklabels=[*mice, "Mean"],
        ylim=(4.5, -0.6),
        xlabel="Response change per 100 ms",
    )
    c.margins(x=0.09)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/flash_exit_time.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
