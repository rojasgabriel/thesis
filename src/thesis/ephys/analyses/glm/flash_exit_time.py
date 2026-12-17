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

    from thesis.plotting import (
        OBSERVED_COLOR,
        PERIOD_COLORS,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        median_marker,
        mouse_curves,
        mouse_lines,
        mouse_marker,
        save_figure,
    )

    green = PERIOD_COLORS["after exit"]
    mid = (edges[1:] + edges[:-1]) / 2
    with plt.rc_context(SLIDE_STYLE):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.3))
        fig.subplots_adjust(wspace=0.42)
        a.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        mouse_lines(a, mid, curves[:, :, 0], mice, green)
        a.set_ylabel("post- minus pre-flash firing\n(÷ mean rate)")
        dash = (0, (2, 1))
        for j, label, ls, height in [
            (2, "after the flash", "-", 0.15),
            (1, "before the flash", dash, 0.05),
        ]:
            mouse_curves(b, mid, curves[:, :, j], green)
            b.lines[-1].set_linestyle(ls)
            b.plot(
                [0.4, 0.5],
                [height] * 2,
                color=green,
                ls=ls,
                lw=2.4,
                transform=b.transAxes,
            )
            b.text(0.53, height, label, color=green, va="center", transform=b.transAxes)
        b.set_ylabel("firing rate (÷ mean rate)")
        for ax in (a, b):
            ax.set(xlim=(0, 320), xticks=edges[::2], xlabel="flash time from exit (ms)")
        c.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        rng = np.random.default_rng(0)
        for i, m in enumerate(mice):
            values = [
                row["slopes"]["all"][0]
                for row in report["sessions"]
                if row["mouse"] == m
            ]
            y = i + rng.uniform(-0.2, 0.2, len(values))
            c.scatter(values, y, s=24, color=green, alpha=0.4, lw=0)
            median_marker(c, np.mean(values), i, mouse_marker(m), green)
        overall = report["slopes"]["all"]["rise"]
        c.hlines(4, *overall["ci"], color=OBSERVED_COLOR, lw=1.8)
        c.plot(overall["mean"], 4, "o", ms=7, color=OBSERVED_COLOR)
        c.set(
            yticks=range(5),
            yticklabels=[*mice, f"{len(mice)} mice"],
            ylim=(4.5, -0.6),
            xlabel="change of the response\nper 100 ms (÷ mean rate)",
        )
        label_panels([a, b], x=-0.28, y=1.03, size=17)
        label_panels([None, None, c], x=-0.28, y=1.03, size=17)
        save_figure(fig, Path("figures/flash_exit_time"))


if __name__ == "__main__":
    main()
