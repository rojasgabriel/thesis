"""Is the early post-exit flash peak an artifact of overlapping flashes?

Averages only: no regression and no model.

Comparison: flashes before and after the center exit that have no neighbor, by
the early-minus-late index (20-40 ms minus 60-80 ms after onset, means of raw 1 ms
counts). The plotted traces are smoothed (5 ms), the index is not. There is no
timing measure: after this baseline the post-exit trace goes below zero, so the
fraction of evoked spikes is not defined. The isolated flashes of
flash_exit_matched, with the pre-flash baseline, give the timing.
Data: exit_flash_1ms.jsonl.gz (the extraction of exit_flash with 1 ms EDGES),
only the analyzed session of each mouse (`SESSIONS`); stable units of both signs
>=2 Hz, normalized to the unit mean and averaged over units. Flash times are
measured pulses on the ephys clock.

Isolated flashes: train-first flashes are excluded. The gaps to the flash before
and to the flash after are >=GAP ms, so the 60-80 ms peak of a neighbor cannot
fall in the window. In-port flashes are at -480 to -120 ms from exit (response
ends before exit), post-exit flashes at 0 to 160 ms.
Baseline: for each flash, subtract the mean of trials of the same session with
no flash within GAP ms of that same time from exit. This removes exit-locked
firing. A check gives both periods the same mix of gaps before the flash. Bins
after the choice are excluded. Negative control: the late half minus the early
half of the in-port flashes.

Sampling unit: the mouse; the figure shows the mean and the SEM between mice.
The printed intervals of one mouse resample its trials.
"""

import gzip
import json
from pathlib import Path

import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.flash_speed import summary
from thesis.plotting import PERIOD_COLORS

ROOT = Path("results")
LAGS = np.arange(-20, 120)  # 1 ms bins
PORT, EXIT = PERIOD_COLORS.values()
GAPS = (100, 140)  # flashes are on a 40 ms grid: gaps of >=120 and >=160 ms
PERIODS = dict(
    port=(-480, -120),
    exit=(0, 160),
    port_first=(-480, -300),
    port_second=(-300, -120),
)


def window(curve, start):
    return np.asarray(curve)[..., (LAGS >= start) & (LAGS < start + 20)].mean(-1)


def index(curve):
    """Early (20-40 ms) minus late (60-80 ms) response of a response curve."""
    return window(curve, 20) - window(curve, 60)


def isolated(trials, y, gap, crossing=False):
    """Return onset, trial, gap before and baseline-subtracted response.

    `crossing` keeps the flashes in the last 120 ms before the exit.
    """
    y = np.asarray(y, float) * 10  # exit_flash.extract divides by a 10 ms bin
    edges = np.arange(y.shape[1]) - 650
    choice = np.array([r["choice"] for r in trials])
    y[edges[None] + 1 > choice[:, None]] = np.nan
    flashes = [np.array(r["flashes"]) for r in trials]
    onset, trial, gaps, rows = [], [], [], []
    for i, f in enumerate(flashes):
        for j in range(1, len(f)):
            x = f[j]
            after = f[j + 1] - x if j + 1 < len(f) else np.inf
            if min(x - f[j - 1], after) < gap:
                continue
            if not -560 <= x < 180 or (not crossing and -120 <= x < 0):
                continue
            # Trials with no flash within gap of the same time from exit.
            sham = [g[0] < x and np.abs(g - x).min() >= gap for g in flashes]
            if sum(sham) < 5:
                continue
            cols = int(np.rint(x)) + 650 + LAGS
            resp = y[i, cols] - np.nanmean(y[sham][:, cols], axis=0)
            if np.isfinite(resp).all():
                onset.append(x)
                trial.append(i)
                gaps.append(x - f[j - 1])
                rows.append(resp)
    return (
        np.array(onset, float),
        np.array(trial, int),
        np.array(gaps, float),
        np.reshape(rows, (-1, len(LAGS))),
    )


def matched(a, b):
    """Mean difference a - b with the same mix of gaps before the flash."""
    total, weight = 0, 0
    for slot in {s for s, _ in a} & {s for s, _ in b}:
        one = [v for s, v in a if s == slot]
        two = [v for s, v in b if s == slot]
        n = min(len(one), len(two))
        total = total + n * (np.mean(one, 0) - np.mean(two, 0))
        weight += n
    return total / weight


def rise_time(curve):
    """First time after onset at half of the largest 0-60 ms response.

    Only exit_replay imports it. Do not use it for new work: it depends on the
    smoothing. Use `peaks.evoked_time`.
    """
    k = np.ones(5) / 5
    smooth = np.apply_along_axis(np.convolve, -1, np.asarray(curve), k, "same")
    post = smooth[..., (LAGS >= 0) & (LAGS < 60)]
    return (post >= post.max(-1, keepdims=True) / 2).argmax(-1)


def main(n_boot=2000):
    with gzip.open(ROOT / "exit_flash_1ms.jsonl.gz", "rt") as file:
        fine = [r for r in map(json.loads, file) if f"{r[0]}_{r[1]}" in SESSIONS]
    assert len(fine) == len(SESSIONS)
    mice = sorted({r[0] for r in fine})
    rng = np.random.default_rng(417)
    report = dict(mice=mice, lags=LAGS.tolist(), isolated={})
    for gap in GAPS:
        curves = {m: {p: [] for p in PERIODS} for m in mice}
        counts = {m: {p: [] for p in PERIODS} for m in mice}
        prior = {m: {p: [] for p in PERIODS} for m in mice}
        boot = {m: {p: [] for p in PERIODS} for m in mice}
        pool = {m: {"port": [], "exit": []} for m in mice}
        for m, _, trials, y in fine:
            onset, trial, before, resp = isolated(trials, y, gap)
            slot = np.minimum(np.rint(before / 40), 9)
            for p, k in (
                ("port", (onset >= -480) & (onset < 0)),
                ("exit", (onset >= 0) & (onset < 160)),
            ):
                pool[m][p].extend(zip(slot[k], resp[k], strict=True))
            w = np.array(
                [
                    np.bincount(
                        rng.integers(len(trials), size=len(trials)),
                        minlength=len(trials),
                    )
                    for _ in range(n_boot)
                ]
            )[:, trial]
            for p, (lo, hi) in PERIODS.items():
                k = (onset >= lo) & (onset < hi)
                counts[m][p].append(int(k.sum()))
                if k.sum() < 3:
                    continue
                curves[m][p].append(resp[k].mean(0))
                prior[m][p].append(float(np.median(before[k])))
                with np.errstate(invalid="ignore"):
                    boot[m][p].append(w[:, k] @ resp[k] / w[:, k].sum(1)[:, None])
        mean = {p: np.array([np.mean(curves[m][p], 0) for m in mice]) for p in PERIODS}
        bs = {p: np.array([np.nanmean(boot[m][p], 0) for m in mice]) for p in PERIODS}
        shift = index(mean["exit"]) - index(mean["port"])
        bshift = index(bs["exit"]) - index(bs["port"])
        report["isolated"][str(gap)] = dict(
            counts=counts,
            prior_gap=prior,
            curves={p: v.tolist() for p, v in mean.items()},
            curve_ci={
                p: np.percentile(v, [2.5, 97.5], 1).tolist() for p, v in bs.items()
            },
            shift=summary(shift.tolist()),
            control_ci=np.percentile(
                index(bs["port_second"]) - index(bs["port_first"]), [2.5, 97.5], 1
            ).T.tolist(),
            shift_ci=np.percentile(bshift, [2.5, 97.5], 1).T.tolist(),
            early=summary(window(mean["exit"] - mean["port"], 20).tolist()),
            late=summary(window(mean["exit"] - mean["port"], 60).tolist()),
            gap_matched=summary(
                [index(matched(pool[m]["exit"], pool[m]["port"])) for m in mice]
            ),
            control=summary(
                (index(mean["port_second"]) - index(mean["port_first"])).tolist()
            ),
        )

    (ROOT / "exit_controls.json").write_text(
        json.dumps(report, default=lambda v: np.asarray(v).tolist())
    )
    show(report)
    plot(report)


def show(report):
    for gap, r in report["isolated"].items():
        print(
            "gap",
            gap,
            {m: {p: sum(c) for p, c in v.items()} for m, v in r["counts"].items()},
        )
        for k in ("shift", "early", "late", "control", "gap_matched"):
            print(
                "  ",
                k,
                np.round(r[k]["mice"], 3),
                round(r[k]["mean"], 3),
                np.round(r[k]["ci"], 3),
                round(r[k]["p"], 4),
            )
        print("   shift ci", np.round(r["shift_ci"], 3).tolist())
        for p in ("port", "exit"):
            print(np.round(np.reshape(r["curves"][p], (4, -1, 5)).mean(2), 2))


def plot(report):
    """Plot means of the mice; every error is the SEM between mice."""
    import matplotlib.pyplot as plt

    from thesis.ephys.analyses.glm.flash_exit_matched import (
        across,
        figure,
        label,
        mouse_means,
    )
    from thesis.plotting import (
        OBSERVED_COLOR,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        save_figure,
    )

    res, wide = report["isolated"]["100"], report["isolated"]["140"]
    mice = report["mice"]
    with plt.rc_context(SLIDE_STYLE):
        fig, (a, c) = figure(2, (9.5, 4.3), left=0.1, wspace=0.42)
        for i, (p, name, color) in enumerate(
            [("port", "in-port", PORT), ("exit", "post-exit", EXIT)]
        ):
            y = [np.convolve(v, np.ones(5) / 5, "same")[2:-2] for v in res["curves"][p]]
            across(a, LAGS[2:-2] + 0.5, y, color)
            label(a, name, 0.98 - 0.09 * i, color, 0.98, "right")
        a.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        a.set(xlim=(-20, 110), xticks=[0, 50, 100], xlabel="time from flash (ms)")
        a.set_ylabel("firing minus trials with no\nflash at that time (÷ mean rate)")
        for i, r in enumerate([res["control"], res["shift"], wide["shift"]]):
            mouse_means(c, i, mice, r["mice"], OBSERVED_COLOR)
        c.set(
            xlim=(-0.5, 2.5),
            ylabel="change of early minus late\nresponse (÷ mean rate)",
        )
        c.set_xticks(
            range(3),
            ["late - early\nin-port", "post-exit -\nin-port", "same, gaps\n≥160 ms"],
        )
        save_figure(fig, Path("figures/exit_controls"))


if __name__ == "__main__":
    main()
