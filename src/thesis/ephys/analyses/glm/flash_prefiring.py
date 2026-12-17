"""Is the post-exit flash response larger at the same pre-flash firing?

Firing before a flash is higher after the center exit. This compares post-exit
and in-port flashes that have the same pre-flash firing, and asks whether the
response adds to that firing or scales with it.

Data: `sessions/*.npz` in the directory given as argument, only the analyzed
session of each mouse (`SESSIONS`), units >=2 spikes/s. Flashes: the set of
flash_exit_matched (nonfirst, gap of >=160 ms, -480 to -40 ms and 0 to 160 ms
from the exit, complete -40 to 120 ms window before the response entry). Firing
is divided by the mean rate of each unit.

Matching, inside each session and gap class (160, 200-240, >=280 ms). "all gaps"
also keeps 120 ms gaps (a printed check):
- The units are split at random into halves A and B. A sets the match and B
  gives the response, because a match on noisy firing that is then subtracted
  from the response makes the post-exit response look larger.
- The match is on the pre-flash firing (-40 to 0 ms) of B expected from A
  (one line for each session and period), so B is equal on average.
- Each post-exit flash is paired with one in-port flash within `CALIPER`.
- Each flash also gets an empty flash slot of its own period, gap class and
  expected firing. Its trace is subtracted: without a flash, unusual firing
  returns to the mean of its period, which would look like a response.
"Not matched" takes random pairs of the same session and gap class instead.

Baseline: the pre-stimulus rate of each unit (`peaks.prestim_rate`, -40 to 0 ms
before the first flash of the trial, all trials) is taken from every trace
(Gabriel, 2026-12-17). In flash minus empty slot it cancels exactly, so those
measures need no second correction. The match stays on the firing before each
flash. The 40 ms before each flash is printed as the check "40 ms before each
flash".

Measures (post-exit minus in-port; response window 15-70 ms):
- rise: mean evoked firing. size: the usual measure, mean evoked firing within
  20 ms of its largest 10 ms bin (`peaks.window_peak`, search from 20 ms).
- 25% time: when 25% of the evoked spikes up to 80 ms have arrived
  (`peaks.evoked_time`, raw 1 ms bins), of flash minus empty slot; also of the
  flash alone with the pre-stimulus baseline (a higher level before the flash
  makes it early) and with the 40 ms before each flash. Plotted traces are
  smoothed, measures are not.
- unit size: RMS evoked response of single units in 5 ms count bins, from two
  halves of trials.
- slope: change of the evoked rise for each unit of pre-flash firing, inside a
  period; pre-flash firing of A is the instrument for B. 0 means that the
  response adds. Rise / pre-flash firing is the value for full scaling, but
  firing drifts back within the window, so true scaling gives about half of it
  in the synthetic data of `demo`.
Sampling unit: the mouse; the figure shows the mean and the SEM between mice.
The printed intervals of one mouse resample its trials (`DRAWS`).
"""

import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.stats import t

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.flash_exit_matched import (
    BIN_MS,
    across,
    figure,
    mouse_means,
)
from thesis.ephys.analyses.glm.flash_exit_matched import label as write
from thesis.ephys.analyses.glm.peaks import evoked_time, prestim_rate, window_peak
from thesis.plotting import OBSERVED_COLOR, PERIOD_COLORS, REFERENCE_COLOR, SLIDE_STYLE

CALIPER = 0.05
SPLITS = 40
DRAWS = 300
DRAW_SPLITS = 3
WINDOW = slice(55, 110)
# isolated: no other flash for 80 ms. same time: a flash and its empty slot are
# at most 40 ms apart in time from the exit, so exit-locked firing cancels.
ANALYSES = {
    "main": {},
    "isolated": {"isolated": True},
    "same time": {"near_ms": 40},
    "all gaps": {"min_slots": 3},
}
CONDITIONS = ["not matched", "matched"]


def pair(a, b, caliper, rng):
    """Pair values of a and b one to one; random pairs if `caliper` is None."""
    if caliper is None:
        n = min(len(a), len(b))
        return rng.permutation(len(a))[:n], rng.permutation(len(b))[:n]
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    cost = np.abs(a[:, None] - b)
    i, j = linear_sum_assignment(np.where(cost <= caliper, cost, 1e3))
    ok = cost[i, j] <= caliper
    return i[ok], j[ok]


def one_split(z, trial, after, gap, flash, exit_ms, rng, near_ms=None):
    """Return traces, unit power and pair counts of one random split of the units."""
    order = rng.permutation(len(z))
    halves = np.array_split(order, 2)
    population = np.stack([z[h].mean(0) for h in halves])
    pre = population[..., :40].mean(-1)
    response = population[..., WINDOW].mean(-1) - pre
    names, ids = np.unique(trial, return_inverse=True)
    first = rng.permutation(len(names))[ids] < len(names) / 2
    traces = np.zeros((2, 2, 2, 4, z.shape[-1]))
    power = np.zeros((2, 2, 2))
    count = np.zeros((2, 2))
    slopes = np.zeros((2, 2, 2, 2))
    for s in (0, 1):
        a, b = s, 1 - s
        expected = np.zeros(len(trial))
        for j in (0, 1):
            k = np.flatnonzero(after == j)
            x = np.column_stack([pre[a, k], *(gap[k] == g for g in np.unique(gap[k]))])
            expected[k] = x @ np.linalg.lstsq(x, pre[b, k], rcond=None)[0]
            for f in (0, 1):
                for g in np.unique(gap):
                    q = np.flatnonzero((after == j) & (gap == g) & (flash == f))
                    if len(q) > 1:
                        d = pre[a, q] - pre[a, q].mean()
                        slopes[s, j, f] += d @ response[b, q], d @ pre[b, q]
        for c, caliper in enumerate([None, CALIPER]):
            chosen = [[], []], [[], []]
            for g in np.unique(gap):
                q = [
                    np.flatnonzero((after == j) & (gap == g) & (flash == 1))
                    for j in (0, 1)
                ]
                pairs = pair(expected[q[0]], expected[q[1]], caliper, rng)
                q = [q[j][pairs[j]] for j in (0, 1)]
                empty, ok = [], np.ones(len(q[0]), bool)
                for j in (0, 1):
                    e = np.flatnonzero((after == j) & (gap == g) & (flash == 0))
                    if not len(e):
                        ok[:] = False
                        empty.append(q[j])
                        continue
                    # Random order breaks ties between copies of one event.
                    e = rng.permutation(e)
                    cost = np.abs(expected[q[j]][:, None] - expected[e])
                    if near_ms is not None:
                        away = np.abs(exit_ms[q[j]][:, None] - exit_ms[e])
                        cost = np.where(away <= near_ms, cost, 9)
                    near = cost.argmin(1) if len(q[j]) else np.zeros(0, int)
                    ok &= cost[np.arange(len(near)), near] <= CALIPER
                    empty.append(e[near])
                for j in (0, 1):
                    chosen[0][j].append(q[j][ok])
                    chosen[1][j].append(empty[j][ok])
            for j in (0, 1):
                f, e = (np.concatenate(chosen[i][j]) for i in (0, 1))
                count[s, c] = len(f)
                if not len(f):
                    continue
                sums = [population[h, x].sum(0) for h in (b, a) for x in (f, e)]
                traces[s, c, j] = sums
                # Responses of one unit from separate trials: no noise bias.
                parts = []
                for half in (True, False):
                    m = [x[first[x] == half] for x in (f, e)]
                    if min(map(len, m)) == 0:
                        break
                    r = z[np.ix_(halves[b], m[0])].mean(1) - z[
                        np.ix_(halves[b], m[1])
                    ].mean(1)
                    parts.append(r[:, WINDOW].reshape(len(r), -1, 5).mean(-1))
                if len(parts) == 2:
                    power[s, c, j] = (parts[0] * parts[1]).mean() * len(f)
    return traces, power, count, slopes


def session(z, events, draws=DRAWS, splits=SPLITS, seed=0, near_ms=None):
    """Return the split results of the data (draw 0) and of each trial resample."""
    rng = np.random.default_rng(seed)
    trial, after, slots, flash = events[:, :4].astype(int).T
    gap = np.digitize(slots, [4, 5, 7])
    names = np.unique(trial)
    where = [np.flatnonzero(trial == n) for n in names]
    out = []
    for d in range(draws + 1):
        k = np.arange(len(trial))
        if d:
            k = np.concatenate(
                [where[i] for i in rng.integers(0, len(names), len(names))]
            )
        args = z[:, k], trial[k], after[k], gap[k], flash[k], events[k, 5]
        for _ in range(DRAW_SPLITS if d else splits):
            # Unit-flash pairs: the weight of a session inside its mouse.
            out.append([x * len(z) for x in one_split(*args, rng, near_ms)])
    return [np.array(x, np.float32) for x in zip(*out)]


def combine(sessions, rows):
    """Return the measures of one mouse from the summed splits `rows`."""
    traces, power, count, slopes = (
        np.sum([s[i][rows] for s in sessions], 0, dtype=float) for i in range(4)
    )
    traces = traces / count[..., None, None, None]  # minus the pre-stimulus rate
    based = traces - traces[..., :40].mean(-1, keepdims=True)  # the 40 ms check
    evoked = traces[..., [0, 2], :] - traces[..., [1, 3], :]
    trace = evoked[..., 0, :].mean((0, 1))
    flash, empty = (traces[..., k, :].mean((0, 1)) for k in (0, 1))
    checked = (based[..., 0, :] - based[..., 1, :]).mean((0, 1))

    def size_of(x):
        return window_peak(
            x.reshape(*x.shape[:-1], -1, 10).mean(-1), BIN_MS, start_ms=20
        )

    ratio = slopes[..., 0].sum((0, 1)) / slopes[..., 1].sum((0, 1))
    result = {
        "pre": traces[..., 0, :40].mean(-1).mean((0, 1)),
        "rise, no empty-slot control": traces[..., 0, WINDOW].mean(-1).mean((0, 1)),
        "rise": evoked[..., 0, WINDOW].mean(-1).mean((0, 1)),
        "rise, 40 ms before each flash": (based[..., 0, WINDOW] - based[..., 1, WINDOW])
        .mean(-1)
        .mean((0, 1)),
        "size": size_of(trace),
        "size, flash only": size_of(flash),
        "size, empty slot only": size_of(empty),
        "size, 40 ms before each flash": size_of(checked),
        **{
            f"{f}% time": evoked_time(trace, f / 100, baseline=0)
            for f in (10, 25, 50, 75)
        },
        "25% time up to 50 ms": evoked_time(trace, 0.25, 50, baseline=0),
        "25% time, flash only, pre-stimulus": evoked_time(flash, 0.25, baseline=0),
        "25% time, 40 ms before each flash": evoked_time(checked, 0.25),
        "unit size": np.sqrt(np.maximum((power / count[..., None]).mean((0, 1)), 0)),
    }
    return result, ratio[:, 1] - ratio[:, 0], trace


def load(f, min_slots=4):
    """Return firing ÷ mean rate minus the pre-stimulus rate, events, and that rate."""
    d = np.load(f)
    prestim = prestim_rate(f.parents[1] / "prestim" / f.name).astype(np.float32)
    z = (
        d["spikes"].astype(np.float32)
        * 1000
        / d["rate"][:, None, None].astype(np.float32)
    ) - prestim[:, None, None]
    ms = d["events"][:, 5]
    keep = ((ms >= -480) & (ms < -40)) | ((ms >= 0) & (ms < 160))
    keep &= d["events"][:, 2] >= min_slots  # gap in 40 ms slots
    return z[:, keep], d["events"][keep], prestim.mean()


def job(f, isolated=False, draws=DRAWS, near_ms=None, min_slots=4):
    z, events, level = load(f, min_slots)
    if isolated:
        keep = events[:, 4] >= 79
        z, events = z[:, keep], events[keep]
    return (
        f.stem,
        len(z),
        session(z, events, draws, seed=int(f.stem[7:15]), near_ms=near_ms),
        level,
    )


def run(root, workers=8):
    files = [root / "sessions" / f"{s}.npz" for s in sorted(SESSIONS)]
    rows, slope_rows, curves = [], [], {}
    for label, options in ANALYSES.items():
        draws = DRAWS if label == "main" else 0
        with Pool(workers) as pool:
            done = pool.map(partial(job, draws=draws, **options), files, chunksize=1)
        for mouse in sorted({name[:6] for name, *_ in done}):
            sessions = [x for name, _, x, _ in done if name[:6] == mouse]
            pairs = sum(
                x[2][:SPLITS].mean((0, 1)) / n
                for name, n, x, _ in done
                if name[:6] == mouse
            )
            # one session per mouse: the pre-stimulus rate of its population
            level = np.mean([v for name, *_, v in done if name[:6] == mouse])
            main = combine(sessions, slice(0, SPLITS))
            boot = [
                combine(
                    sessions,
                    slice(SPLITS + DRAW_SPLITS * d, SPLITS + DRAW_SPLITS * (d + 1)),
                )
                for d in range(draws)
            ]
            for metric, v in main[0].items():
                for c, condition in enumerate(CONDITIONS):
                    delta = [b[0][metric][c, 1] - b[0][metric][c, 0] for b in boot]
                    lo, hi = (
                        np.nanpercentile(delta, [2.5, 97.5]) if boot else [np.nan] * 2
                    )
                    rows.append(
                        [
                            label,
                            mouse,
                            condition,
                            metric,
                            *v[c],
                            v[c, 1] - v[c, 0],
                            lo,
                            hi,
                            pairs[c],
                            np.isnan(delta).mean() if boot else np.nan,
                        ]
                    )
            for j, period in enumerate(["in-port", "post-exit"]):
                lo, hi = (
                    np.nanpercentile([b[1][j] for b in boot], [2.5, 97.5])
                    if boot
                    else [np.nan] * 2
                )
                pre = main[0]["pre"][0, j] + level  # back to firing ÷ mean rate
                scaling = main[0]["rise"][0, j] / pre
                slope_rows.append([label, mouse, period, main[1][j], lo, hi, scaling])
            if label == "main":
                curves[mouse] = np.array([main[2], *(b[2] for b in boot)])
    table = pd.DataFrame(
        rows,
        columns="analysis mouse condition metric in_port post_exit difference lo hi pairs undefined".split(),
    )
    slopes = pd.DataFrame(
        slope_rows, columns="analysis mouse period slope lo hi scaling".split()
    )
    table.to_csv(root / "prefiring.csv", index=False)
    slopes.to_csv(root / "prefiring_slopes.csv", index=False)
    np.savez_compressed(root / "curves.npz", **curves)
    return table, slopes


def interval(d):
    d = d.dropna()
    return np.round([d.mean(), *t.interval(0.95, len(d) - 1, d.mean(), d.sem())], 3)


def report(table, slopes):
    for (analysis, metric, condition), g in table.groupby(
        ["analysis", "metric", "condition"], sort=False
    ):
        print(
            f"\n{analysis} | {metric} | {condition}: mean [95% t], 4 mice",
            interval(g.difference),
        )
        print(g.iloc[:, [1, 4, 5, 6, 7, 8, 9, 10]].round(3).to_string(index=False))
    print("\n", slopes.round(3).to_string(index=False))
    for (analysis, period), g in slopes.groupby(["analysis", "period"]):
        print(
            analysis,
            period,
            "slope",
            interval(g.slope),
            "slope - scaling",
            interval(g.slope - g.scaling),
        )


def plot(root, table):
    """Plot means of the mice; every error is the SEM between mice."""
    table = table[table.analysis == "main"]
    curves = np.load(root / "curves.npz")
    with plt.rc_context(SLIDE_STYLE):
        fig, (a, *rest) = figure(4, (17, 4.3), left=0.055, wspace=0.62)
        for j, (name, color) in enumerate(
            zip(["in-port", "post-exit"], PERIOD_COLORS.values())
        ):
            y = [gaussian_filter1d(curves[m][0, 1, j], 2) for m in curves]
            across(a, np.arange(-40, 120) + 0.5, y, color)
            write(a, name, 0.98 - 0.09 * j, color, 0.98, "right")
        a.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        a.set(xlim=(-40, 110), xticks=[0, 50, 100], xlabel="time from flash (ms)")
        a.set_ylabel("firing minus moments without\na flash (÷ mean rate)")
        change = "post-exit minus in-port\n(÷ mean rate)"
        for ax, metric, text in zip(
            rest,
            ["pre", "size", "unit size"],
            [
                "pre-flash firing minus\npre-stimulus,",
                "flash minus no flash,",
                "response of each unit,",
            ],
        ):
            for i, condition in enumerate(CONDITIONS):
                g = table[(table.metric == metric) & (table.condition == condition)]
                mouse_means(ax, i, g.mouse, g.difference, OBSERVED_COLOR)
            ax.set(xlim=(-0.5, 1.5), ylabel=f"{text}\n{change}")
            ax.set_xticks([0, 1], ["all\nflashes", "same pre-\nflash firing"])
        fig.savefig(root / "prefiring.svg", bbox_inches="tight")
    plt.close(fig)


def synthetic(seed):
    """Firing is higher after the exit and drifts back to the mean of its period."""
    rng = np.random.default_rng(seed)
    n, time = 900, np.arange(-40, 120)
    trial = np.repeat(np.arange(n // 3), 3)
    after = trial % 2
    flash = rng.integers(0, 2, n)
    drift = 0.35 * rng.standard_normal(n)[:, None] * np.exp(-np.maximum(time, 0) / 60)
    level = np.where(after, 1.3, 0.8)[:, None] + drift
    bump = 0.8 * np.exp(-((time - 40) ** 2) / 128)
    events = np.column_stack([trial, after, np.full(n, 3), flash, *np.zeros((2, n))])
    out = []
    for response in (bump, bump * level):  # adds, scales
        rate = np.maximum(level + flash[:, None] * response, 0.02)
        z = (rng.random((60, n, 160)) < 0.008 * rate) / 0.008
        result, slope, _ = combine(
            [session(z.astype(np.float32), events, 0, 6)], slice(None)
        )
        metrics = ["pre", "rise, no empty-slot control", "rise", "unit size"]
        out.append([*(np.diff(result[k][1])[0] for k in metrics), slope.mean()])
    return out


def demo(seeds=24):
    with Pool(8) as pool:
        adds, scales = np.mean(pool.map(synthetic, range(seeds)), 0).round(3)
    print("demo, matched (pre, rise without empty slots, rise, unit size, slope)")
    print("response adds:", adds, " response scales:", scales)
    assert max(abs(adds[0]), abs(scales[0])) < 0.02
    assert adds[1] > 0.15  # the false effect that the empty slots remove
    assert abs(adds[2]) < 0.05 and abs(adds[4]) < 0.06
    assert scales[4] > 0.1


if __name__ == "__main__":
    demo()
    if len(sys.argv) > 1:
        root = Path(sys.argv[1])
        results = run(root)
        report(*results)
        plot(root, results[0])
