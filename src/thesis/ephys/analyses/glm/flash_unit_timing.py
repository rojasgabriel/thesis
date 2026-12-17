"""Does the flash response of single units get earlier after the center exit?

The population response peaks earlier after the exit. Two explanations:
- timing: the response of each unit gets earlier.
- unequal gain: no unit changes its time course, but units that respond early
  grow more than units that respond late (a gain that differs between units, as
  in Mineault et al. 2016, J Neurosci 36:6382).

Comparison: post-exit (0 to 200 ms from the exit) against in-port flashes (-480
to -120 ms, so the response ends before the exit), paired inside each unit.
Data: `sessions/*.npz` in the directory given as argument, extracted on Hodgkin by
the `extract.py` saved there (as for `flash_exit_approach`); only the main session
of each mouse (`thesis.behavior.trials.SESSIONS`, 4 mice).
Units: stable units of both signs, >=2 spikes/s. All units are used; there is no
excited/suppressed split.
Flashes: not the first flash; main set: gap >=160 ms after the previous flash
(check: >=120 ms); complete -40 to 120 ms window before the response entry.

Response of a unit: flash trace minus the trace of empty flash slots of the same
session, period, gap class and time from the exit (40 ms steps), minus its mean
divided by the mean rate of the unit. Both periods get the same mix of gaps.
Baseline: the shared pre-stimulus baseline (each unit's firing from -40 to 0 ms
before the first flash of the trial, the same in both periods; Gabriel,
2026-12-17) cancels in flash minus empty slot, so nothing more is subtracted
(`evoked_time(..., baseline=0)`). Check "40 ms before each flash": the mean of
this difference from -40 to 0 ms before each flash is also subtracted.
Residual offset: flash and empty-slot windows can be up to 40 ms apart, so the
difference can keep an offset before the flash, which would count as evoked
spikes. The report gives it for each mouse and period (mean of -40 to 0 ms ÷
mean rate), with the level before the flash of the flash and of the empty-slot
traces alone minus the pre-stimulus rate (`peaks.prestim_rate`, from
`prestim/<session>.npz` in the same directory). The gain-only reference keeps
the observed offset of each period, and the check above shows its effect on the
same units. Every measure uses raw spikes in 1 ms bins; `SIGMA` smooths the
traces in the figure only.

Response time: `peaks.evoked_time`, the time when 25 % of the evoked spikes of 0
to 80 ms have arrived. `TIMES` holds the checks. The end at 50 ms cuts the late
in-port response, so it works against an earlier post-exit response. The main
flash set leaves out the 120 ms gap, where the baseline can hold the tail of the
previous response; "gap >=120 ms" adds it back.

Onset or a larger early part: for the clear units of each mouse, the report also
gives the 10 % time of their mean trace and the mean evoked spikes per unit (÷ mean
rate, ± SD over resampled trials) in `WINDOWS`. A larger early part also moves the
10 % time earlier, so the time alone cannot tell the two apart. 10 to 25 ms ends
before the in-port 10 % time: firing there post-exit, and not in-port, is an
earlier start.

Noise alone also gives a time, so units are chosen by the size of the response:
the largest 10 ms bin of `SEARCH`, in SD over resampled trials. The choice does
not use the time.

Measures:
- population: time of the mean over all units.
- groups: units with >=`RESPONSE` SD in one half of the in-port trials, in thirds
  by their time in that half. The other half gives the in-port trace, so noise
  that sets the group cannot set the trace. Mean over `SPLITS` random halves.
- clear units: >=`CLEAR` SD in both periods. Median paired change.
- held-out units: units with >=`RESPONSE` SD in both periods in one half of the
  trials (about 4 SD in all trials), median paired change in the other half. Noise
  that selects a unit cannot set its time. "same-half units" are the same units
  measured in the half that selected them. Mean over the splits and both directions.
- precise units: clear units with an SD of the time <=`PRECISE` ms in both
  periods. A check, because this choice uses the time.
A clear unit has no time when its evoked sum is not above the noise before the
flash (see `evoked_time`). The medians use clear units with a time in both periods;
the report gives the number per period, and the share of population draws and of
gain-only repeats without a time.
The means across mice are also given without each mouse in turn.
`clear_units.csv` lists the clear units, with ids from `unit_ids.npz` in the same
directory: the unit ids of each session in the order of `spikes`, made by loading
the units again with `fit.analysis_units` and the same rate rule (the rates of all
438 units match the saved rates).

Unequal-gain reference (no unit changes its timing): the post-exit response of
each unit is its own in-port response times one number (10 ms bins, least
squares, corrected for the noise of the in-port response, not below 0). The real
trial noise of each period is added, and all measures are made again `NULLS`
times. It also shows the bias of each measure at the real spike counts.

Sampling unit: the mouse (units have equal weight inside a mouse). Across mice:
mean and 95 % t interval. Intervals of one mouse: population, resampled trials;
clear units, resampled units.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.peaks import evoked_time, prestim_rate
from thesis.plotting import (
    MODEL_COLOR,
    OBSERVED_COLOR,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    mouse_marker,
)

SIGMA = 3
DRAWS = 300
SPLITS = 20
NULLS = 100
RESPONSE = 3
CLEAR = 4
PRECISE = 8
SEARCH = (10, 80)  # ms, for the size of the largest 10 ms bin
WINDOWS = {"10-25 ms": (10, 25), "0-50 ms": (0, 50), "50-80 ms": (50, 80)}
GROUPS = ["early", "middle", "late"]
# label: (fraction, end in ms)
TIMES = {
    "25%": (0.25, 80),
    "10%": (0.10, 80),
    "50%": (0.50, 80),
    "25%, to 50 ms": (0.25, 50),
    "25%, to 70 ms": (0.25, 70),
    "25%, to 100 ms": (0.25, 100),
}
# label: (least time to the next flash in ms, least gap before the flash in 40 ms
# slots, subtract the 40 ms before each flash)
ANALYSES = {
    "main": (0, 4, False),
    "40 ms before each flash": (0, 4, True),
    "next flash >=80 ms": (79, 4, False),
    "gap >=120 ms": (0, 3, False),
}


def contrast(events, copies, rule):
    """Return event weights (period x draw x event): flashes +, empty slots -."""
    isolated, least_gap = rule[:2]
    trial, _, gap, flash, following, exit_ms, _ = events.T
    ids = np.unique(trial, return_inverse=True)[1]
    short = gap < least_gap
    gap = np.digitize(gap, [4, 5, 7])
    period = np.select(
        [(exit_ms >= -480) & (exit_ms < -120), (exit_ms >= 0) & (exit_ms < 200)],
        [0, 1],
        -1,
    )
    period[(following < isolated) | short] = -1
    cell = gap * 100 + np.floor(exit_ms / 40).astype(int) + 20
    weight = copies[:, ids]
    # flashes and empty slots of each cell: draw x period x gap
    out = np.zeros((2, *weight.shape))
    n = np.zeros((2, len(weight), 4))
    for p in (0, 1):
        for c in np.unique(cell[period == p]):
            f = (period == p) & (cell == c) & (flash == 1)
            s = (period == p) & (cell == c) & (flash == 0)
            a, b = weight[:, f].sum(1), weight[:, s].sum(1)
            ok = (a > 0) & (b > 0)
            out[p][:, f] = weight[:, f] * ok[:, None]
            out[p][:, s] = -weight[:, s] * (ok * a / np.maximum(b, 1))[:, None]
            n[p][:, c // 100] += a * ok
    # the same gap mix in both periods
    common = n[0] * n[1] / np.maximum(n.sum(0), 1)
    # a draw without a shared gap class gives no weights; `session_job` skips it
    common /= np.where(common.sum(1) > 0, common.sum(1), np.nan)[:, None]
    for p in (0, 1):
        out[p] *= (common / np.maximum(n[p], 1))[:, gap]
    return out


def traces(spikes, rate, weights):
    """Return the raw responses (draw x unit x ms), ÷ mean rate, no baseline."""
    n, e, k = spikes.shape
    y = weights @ spikes.transpose(1, 0, 2).reshape(e, -1)
    return y.reshape(-1, n, k) * 1000 / rate[:, None]


def response_time(y, label="25%"):
    """Return the response time (ms) of each raw trace."""
    return evoked_time(y, *TIMES[label], baseline=0)


def bins(y):
    """Return 10 ms bins of the search window."""
    part = y[..., 40 + SEARCH[0] : 40 + SEARCH[1]]
    return part.reshape(*part.shape[:-1], -1, 10).mean(-1)


def size(y, sd):
    """Return the size of the largest 10 ms bin of each unit, in SD."""
    part = bins(y)
    at = part.argmax(-1)[:, None]
    return np.take_along_axis(part / sd, at, -1)[:, 0]


def held_out(halves, sd):
    """Return the change (measure x same or other half) and the unit counts."""
    shift, count = [], []
    for pair in halves:
        time = [np.stack([response_time(h, k) for k in TIMES]) for h in pair]
        change = [x[:, 1] - x[:, 0] for x in time]
        for i in (0, 1):
            keep = np.all([size(pair[i][p], sd[p]) >= RESPONSE for p in (0, 1)], 0)
            part = np.array([change[i][:, keep], change[1 - i][:, keep]])
            shift.append(np.nanmedian(part, -1).T if keep.any() else np.nan)
            count.append([keep.sum(), np.isfinite(part[1, 0]).sum()])
    shift = [np.broadcast_to(x, (len(TIMES), 2)) for x in shift]
    return np.nanmean(shift, 0), np.mean(count, 0)


def grouped(half_a, half_b, post, sd):
    """Return summed traces (group x period x time) and unit counts."""
    time = response_time(half_a)
    keep = np.flatnonzero((size(half_a, sd) >= RESPONSE) & np.isfinite(time))
    order = keep[np.argsort(time[keep])]
    total, count = np.zeros((len(GROUPS), 2, post.shape[-1])), np.zeros(len(GROUPS))
    for g, k in enumerate(np.array_split(order, len(GROUPS))):
        total[g] = half_b[k].sum(0), post[k].sum(0)
        count[g] = len(k)
    return total, count


def window_sums(y):
    """Return the evoked spikes (÷ mean rate) in each of `WINDOWS`."""
    return (
        np.stack([y[..., 40 + a : 40 + b].sum(-1) for a, b in WINDOWS.values()], -1)
        / 1000
    )


def measure(y, noise, halves):
    """Return all measures of one session: y and noise are period x ... traces."""
    sd = [bins(noise[p]).std(0) for p in (0, 1)]
    spread = [np.nanstd(response_time(y[p] + noise[p]), 0) for p in (0, 1)]
    clear = np.all([size(y[p], sd[p]) >= CLEAR for p in (0, 1)], 0)
    # half of the trials: the noise is sqrt(2) larger
    half_sd = [2**0.5 * x for x in sd]
    sums = [grouped(a[0], b[0], y[1], half_sd[0]) for a, b in halves]
    held, held_count = held_out(halves, half_sd)
    return dict(
        sum=y.sum(1),
        clear_sum=y[:, clear].sum(1),
        offset=y[..., :40].mean(-1).T,  # unit x period
        offset_sd=np.array(
            [noise[p][:, clear, :40].mean((1, 2)).std() for p in (0, 1)]
        ),
        n=y.shape[1],
        # unit x period x measure
        times=np.stack([response_time(y, k) for k in TIMES], -1).transpose(1, 0, 2),
        spread=np.array(spread).T,
        held=held,
        held_count=held_count,
        size=np.array([bins(y[p]).max(-1) for p in (0, 1)]).T,
        size_sd=np.array([size(y[p], sd[p]) for p in (0, 1)]).T,
        clear=clear,
        parts=window_sums(y).transpose(1, 0, 2),  # unit x period x window
        parts_sd=np.array(
            [window_sums(noise[p][:, clear]).mean(1).std(0) for p in (0, 1)]
        ),
        precise=clear & (np.max(spread, 0) <= PRECISE),
        groups=np.mean([s[0] for s in sums], 0),
        counts=np.mean([s[1] for s in sums], 0),
    )


def session_job(args):
    file, rule = args
    rng = np.random.default_rng(int(file.stem[-6:]))
    d = np.load(file)
    spikes, rate, events = d["spikes"].astype(np.float32), d["rate"], d["events"]
    n = len(np.unique(events[:, 0]))
    copies = np.ones((2 * DRAWS + 1, n))
    copies[1:] = rng.multinomial(n, np.ones(n) / n, 2 * DRAWS)
    w = contrast(events, copies, rule)
    good = np.flatnonzero(np.isfinite(w).all((0, 2)))[: DRAWS + 1]
    if len(good) <= DRAWS or good[0] != 0:
        print(file.stem, "left out: too few flashes", flush=True)
        return None
    w = w[:, good]
    y = np.array([traces(spikes, rate, w[p]) for p in (0, 1)])
    per_flash = rule[2]

    def before(x):
        return x[..., :40].mean(-1, keepdims=True)

    # level before the flash of the flash and empty-slot traces alone - pre-stimulus
    prestim = prestim_rate(file.parent.parent / "prestim" / file.name)
    alone = [
        [
            before(traces(spikes, rate, (sign * w[p, :1]).clip(min=0)))[0, :, 0]
            - prestim
            for p in (0, 1)
        ]
        for sign in (1, -1)
    ]
    if per_flash:
        y = y - before(y)
    real = y[:, 0]
    noise = y[:, 1:] - y[:, 1:].mean(1, keepdims=True)
    halves = []
    while len(halves) < SPLITS:
        a = rng.permutation(n) % 2
        half = contrast(events, np.array([a, 1 - a], float), rule)
        if np.isfinite(half).all():
            both = np.array([traces(spikes, rate, x) for x in half])
            if per_flash:
                both = both - before(both)
            halves.append(both.transpose(1, 0, 2, 3))  # half x period x unit x ms
    observed = measure(real, noise, halves)
    # the draws of the population and of the peak times of single units
    observed["draws"] = y[:, 1:].sum(2)
    observed["alone"] = np.array(alone).transpose(2, 1, 0)  # unit x period x trace

    # gain only: no timing change, the observed offset of each period kept
    offset = before(real)
    a, b = bins(real[0] - offset[0]), bins(real[1] - offset[1])
    power = (a * a).sum(1)
    signal = np.maximum(power - (bins(noise[0]) ** 2).mean(0).sum(1), power / 4)
    gain = np.maximum((a * b).sum(1) / np.maximum(signal, 1e-9), 0)
    truth = np.array([real[0], gain[:, None] * (real[0] - offset[0]) + offset[1]])
    null = []
    for _ in range(NULLS):
        i, j, *rest = rng.choice(DRAWS, 12, replace=False)
        sim = truth + np.array([noise[0, i], noise[1, j]])
        half = [truth + np.sqrt(2) * noise[:, q] for q in rest]
        null.append(measure(sim, noise, list(zip(half[::2], half[1::2]))))
    return (
        file.stem[:6],
        observed,
        null,
        truth.sum(1),
        np.median(gain),
    )


def combine(parts):
    """Average the sessions of one mouse with equal weight for each unit."""
    n = sum(p["n"] for p in parts)
    count = np.sum([p["counts"] for p in parts], 0)
    return dict(
        n=n,
        population=np.sum([p["sum"] for p in parts], 0) / n,
        clear_mean=np.sum([p["clear_sum"] for p in parts], 0)
        / max(sum(p["clear"].sum() for p in parts), 1),
        times=np.concatenate([p["times"] for p in parts]),
        spread=np.concatenate([p["spread"] for p in parts]),
        clear=np.concatenate([p["clear"] for p in parts]),
        parts=np.concatenate([p["parts"] for p in parts]),
        offset=np.concatenate([p["offset"] for p in parts]),
        offset_sd=np.sqrt(
            np.nansum([(p["clear"].sum() * p["offset_sd"]) ** 2 for p in parts], 0)
        )
        / max(sum(p["clear"].sum() for p in parts), 1),
        alone=np.concatenate([p["alone"] for p in parts if "alone" in p])
        if all("alone" in p for p in parts)
        else None,
        # SD of the mean over the clear units of all sessions
        parts_sd=np.sqrt(
            np.nansum([(p["clear"].sum() * p["parts_sd"]) ** 2 for p in parts], 0)
        )
        / max(sum(p["clear"].sum() for p in parts), 1),
        precise=np.concatenate([p["precise"] for p in parts]),
        groups=np.sum([p["groups"] for p in parts], 0)
        / np.maximum(count, 1)[:, None, None],
        counts=count,
        held=np.average([p["held"] for p in parts], 0, [p["n"] for p in parts]),
        held_count=np.sum([p["held_count"] for p in parts], 0),
        size=np.concatenate([p["size"] for p in parts]),
        size_sd=np.concatenate([p["size_sd"] for p in parts]),
    )


def changes(m):
    """Return {measure: {what: post-exit minus in-port time (ms)}} of one mouse."""
    out = {}
    for k, label in enumerate(TIMES):
        shift = m["times"][:, 1, k] - m["times"][:, 0, k]
        known = np.isfinite(shift)
        mine, precise = shift[m["clear"] & known], shift[m["precise"] & known]
        row = {"population": np.subtract(*response_time(m["population"], label)[::-1])}
        for g, pair in zip(GROUPS, response_time(m["groups"], label)):
            row[g] = pair[1] - pair[0]
        row["clear units"] = np.median(mine) if len(mine) else np.nan
        row["same-half units"], row["held-out units"] = m["held"][k]
        row["precise units"] = np.median(precise) if len(precise) else np.nan
        row["share of clear units earlier"] = (mine < 0).mean() if len(mine) else np.nan
        out[label] = {a: float(b) for a, b in row.items()}
    return out


def analyze(files, rule, pool):
    done = pool.map(session_job, [(f, rule) for f in files], chunksize=1)
    done = [r for r in done if r is not None]
    result = {}
    for mouse in sorted({r[0] for r in done}):
        mine = [r for r in done if r[0] == mouse]
        real = combine([r[1] for r in mine])
        null = [combine([r[2][i] for r in mine]) for i in range(NULLS)]
        draws = sum(r[1]["draws"] for r in mine) / real["n"]
        pop = [response_time(draws[p]) for p in (0, 1)]
        rng = np.random.default_rng(0)
        shift = (real["times"][:, 1, 0] - real["times"][:, 0, 0])[real["clear"]]
        shift = shift[np.isfinite(shift)]
        picks = rng.integers(len(shift), size=(2000, len(shift)))
        resampled = np.median(shift[picks], 1)
        result[mouse] = dict(
            real=real,
            observed=changes(real),
            null=[changes(m) for m in null],
            null_units=[m["clear"].sum() for m in null],
            gain_only=sum(r[3] for r in mine) / real["n"],
            gain=[float(r[4]) for r in mine],
            population_lost=float(np.isnan(pop[1] - pop[0]).mean()),
            population_ci=np.nanpercentile(pop[1] - pop[0], [2.5, 97.5]).tolist(),
            unit_ci=np.percentile(resampled, [2.5, 97.5]).tolist(),
        )
    return result


def across(values):
    d = np.array(values, float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return "too few mice"
    lo, hi = t.interval(0.95, len(d) - 1, d.mean(), d.std(ddof=1) / len(d) ** 0.5)
    return f"{d.mean():6.1f} [{lo:6.1f}, {hi:6.1f}]"


def report(name, result):
    print(f"\n== {name}")
    print("an interval of nan: the standard deviation between mice is 0")
    for mouse, r in result.items():
        real = r["real"]
        print(
            f"{mouse}: {real['n']} units, {real['clear'].sum()} clear,"
            f" {real['precise'].sum()} precise"
            f" (reference {np.mean(r['null_units']):.0f}),"
            f" held-out {real['held_count'][0]:.1f}"
            f" ({real['held_count'][1]:.1f} with a time),"
            f" units per group {real['counts'].round().astype(int).tolist()},"
            f" median gain {r['gain']}"
        )
        print(
            "   in-port, post-exit: population",
            response_time(real["population"]).round(1).tolist(),
            "groups",
            response_time(real["groups"]).round(1).tolist(),
        )
        c = real["clear"]
        ten = real["times"][c, :, list(TIMES).index("10%")]
        mean = real["parts"][c].mean(0)  # period x window
        windows = "; ".join(
            f"{w} {mean[0, j]:.3f} ± {real['parts_sd'][0, j]:.3f},"
            f" {mean[1, j]:.3f} ± {real['parts_sd'][1, j]:.3f}"
            for j, w in enumerate(WINDOWS)
        )
        print(
            f"   clear units: 10% time of the mean trace in-port, post-exit"
            f" {np.round(response_time(real['clear_mean'], '10%'), 1).tolist()};"
            f" median 10% change {np.nanmedian(ten[:, 1] - ten[:, 0]):.1f} ms"
            f" ({(ten[:, 1] < ten[:, 0]).sum()} of {c.sum()} earlier)"
        )
        print(f"   clear units, evoked spikes per unit in-port, post-exit: {windows}")
        off = real["offset"]
        print(
            "   offset before the flash (÷ mean rate), in-port, post-exit:"
            f" all units {off.mean(0).round(3).tolist()},"
            f" clear units {off[c].mean(0).round(3).tolist()}"
            f" ± {real['offset_sd'].round(3).tolist()}"
        )
        if real["alone"] is not None:
            level = real["alone"].mean(0)  # period x (flash, empty)
            print(
                "   level before the flash minus pre-stimulus, all units,"
                f" in-port, post-exit: flash traces {level[:, 0].round(2).tolist()},"
                f" empty slots {level[:, 1].round(2).tolist()}"
            )
        print(
            "   change, 95%: population",
            np.round(r["population_ci"], 1),
            f"({r['population_lost']:.0%} of draws without a time)",
            "clear units",
            np.round(r["unit_ci"], 1),
        )
    first = next(iter(result.values()))["observed"]
    for k, label in enumerate(first):
        print(label)
        for mouse, r in result.items():
            known = np.isfinite(r["real"]["times"][r["real"]["clear"], :, k])
            lost = np.mean([np.isnan(v[label]["population"]) for v in r["null"]])
            print(
                f"   {mouse}: clear units with a time: in-port {known[:, 0].sum()},"
                f" post-exit {known[:, 1].sum()}, both {known.all(1).sum()}"
                f" of {len(known)}; gain-only population without a time {lost:.0%}"
            )
        for key in first[label]:
            obs = [r["observed"][label][key] for r in result.values()]
            ref = [
                np.nanmean([x[label][key] for x in r["null"]]) for r in result.values()
            ]
            print(
                f"   {key:28s} {np.round(obs, 2)} {across(obs)}"
                f" | gain only {np.round(ref, 2)} {across(ref)}"
                f" | difference {across(np.subtract(obs, ref))}"
            )
            if label == "25%" and key in ("clear units", "held-out units"):
                for j, mouse in enumerate(result):
                    print(f"      without {mouse}: {across(np.delete(obs, j))}")


def plot(result, out):
    orange, green = PERIOD_COLORS.values()
    x = np.arange(-40, 120) + 0.5
    mice = list(result)
    with plt.rc_context(SLIDE_STYLE):
        fig = plt.figure(figsize=(14, 8))
        top = fig.add_gridspec(1, 4, left=0.075, right=0.99, top=0.9, bottom=0.6)
        low = fig.add_gridspec(
            1, 2, left=0.075, right=0.99, top=0.44, bottom=0.1, width_ratios=[1, 2.2]
        )
        axes = top.subplots(sharex=True, sharey=True)

        def line(ax, values, color, ls="-"):
            values = gaussian_filter1d(np.array(values), SIGMA, axis=-1)
            mean, sem = values.mean(0), values.std(0, ddof=1) / len(values) ** 0.5
            if ls == "-":
                ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)
            ax.plot(x, mean, color=color, lw=2.2, ls=ls)

        for ax in axes:
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.axvline(0, color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
            ax.set(xlim=(-20, 110), xticks=[0, 50, 100], xlabel="time from flash (ms)")
            ax.tick_params(labelleft=True)
        for p, color in enumerate([orange, green]):
            line(axes[0], [r["real"]["population"][p] for r in result.values()], color)
            for g in range(len(GROUPS)):
                line(
                    axes[g + 1],
                    [r["real"]["groups"][g, p] for r in result.values()],
                    color,
                )
        line(
            axes[0],
            [r["gain_only"][1] for r in result.values()],
            MODEL_COLOR,
            (0, (4, 2)),
        )
        axes[0].set(title="all units", ylabel="response (÷ mean rate)")
        for ax, g in zip(axes[1:], GROUPS):
            ax.set_title(f"{g} third in-port")
        for k, (text, color) in enumerate(
            [("in-port", orange), ("post-exit", green), ("gain only", MODEL_COLOR)]
        ):
            axes[0].text(
                0.99,
                0.99 - 0.12 * k,
                text,
                color=color,
                ha="right",
                va="top",
                transform=axes[0].transAxes,
            )

        a, b = low.subplots()
        a.plot([0, 80], [0, 80], color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        for mouse, r in result.items():
            keep = r["real"]["clear"]
            at, sd = r["real"]["times"][keep, :, 0], r["real"]["spread"][keep]
            a.errorbar(
                at[:, 0],
                at[:, 1],
                xerr=sd[:, 0],
                yerr=sd[:, 1],
                fmt=mouse_marker(mouse),
                color=OBSERVED_COLOR,
                ms=4,
                lw=0.5,
                alpha=0.6,
                mew=0,
            )
        a.set(
            xlim=(0, 80),
            ylim=(0, 80),
            aspect="equal",
            xlabel="in-port response time (ms)",
            ylabel="post-exit response\ntime (ms)",
        )
        keys = ["population", *GROUPS, "clear units"]
        names = ["all units", *(f"{g} third\nin-port" for g in GROUPS), "clear\nunits"]
        b.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        for i, key in enumerate(keys):
            for j, mouse in enumerate(mice):
                r = result[mouse]
                at = i + (j - (len(mice) - 1) / 2) * 0.12
                null = [v["25%"][key] for v in r["null"]]
                b.vlines(
                    at + 0.04,
                    *np.nanpercentile(null, [2.5, 97.5]),
                    color=MODEL_COLOR,
                    lw=3,
                    alpha=0.35,
                )
                ci = {"population": "population_ci", "clear units": "unit_ci"}
                if key in ci:
                    b.vlines(at - 0.02, *r[ci[key]], color=OBSERVED_COLOR, lw=1.3)
                b.plot(
                    at - 0.02,
                    r["observed"]["25%"][key],
                    mouse_marker(mouse),
                    color=OBSERVED_COLOR,
                    ms=7,
                )
        b.set_xticks(range(len(keys)), names)
        b.set_ylabel("response time, post-exit\nminus in-port (ms)")
        # mouse markers in one row above the panel, away from the data
        for j, mouse in enumerate(mice):
            at = 0.4 + 0.155 * j
            b.plot(
                at,
                1.05,
                mouse_marker(mouse),
                color=OBSERVED_COLOR,
                ms=7,
                transform=b.transAxes,
                clip_on=False,
            )
            b.text(at + 0.015, 1.05, mouse, va="center", transform=b.transAxes)
        b.text(0.99, 0.12, "observed", ha="right", transform=b.transAxes)
        b.text(
            0.99,
            0.02,
            "gain only, 95%",
            color=MODEL_COLOR,
            ha="right",
            transform=b.transAxes,
        )
        for letter, ax in zip("abcd", [axes[0], axes[1], a, b]):
            ax.annotate(
                letter,
                (0, 1),
                (-48, 14),
                xycoords="axes fraction",
                textcoords="offset points",
                weight="bold",
                fontsize=17,
            )
        for end in (".svg", ".png"):
            fig.savefig(out / f"unit_timing{end}", bbox_inches="tight", dpi=130)
        plt.close(fig)


def demo():
    """The measures must tell a timing change from an unequal gain."""
    rng = np.random.default_rng(0)
    x = np.arange(-40, 120)
    latency = rng.uniform(30, 75, 300)

    def bump(at):
        return np.exp(-((x - at[:, None]) ** 2) / (2 * 7**2))

    gain = np.where(latency < 45, 3.0, 0.8)[:, None]
    for kind, post in [
        ("gain", gain * bump(latency)),
        ("timing", bump(latency - 12)),
    ]:
        # at SD 0.5 the half-trial changes shrink from -12 to about -9.5 ms
        noise = rng.normal(0, 0.25, (2, 100, 300, 160))
        y = np.array([bump(latency), post]) + noise[:, 0]
        halves = [(y + noise[:, 1], y + noise[:, 2])]
        c = changes(combine([measure(y, noise, halves)]))["25%"]
        if kind == "gain":
            assert c["population"] < -3 and abs(c["clear units"]) <= 1, c
            assert abs(c["held-out units"]) <= 1.5, c
        else:
            assert abs(c["clear units"] + 12) <= 1.5, c
            assert abs(c["held-out units"] + 12) <= 1.5, c
    print("demo passed")


def save_units(result, root):
    """Write the clear units of the main analysis."""
    ids = np.load(root / "unit_ids.npz")
    rows = []
    for session in SESSIONS:
        m = result[session[:6]]["real"]
        assert len(ids[session]) == m["n"], session
        for u in np.flatnonzero(m["clear"]):
            values = [*m["times"][u, :, 0], *m["spread"][u], *m["size"][u]]
            values = [f"{v:.3f}" for v in [*values, *m["size_sd"][u]]]
            rows.append(",".join([session, str(ids[session][u]), *values]))
    names = ["time_ms", "time_sd_ms", "size_over_mean_rate", "size_sd"]
    columns = [f"{p}_{n}" for n in names for p in ("in_port", "post_exit")]
    head = ",".join(["session", "unit_id", *columns])
    (root / "clear_units.csv").write_text("\n".join([head, *rows]) + "\n")


def both_rules(first, second):
    """Print the 25 % change of the units that are clear under both baselines."""
    print("\n== clear under both baselines (main, 40 ms before each flash)")
    rows = []
    for mouse in first:
        a, b = first[mouse]["real"], second[mouse]["real"]
        keep = a["clear"] & b["clear"]
        shift = [m["times"][keep, 1, 0] - m["times"][keep, 0, 0] for m in (a, b)]
        ok = np.isfinite(shift[0]) & np.isfinite(shift[1])
        rows.append([np.median(x[ok]) if ok.any() else np.nan for x in shift])
        print(
            f"{mouse}: {keep.sum()} units ({ok.sum()} with a time),"
            f" main {rows[-1][0]:.1f}, 40 ms before each flash {rows[-1][1]:.1f} ms"
        )
    rows = np.array(rows)
    print("main", across(rows[:, 0]), "| 40 ms before each flash", across(rows[:, 1]))
    print("difference", across(rows[:, 0] - rows[:, 1]))


def main(root):
    files = [root / "sessions" / f"{name}.npz" for name in SESSIONS]
    summary, results = {}, {}
    with Pool(6) as pool:
        for name, rule in ANALYSES.items():
            result = results[name] = analyze(files, rule, pool)
            report(name, result)
            summary[name] = {
                m: dict(
                    observed=r["observed"],
                    gain_only={
                        label: {
                            k: np.nanpercentile(
                                [v[label][k] for v in r["null"]], [2.5, 50, 97.5]
                            )
                            .round(2)
                            .tolist()
                            for k in row
                        }
                        for label, row in r["observed"].items()
                    },
                    clear_units=int(r["real"]["clear"].sum()),
                    precise_units=int(r["real"]["precise"].sum()),
                    units=r["real"]["n"],
                )
                for m, r in result.items()
            }
            if name == "main":
                plot(result, root)
                save_units(result, root)
    both_rules(results["main"], results["40 ms before each flash"])
    (root / "unit_timing.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    demo() if sys.argv[1] == "--demo" else main(Path(sys.argv[1]))
