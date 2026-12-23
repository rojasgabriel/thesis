"""How does the flash response change after the center exit, with matched flashes?

Averages only: no regression and no model.

Baseline: the pre-stimulus rate of each unit (`peaks.prestim_rate`, -40 to 0 ms
before the first flash of the trial, all trials), the same for in-port and
post-exit flashes and for empty slots (Gabriel, 2026-12-17). The 40 ms before
the same flashes is printed as the check "40 ms before each flash". Because the
firing before a flash is higher post-exit, every size is also given for empty
flash slots: if both rise alike, the firing level rises, not the response.

Response: the usual flash peak (`peaks.window_peak`): the mean population firing
within 10 ms of the center of the largest 10 ms bin (20 bins of 1 ms, raw),
found in each group of flashes apart,
minus the baseline. The search runs from 0 to 120 ms (Gabriel, 2026-12-17).
"flash minus empty" is the same measure of the
flash trace minus the empty-slot trace. The largest bin of the same trials holds
noise, more so with few flashes, so "split half" finds the peak in one half of
the trials and measures the other half (both ways, mean of `SPLITS` splits). The
timing is the time when 10, 25, 50 and 75% of the evoked spikes up to 80 ms have
arrived (`peaks.evoked_time`, raw 1 ms bins), with three baselines side by side:
"pre-stimulus" (a higher level before the flash makes it early; in-port firing
stays below the pre-stimulus rate, so the in-port time is mostly NaN), "minus empty
slot" (flash trace minus the empty-slot trace of the same groups and trial draw;
the shared baseline cancels exactly; the figures show this one) and "40 ms
before each flash". 75 minus 25% is the duration. A response that only gets narrower also has an
earlier 25% time, but then its 10% time does not get earlier by as much. The 25%
time with the sum up to 50, 70 and 100 ms is printed as a check: firing can fall
below the baseline after the post-exit peak, which makes the sum smaller and the
time early, and 50 ms leaves out most of that dip. No measure uses
smoothed data; only the plotted traces are smoothed (sigma 2 ms). Why the firing
level is higher after the exit is not asked here.

Comparisons:
- exit: post-exit (0 to 160 ms from the exit) against in-port flashes (-480 to
  -40 ms), all flashes, at the same time in the trial (100 ms steps), and at the
  same body speed (half a doubling; `flash_body_speed`, not for GRB006).
- isolated flashes: the same, but with no flash for >=120 ms after the flash too,
  and in-port flashes only until -120 ms, so that the response to another flash or
  the exit cannot fall in the window.
- all gaps (printed check only): with 120 ms gaps included.
- turn side: left against right choices at the same time from the exit (40 ms
  steps), then also at the same flash rate, because fast trains are rewarded on
  the right. In-port flashes are the control.

Matching: flashes are compared only inside a cell = session x gap before the
flash (160, 200-240, >=280 ms) x the matched variables. Flashes and empty slots
are balanced together: in every cell the four groups (flash or empty slot x the
two compared groups) get the same total weight, 1 / (sum of 1 / n), so "flash
minus empty slot" has the same gap mix in both terms and a tail of the flash
before cancels. A cell counts more when it has many events of all groups. Cells
without one of the groups are out (until 2026-12-21 flashes and empty slots were
balanced apart).

Data: `sessions/*.npz` in the directory given as argument, only the analyzed
session of each mouse (`SESSIONS`; stable units of both signs, >=2 spikes/s,
each divided by its mean rate; nonfirst flashes with a gap of >=160 ms, because
after 120 ms the pre-flash baseline can hold the end of the response to the
previous flash, and a complete -40 to
120 ms window before the response entry).

Sampling unit: the mouse. Figures show the mean of the mice and the SEM between
mice. The printed intervals of one mouse resample the trials of each session
(`DRAWS`) and match again.

The same measure at empty flash slots is printed as a check: it shows how much
of the result can come without a flash, from firing around the exit and from the
choice of the largest bin in noise.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.flash_body_speed import BIN, read_speed
from thesis.ephys.analyses.glm.peaks import evoked_time, prestim_rate, window_peak
from thesis.plotting import (
    OBSERVED_COLOR,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    mouse_marker,
)

STEPS = np.arange(-480, 361, 40)
CENTERS = STEPS[:-1] + 20
MS = np.arange(-40, 120) + 0.5  # centers of the 1 ms bins
CHECK = ", 40 ms before each flash"  # the old baseline, a named check
TIMING = "minus empty slot"  # timing baseline drawn in the figures
DRAWS = 1000
SPLITS = 200
FRACTIONS = [10, 25, 50, 75]  # % of the evoked spikes
EXIT = ["all flashes", "same time in trial", "same body speed"]
ISOLATED = "isolated flashes"
ALL_GAPS = "all gaps (with 120 ms)"
SIDE = ["same time from exit", "and same flash rate"]


def balance(cell, group, weight, groups=2):
    """Return weights that give every group (0 to `groups` - 1) the same total in
    every cell: 1 / (sum of 1 / total of each group). A cell without one of the
    groups gets 0. For two groups this is n1 n2 / (n1 + n2)."""
    ids = np.unique(cell, axis=0, return_inverse=True)[1].ravel()
    total = np.array([np.bincount(ids, weight * (group == g)) for g in range(groups)])
    with np.errstate(divide="ignore"):
        same = 1 / (1 / total).sum(0)
    own = total[group.astype(int), ids]
    return np.divide(weight * same[ids], own, out=np.zeros(len(ids)), where=own > 0)


def load(files):
    """Return one row per event and its population trace minus the pre-flash firing.

    `pre` is that pre-flash firing (-40 to 0 ms of the event); `shared` puts the
    pre-stimulus baseline in its place.
    """
    rows, traces = [], []
    for i, f in enumerate(files):
        d = np.load(f)
        z = np.tensordot(1000 / d["rate"], d["spikes"], (0, 0)) / len(d["rate"])
        e = d["events"]
        sides = np.load(f.parents[1] / "sides" / f"{f.stem}.npy")
        side, rate = np.array(
            [{int(a): b for a, *b in sides}[int(n)] for n in e[:, 0]]
        ).T
        rows.append(
            pd.DataFrame(
                dict(
                    session=i,
                    trial=e[:, 0],
                    gap=np.digitize(e[:, 2], [4, 5, 7]),
                    flash=e[:, 3] == 1,
                    exit_ms=e[:, 5],
                    following=e[:, 4],
                    elapsed=e[:, 6] // 100,
                    slot=np.rint(e[:, 6] / 40),
                    right=(side > 0).astype(int),
                    rate=rate,
                    speed=read_speed(f),
                    weight=float(len(d["rate"])),
                    pre=z[:, :40].mean(1),
                )
            )
        )
        traces.append(z - z[:, :40].mean(1, keepdims=True))
    e, z = pd.concat(rows, ignore_index=True), np.concatenate(traces)
    keep = ((e.exit_ms >= STEPS[0]) & (e.exit_ms < STEPS[-1])).to_numpy()
    e, z = e[keep].reset_index(drop=True), z[keep]
    e["step"] = np.digitize(e.exit_ms, STEPS) - 1
    e["post"] = (e.exit_ms >= 0).astype(int)
    e["used"] = (e.exit_ms < -40) | ((e.exit_ms >= 0) & (e.exit_ms < 160))
    e["speed_bin"] = np.floor(e.speed / BIN)
    return e, z


def comparisons(e):
    """Return {name: (rows, group, matched variables)}."""
    on = e.used & e.flash & (e.gap > 0)  # gap class 0 = 120 ms
    out = {
        EXIT[0]: (on, "post", []),
        EXIT[1]: (on, "post", ["elapsed"]),
        ALL_GAPS: (e.used & e.flash, "post", []),
        # flashes are on a 40 ms grid: > 100 ms means >= 120 ms
        ISOLATED: (
            on & (e.following > 100) & ((e.exit_ms < -120) | (e.post == 1)),
            "post",
            [],
        ),
    }
    if e.speed.notna().any():
        seen = on & e.speed.notna()
        out["all flashes with speed"] = (seen, "post", [])
        out[EXIT[2]] = (seen, "post", ["speed_bin"])
    for p, name in enumerate(["in-port", "post-exit"]):
        part = on & (e.post == p)
        out[f"{name}, {SIDE[0]}"] = (part, "right", ["step"])
        out[f"{name}, {SIDE[1]}"] = (part, "right", ["step", "rate"])
    return out


def analyze(e, z, draws, rng):
    """Return the group means for each comparison (draw x group), traces and curves."""
    ids = np.unique(e.session * 1e5 + e.trial, return_inverse=True)[1]
    by_session = [np.unique(ids[e.session == s]) for s in e.session.unique()]
    copies = np.ones((draws + 1, ids.max() + 1))
    for d in range(1, draws + 1):
        copies[d] = 0
        for k in by_session:
            np.add.at(copies[d], rng.choice(k, len(k)), 1)
    half = np.zeros((SPLITS, ids.max() + 1))
    for h in half:
        for k in by_session:
            h[rng.permutation(k)[: len(k) // 2]] = 1

    def average(rows, group, n, weights, y):
        """Return the weighted mean of y in each of n groups."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.array(
                [
                    weights[group == g]
                    @ y[rows][group == g]
                    / weights[group == g].sum()
                    for g in range(n)
                ]
            )

    means, traces, info, ones, halves = {}, {}, {}, {}, {}
    empty = e.assign(flash=~e.flash)
    tables = {"flash": comparisons(e), "empty": comparisons(empty)}
    for source in tables:
        for name, (mask, by, extra) in tables[source].items():
            # flashes and empty slots in one balance: same gap mix for both
            joint = np.flatnonzero(
                mask | tables["empty" if source == "flash" else "flash"][name][0]
            )
            joint_cell = e.loc[joint, ["session", "gap", *extra]].to_numpy(float)
            joint_group = e.loc[joint, by].to_numpy() + 2 * e.flash.to_numpy()[joint]
            mine = mask.to_numpy()[joint]
            rows = joint[mine]
            group = e.loc[rows, by].to_numpy()
            base = e.weight.to_numpy()[joint]

            def weigh(c):
                w = balance(joint_cell, joint_group, base * c[ids[joint]], groups=4)
                return w[mine]

            values, shapes = {k: [] for k in ("", CHECK)}, []
            for c in copies:
                w = weigh(c)
                trace = average(rows, group, 2, w, z)
                values[""].append(window_peak(trace, MS))
                values[CHECK].append(values[""][-1] - trace[:, :40].mean(-1))
                if len(shapes) <= 300:
                    shapes.append(trace)
            for k, v in values.items():
                means[source, name + k] = np.array(v)
            ones[source, name] = np.array(shapes)
            halves[source, name] = np.array(
                [average(rows, group, 2, weigh(c), z) for c in (*half, *(1 - half))]
            )
            if source == "flash":
                traces[name] = ones[source, name]
                w = weigh(np.ones(len(copies[0])))
                info[name] = [
                    f"{(w[group == g] > 0).sum()} of {(group == g).sum()}"
                    for g in (0, 1)
                ]
                if name == EXIT[2]:
                    s = e.speed.to_numpy()[rows]
                    info["log2 speed, matched"] = (
                        average(rows, group, 2, w, e.speed.to_numpy()).round(2).tolist()
                    )
                    info["log2 speed, all"] = [
                        round(s[group == g].mean(), 2) for g in (0, 1)
                    ]
    for name, y in traces.items():
        means["flash minus empty", name] = window_peak(y - ones["empty", name], MS)
        # check: before the flash, flash minus empty slot should be about 0
        means["flash minus empty", name + ", -40 to 0 ms"] = (y - ones["empty", name])[
            ..., :40
        ].mean(-1)
        flash, no_flash = halves["flash", name], halves["empty", name]
        for source, x in [
            ("flash", flash),
            ("empty", no_flash),
            ("flash minus empty", flash - no_flash),
        ]:
            other = np.roll(x, SPLITS, 0)  # the other half of each split
            v = window_peak(x, MS, latency_from=other)
            v[np.isnan(other).any(-1)] = np.nan
            means[source, name + ", split half"] = np.nanmean(v, 0)[None]
        for base, x, b in [
            ("pre-stimulus", y, 0),
            ("minus empty slot", y - ones["empty", name], 0),
            (CHECK[2:], y, None),
        ]:
            times = {f: evoked_time(x, f / 100, baseline=b) for f in FRACTIONS}
            for f, v in times.items():
                means["timing", f"{name}, {f}%, {base}"] = v
            means["timing", f"{name}, duration, {base}"] = times[75] - times[25]
            for end in (50, 70, 100):
                v = evoked_time(x, 0.25, end, baseline=b)
                means["timing", f"{name}, 25% up to {end} ms, {base}"] = v
    curves = {}
    n = len(CENTERS)
    on = e.flash & (e.gap > 0)
    for name, mask, group, size in [
        ("time", on, e.step, n),
        ("time, side", on, e.step + n * e.right, 2 * n),
    ]:
        rows = np.flatnonzero(mask)
        group = np.asarray(group)[rows]
        base = e.weight.to_numpy()[rows]
        values = [
            window_peak(
                average(rows, group, size, base * c[ids[rows]], z),
                MS,
            )
            for c in copies
        ]
        curves[name] = np.array(values), np.bincount(group, minlength=size)
    return means, traces, curves, info


def shared(e, z, files):
    """Return the traces of `load` minus the pre-stimulus rate instead of `pre`."""
    level = [prestim_rate(f.parents[1] / "prestim" / f.name).mean() for f in files]
    return z + (e.pre - np.take(level, e.session)).to_numpy()[:, None]


def mouse_job(args):
    mouse, files = args
    e, z = load(files)
    z = shared(e, z, files)
    result = analyze(e, z, DRAWS, np.random.default_rng(int(mouse[3:])))
    seen = e[e.speed.notna()]
    speed = (
        seen.groupby(["session", "trial", "step"])
        .speed.mean()
        .groupby("step")
        .quantile([0.25, 0.5, 0.75])
        .unstack()
    )
    return mouse, *result, speed


def report(done):
    rows = []
    for mouse, means, _, _, info, _ in done:
        print(mouse)
        for k, v in info.items():
            print("   ", k, v)
        for (source, name), v in means.items():
            # exit: post-exit - in-port; side: left - right
            diff = (v[:, 1] - v[:, 0]) * (
                -1 if "from exit" in name or "rate" in name else 1
            )
            for what, x in [
                ("first", v[:, 0]),
                ("second", v[:, 1]),
                ("difference", diff),
            ]:
                ci = [np.nan, np.nan, 0]  # split half: no trial draws
                if len(x) > 1:
                    ci = [
                        *np.nanpercentile(x[1:], [2.5, 97.5]),
                        np.isnan(x[1:]).mean(),
                    ]
                rows.append([mouse, source, name, what, x[0], *ci])
    df = pd.DataFrame(
        rows, columns="mouse source name what value lo hi undefined".split()
    )
    for key, g in df.groupby(["source", "name", "what"], sort=False):
        d = g.value.dropna()
        ci = np.round([d.mean(), *t.interval(0.95, len(d) - 1, d.mean(), d.sem())], 2)
        each = "  ".join(
            f"{r.mouse} {r.value:.2f} [{r.lo:.2f}, {r.hi:.2f}]"
            + f" ({r.undefined:.0%} undefined)" * (r.undefined > 0)
            for r in g.itertuples()
        )
        print(" | ".join(key), ci, " ", each)
    return df


def figure(n, size, **grid):
    """Return a slide-size figure with n lettered panels in one row."""
    fig, axes = plt.subplots(1, n, figsize=size)
    fig.subplots_adjust(bottom=0.2, top=0.9, right=0.985, **grid)
    for letter, ax in zip("abcd", axes):
        ax.text(-0.2, 1.05, letter, transform=ax.transAxes, weight="bold", fontsize=17)
        ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
    return fig, axes


def across(ax, x, values, color, ls="-"):
    """Plot the mean of the mice (rows) and the SEM between mice."""
    values = np.asarray(values)
    mean = values.mean(0)
    sem = values.std(0, ddof=1) / np.sqrt(len(values))
    ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.18, lw=0)
    ax.plot(x, mean, color=color, lw=2.2, ls=ls)


def trace(ax, done, name, group, color, ls="-"):
    y = [gaussian_filter1d(r[2][name][0, group], 2) for r in done]
    across(ax, np.arange(-40, 120) + 0.5, y, color, ls)
    ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
    ax.set(xlim=(-40, 110), xticks=[0, 50, 100], xlabel="time from flash (ms)")


def timing(ax, done, name):
    """Plot when each fraction of the evoked spikes has arrived."""
    for g, color in enumerate(PERIOD_COLORS.values()):
        y = [
            [r[1]["timing", f"{name}, {f}%, {TIMING}"][0, g] for f in FRACTIONS]
            for r in done
        ]
        across(ax, FRACTIONS, y, color)
        for r, v in zip(done, y):
            x = np.add(FRACTIONS, 3 * g - 1.5)
            ax.plot(x, v, mouse_marker(r[0]), color=color, alpha=0.4, ms=6, mew=0)
    ax.set(xlim=(4, 81), ylim=(0, None), xticks=FRACTIONS)
    ax.set(
        xlabel="evoked spikes (%)",
        ylabel="time after flash (ms),\nflash minus no flash",
    )


def over_time(ax, label="flash time from exit (ms)"):
    ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
    ax.set(xlim=(-480, 360), xticks=[-400, -200, 0, 200], xlabel=label)


def label(ax, text, y, color="black", x=0.03, ha="left"):
    ax.text(
        x, y, text, color=color, va="top", ha=ha, transform=ax.transAxes, fontsize=13
    )


def mouse_means(ax, x, mice, values, color):
    """Plot each mouse as a light marker, and the mean and SEM between mice."""
    values = np.asarray(values, float)
    near = x + (np.arange(len(values)) - (len(values) - 1) / 2) * 0.09 - 0.12
    for a, mouse, v in zip(near, mice, values):
        ax.plot(a, v, mouse_marker(mouse), color=color, alpha=0.4, ms=7, mew=0)
    sem = values.std(ddof=1) / np.sqrt(len(values))
    ax.errorbar(
        x + 0.2, values.mean(), sem, fmt="_", color=color, ms=16, mew=2.5, lw=1.8
    )


def differences(ax, df, names, ticks, colors, source="flash", shift=0.0, step=1.0):
    for i, (name, color) in enumerate(zip(names, colors)):
        g = df[(df.source == source) & (df["name"] == name) & (df.what == "difference")]
        mouse_means(ax, i * step + shift, g.mouse, g.value, color)
    ax.set_xlim(-0.5 * step, (len(names) - 0.5) * step)
    ax.set_xticks(np.arange(len(names)) * step, ticks)


def plot(root, done, df):
    """Plot means of the mice; every error is the SEM between mice."""
    orange, green = PERIOD_COLORS.values()
    mice = [r[0] for r in done]
    size = "flash response, ±10 ms\naround peak (÷ mean rate)"
    change = "firing minus pre-stimulus\n(÷ mean rate)"
    with plt.rc_context(SLIDE_STYLE):
        fig, (a, b, c, d) = figure(4, (15.5, 4.3), left=0.06, wspace=0.42)
        for g, color in enumerate([orange, green]):
            trace(a, done, EXIT[0], g, color)
            mouse_means(d, g, mice, [r[1]["flash", EXIT[0]][0, g] for r in done], color)
        across(b, CENTERS, [r[3]["time"][0][0] for r in done], OBSERVED_COLOR)
        over_time(b)
        a.set_ylabel(change)
        b.set_ylabel(size)
        timing(c, done, EXIT[0])
        d.set(xlim=(-0.5, 1.5), ylabel=size)
        d.set_xticks([0, 1], ["in-port", "post-exit"])
        label(a, "in-port", 0.98, orange, 0.98, "right")
        label(a, "post-exit", 0.89, green, 0.98, "right")
        save(fig, root, "matched_exit")

        fig, (a, b, c) = figure(3, (13, 4.3), left=0.07, wspace=0.42)
        for g, color in enumerate([orange, green]):
            trace(a, done, ISOLATED, g, color)
            mouse_means(
                c, g, mice, [r[1]["flash", ISOLATED][0, g] for r in done], color
            )
        a.set_ylabel(change)
        timing(b, done, ISOLATED)
        c.set(xlim=(-0.5, 1.5), ylabel=size)
        c.set_xticks([0, 1], ["in-port", "post-exit"])
        label(a, "in-port", 0.98, orange, 0.98, "right")
        label(a, "post-exit", 0.89, green, 0.98, "right")
        save(fig, root, "matched_isolated")

        video = [r for r in done if not r[-1].empty]
        ticks = np.arange(3, 8, 2)
        fig, (a, b, c) = figure(3, (13, 4.3), left=0.07, wspace=0.42)
        speed = [r[-1][0.5].reindex(range(len(CENTERS))) for r in video]
        across(a, CENTERS, speed, OBSERVED_COLOR)
        a.lines[0].remove()
        over_time(a, "time from exit (ms)")
        a.set_yticks(ticks, 2**ticks)
        a.set_ylim(2.8, 7.2)
        a.set_ylabel("body speed (pixels/s)")
        for g, color in enumerate([orange, green]):
            trace(b, video, EXIT[2], g, color)
        b.set_ylabel(change)
        label(b, "same body speed", 0.8, "black", 0.98, "right")
        timing(c, video, EXIT[2])
        label(b, "in-port", 0.98, orange, 0.98, "right")
        label(b, "post-exit", 0.89, green, 0.98, "right")
        save(fig, root, "matched_speed")

        fig, (a, b) = figure(2, (9.5, 4.3), left=0.1, wspace=0.36)
        for g, (ls, side) in enumerate([("-", "left turn"), (":", "right turn")]):
            trace(a, done, f"post-exit, {SIDE[0]}", g, green, ls)
            y = [r[3]["time, side"][0][0].reshape(2, -1)[g] for r in done]
            across(b, CENTERS, y, OBSERVED_COLOR, ls)
            style = "dotted" if g else "solid"
            label(a, f"{side}: {style}", 0.98 - 0.09 * g, green, 0.98, "right")
        over_time(b)
        a.set_ylabel("post-exit " + change)
        b.set_ylabel(size)
        save(fig, root, "matched_side")

        fig, (a, b) = figure(2, (11, 4.4), left=0.1, wspace=0.32)
        names = ["all\nflashes", "same time\nin trial", "same body\nspeed"]
        differences(a, df, EXIT, names, ["black"] * 3, shift=-0.4, step=1.6)
        differences(a, df, EXIT, names, [REFERENCE_COLOR] * 3, "empty", 0.25, 1.6)
        a.set_ylabel("±10 ms around peak, post-exit\nminus in-port (÷ mean rate)")
        label(a, "flash", 0.98, x=0.4)
        label(a, "no flash", 0.89, REFERENCE_COLOR, 0.4)
        names = [f"{p}, {s}" for s in SIDE for p in ("in-port", "post-exit")]
        differences(b, df, names, [""] * 4, [orange, green] * 2)
        b.set_xticks([0.5, 2.5], ["same time\nfrom exit", "same time and\nflash rate"])
        b.set_ylabel("response, left minus\nright turn (÷ mean rate)")
        label(b, "in-port", 0.98, orange)
        label(b, "post-exit", 0.89, green)
        save(fig, root, "matched_summary")


def save(fig, root, name):
    fig.savefig(root / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def demo():
    """If only speed sets the response, matching on speed must remove the increase."""
    rng = np.random.default_rng(0)
    n = 40000
    post = rng.integers(0, 2, n)
    speed = rng.normal(5 + post, 1)
    for effect in (0.0, 0.5):
        y = speed + effect * post + rng.normal(0, 1, n)
        w = balance(np.floor(speed / BIN)[:, None], post, np.ones(n))
        raw = y[post == 1].mean() - y[post == 0].mean()
        got = np.subtract(
            *(np.average(y[post == g], weights=w[post == g]) for g in (1, 0))
        )
        assert raw > effect + 0.9 and abs(got - effect) < 0.06, (effect, raw, got)
    print("demo passed")


def main(root):
    jobs = [(s[:6], [root / "sessions" / f"{s}.npz"]) for s in sorted(SESSIONS)]
    with Pool(len(jobs)) as pool:
        done = pool.map(mouse_job, jobs)
    df = report(done)
    df.to_csv(root / "matched.csv", index=False)
    plot(root, done, df)


if __name__ == "__main__":
    demo() if sys.argv[1] == "--demo" else main(Path(sys.argv[1]))
