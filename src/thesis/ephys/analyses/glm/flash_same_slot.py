"""Is the flash response earlier post-exit, against empty slots at the same time?

Averages only: no regression and no model.

The main version of the timing result (Gabriel, 2026-12-18) is "clean, same
slot". `flash_exit_matched` matches in-port to post-exit flashes. Here the
flashes of one period are matched to the empty flash slots of the same period at
the same time in the trial, so that the firing that changes with the time in the
trial is taken off.

Comparison: post-exit against in-port, for flash minus empty slot.

- Windows, units, baseline, alignment and sessions: those of
  `flash_exit_matched` (-40 to 120 ms around a flash or an empty slot, raw 1 ms
  bins; the stable units with >=2 spikes/s of the analyzed session of each mouse,
  ÷ the mean rate of the unit; the pre-stimulus rate is taken off, and it cancels
  in flash minus empty slot). In-port is -480 to -40 ms from the exit, post-exit
  0 to 160 ms, with at least 160 ms since the flash before.
- Clean windows: also no flash for 120 ms or more after time 0, and in-port only
  until -120 ms, so that no other flash and no exit falls in the window.
- Same slot: in each period, flash and empty windows are compared only at the same
  40 ms slot from the first flash of the trial and the same gap class since the
  flash before (160, 200-240, >=280 ms; since 2026-12-21, so that the tail of the
  flash before is the same in both). In a slot both groups get the same
  total weight, n1 n2 / (n1 + n2). Slots with one group only are out.
- Versions: "clean, same slot" (main). Checks: "all windows" and "clean", with the
  weights of `flash_exit_matched` (in-port matched to post-exit by the gap before,
  flashes and empty slots balanced together),
  and "same slot and time from exit" (40 ms steps from the exit too).
- Measures: the 25% time, when the first quarter of the added spikes up to 80 ms
  has come (`peaks.evoked_time`), and the size, the mean within 10 ms of the peak
  (`peaks.window_peak`), of the flash, of the empty slot and of flash minus empty
  slot. The peak is found on the same trials that give the size, so noise makes the
  size larger; `flash_exit_matched` has the split-half check. No measure uses
  smoothed data; only the plotted traces are smoothed (sigma 2 ms).

Sampling unit: the mouse. The figure shows the mean of the mice and the SEM
between mice. The printed 95% interval of one mouse resamples its trials (`DRAWS`)
and matches again; only the two same-slot versions have it. A draw in which the
25% time is not defined (no added spikes up to 80 ms) is left out of the interval;
its share is printed. A mouse whose own time is not defined is left out of the mean
of the mice; the number of mice is printed with each mean. Check: flash minus
empty slot from -40 to 0 ms should be about 0 in each period.

Data: the directory of `flash_exit_matched`, given as argument. Writes
same_slot.svg and same_slot.csv there:

    uv run python -m thesis.ephys.analyses.glm.flash_same_slot DIRECTORY
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import flash_exit_matched as matched
from thesis.ephys.analyses.glm.peaks import evoked_time, window_peak
from thesis.plotting import PERIOD_COLORS, REFERENCE_COLOR, SLIDE_STYLE, mouse_marker

PERIODS = ["in-port", "post-exit"]
MAIN = "clean, same slot"
SLOTS = {MAIN: ["slot", "gap"], "same slot and time from exit": ["slot", "gap", "step"]}
LIKE_MATCHED = {"all windows": matched.EXIT[0], "clean": matched.ISOLATED}
VERSIONS = [*LIKE_MATCHED, *SLOTS]


def mean_trace(weight, z):
    return (
        weight @ z / weight.sum() if weight.sum() > 0 else np.full(z.shape[1], np.nan)
    )


def same_slot(e, z, columns, copies):
    """Return the mean trace (draw, flash or empty, period, ms), matched by `columns`."""
    ids = np.unique(e.trial, return_inverse=True)[1]
    clean = e.used & (e.gap > 0) & (e.following > 100)
    clean &= (e.exit_ms < -120) | (e.post == 1)
    out = np.empty((len(copies), 2, 2, z.shape[1]))
    for p in (0, 1):
        rows = np.flatnonzero(clean & (e.post == p))
        cell, flash = e.loc[rows, columns].to_numpy(float), e.flash.to_numpy()[rows]
        for d, c in enumerate(copies):
            w = matched.balance(cell, flash.astype(int), c[ids[rows]])
            out[d, :, p] = [
                mean_trace(w * (flash == f), z[rows]) for f in (True, False)
            ]
            if d == 0:
                used = [
                    f"{(w[flash == f] > 0).sum()} of {(flash == f).sum()}"
                    for f in (True, False)
                ]
                print(
                    f"  {' + '.join(columns)}, {PERIODS[p]}: windows used, flash {used[0]}, empty {used[1]}"
                )
    return out


def like_matched(e, z, name):
    """Return the same traces with the windows of `flash_exit_matched`, flashes and
    empty slots balanced together."""
    flash = matched.comparisons(e)[name]
    mask, by, extra = flash
    rows = np.flatnonzero(mask | matched.comparisons(e.assign(flash=~e.flash))[name][0])
    group = e.loc[rows, by].to_numpy()
    cell = e.loc[rows, ["session", "gap", *extra]].to_numpy(float)
    f = e.flash.to_numpy()[rows]
    w = matched.balance(cell, group + 2 * f, np.ones(len(rows)), groups=4)
    out = np.empty((1, 2, 2, z.shape[1]))
    for i, on in enumerate((True, False)):  # flash, empty slot
        out[0, i] = [mean_trace(w * (group == g) * (f == on), z[rows]) for g in (0, 1)]
    return out


def mouse_traces(root, session):
    files = [root / "sessions" / f"{session}.npz"]
    e, z = matched.load(files)
    z = matched.shared(e, z, files)
    n = e.trial.nunique()
    rng = np.random.default_rng(int(session[3:6]))
    draws = [np.bincount(rng.choice(n, n), minlength=n) for _ in range(matched.DRAWS)]
    copies = np.array([np.ones(n), *draws])
    return {name: like_matched(e, z, of) for name, of in LIKE_MATCHED.items()} | {
        name: same_slot(e, z, columns, copies) for name, columns in SLOTS.items()
    }


def measures(y):
    """Return {measure: (draw, period)} of the traces (draw, flash or empty, period, ms)."""
    added = y[:, 0] - y[:, 1]
    return {
        "25% time (ms)": evoked_time(added, 0.25, baseline=0),
        "size, flash": window_peak(y[:, 0], matched.MS),
        "size, empty slot": window_peak(y[:, 1], matched.MS),
        "size, flash minus empty slot": window_peak(added, matched.MS),
        "-40 to 0 ms, flash minus empty slot": added[..., :40].mean(-1),
    }


def report(done):
    """Print and return each measure: in-port, post-exit and the difference."""
    rows = []
    for mouse, traces in done.items():
        for version, y in traces.items():
            for measure, v in measures(y).items():
                change = v[:, 1] - v[:, 0]
                low, high, undefined = (
                    (
                        *np.nanpercentile(change[1:], [2.5, 97.5]),
                        np.isnan(change[1:]).mean(),
                    )
                    if len(change) > 1
                    else (np.nan, np.nan, np.nan)
                )
                rows.append(
                    [version, measure, mouse, *v[0], change[0], low, high, undefined]
                )
    df = pd.DataFrame(
        rows,
        columns="version measure mouse in_port post_exit change low high undefined".split(),
    )
    for key, g in df.groupby(["version", "measure"], sort=False):
        text = "  ".join(
            f"{name} {g[name].mean():.2f} ± {g[name].sem():.2f} ({g[name].count()} mice)"
            for name in ("in_port", "post_exit", "change")
        )
        each = "  ".join(
            f"{r.mouse} {r.change:.2f} [{r.low:.2f}, {r.high:.2f}]"
            + f" ({r.undefined:.0%} of draws undefined)" * (r.undefined > 0)
            for r in g.itertuples()
        )
        print(" | ".join(key), "|", text, "|", each)
    return df


def plot(root, done, df):
    mice, colors = list(done), list(PERIOD_COLORS.values())
    y = np.array([done[m][MAIN][0] for m in mice])  # mouse, flash or empty, period, ms
    drawn = gaussian_filter1d(y, 2, axis=-1)
    time = df[df.measure == "25% time (ms)"].set_index("version")
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = matched.figure(4, (15.5, 4.6), left=0.065, wspace=0.42)
        for g, color in enumerate(colors):
            matched.across(axes[g], matched.MS, drawn[:, 0, g], color)
            matched.across(axes[g], matched.MS, drawn[:, 1, g], color, ":")
            matched.across(axes[2], matched.MS, drawn[:, 0, g] - drawn[:, 1, g], color)
            names = [PERIODS[g], "flash: solid", "empty: dotted"]
            for i, name in enumerate(names):
                matched.label(axes[g], name, 0.98 - 0.09 * i, color, 0.98, "right")
            matched.label(axes[2], PERIODS[g], 0.98 - 0.09 * g, color, 0.98, "right")
            axes[g].set_ylim(-0.9, 2.2)
            at = time.loc[MAIN, ["in_port", "post_exit"][g]]
            for m, v in zip(mice, at):
                axes[2].plot(
                    v,
                    -0.95 + 0.13 * g,
                    mouse_marker(m),
                    color=color,
                    alpha=0.5,
                    ms=7,
                    mew=0,
                )
            axes[2].plot(
                [at.mean()] * 2, np.array([-1.01, -0.89]) + 0.13 * g, color=color, lw=3
            )
        axes[2].text(52, -0.89, "25% time", va="center", fontsize=12)
        axes[2].set_ylim(-1.1, 2.0)
        for ax in axes[:3]:
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.set(xlim=(-40, 110), xticks=[0, 50, 100], xlabel="time (ms)")
        axes[0].set_ylabel("firing minus pre-stimulus\n(÷ mean rate)")
        axes[2].set_ylabel("flash minus empty slot\n(÷ mean rate)")
        for x, version in enumerate(VERSIONS):
            matched.mouse_means(axes[3], x, mice, time.loc[version, "change"], "black")
        names = ["all", "clean", "clean,\nsame\nslot", "also same\ntime from\nexit"]
        axes[3].set_xticks(range(len(VERSIONS)), names, fontsize=11)
        axes[3].set_ylabel("25% time, post-exit\nminus in-port (ms)")
        matched.save(fig, root, "same_slot")


def main(root):
    with Pool(len(SESSIONS)) as pool:
        sessions = sorted(SESSIONS)
        traces = pool.starmap(mouse_traces, [(root, s) for s in sessions])
    done = {s[:6]: t for s, t in zip(sessions, traces)}
    df = report(done)
    df.to_csv(root / "same_slot.csv", index=False)
    plot(root, done, df)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
