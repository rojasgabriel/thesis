"""Is the pre-stimulus rate a flat level, or is it high because the mouse just entered?

In-port firing between flashes is below the pre-stimulus rate (-40 to 0 ms before
the first flash of the trial), the shared baseline of all analyses. Two readings:
(1) firing is level up to the first flash and falls after it; (2) firing falls
from the center entry on, and the baseline window is too early in that fall.

Comparison: the population firing before the center entry, in the baseline window
and during the in-port train, inside each trial set.
- Sessions: the four of `SESSIONS`. Trials: `flash_context.trial_data`
  (completed, visual, windows that do not overlap).
- Units: the fitted units with >= `MIN_RATE` spikes/s; each is divided by its mean
  rate over the valid bins, then the units are averaged.
- Alignment: the first flash, and the center entry (that trace stops at the first
  flash). Bins after the center exit are left out.
- Baseline: none for the levels; the figure subtracts the pre-stimulus rate.
- Test of reading 2: firing between the entry and the first flash cannot hold a
  flash response. In trials with a long delay (>= `LONG_MS`), firing from
  `SETTLE_MS` after the entry to the first flash is compared with the 200 ms
  before the entry of the same trials. Also the baseline window is compared
  between the trials with a short and a long delay (split at the median).
- Delay check: the entry-to-flash delay of the trial table is compared with the
  delay that the task set (`pre_stim_delay`).
- Window means: the mean of each trial first, then the mean over trials, so that
  each trial counts once and the long-delay contrast is paired (until 2026-12-21
  the bins of all trials were pooled, so a trial with a longer window counted more).
- Sampling unit: the mouse (mean and SEM between mice). Numbers use raw 1 ms
  counts; the traces are drawn in 10 ms bins.

    python -m thesis.ephys.analyses.glm.prestim_level extract DIR GRB006_20240821_121447
    python -m thesis.ephys.analyses.glm.prestim_level plot DIR
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis.behavior.trials import SESSIONS
from thesis.plotting import OBSERVED_COLOR, REFERENCE_COLOR, SLIDE_STYLE, mouse_marker

MIN_RATE = 2.0
LONG_MS = 80
SETTLE_MS = 40
BIN = 10
TRAIN_MS = (150, 400)


def extract(root, name):
    """Save the population firing of each trial and the trial times of one session."""
    from thesis.ephys.analyses.glm import dmat, fit
    from thesis.ephys.analyses.glm.flash_context import trial_data
    from thesis.ephys.trials import trial_settings

    mouse, date = name.split("_", 1)
    t, align, centers, valid, _ = trial_data(mouse, date)
    total, n = 0.0, 0
    key = {"metadata": {"subject_name": mouse, "session_name": date}}
    for u in fit.analysis_units(key, "all"):
        y = fit.build_unit_counts(align, u["spike_times"])
        rate = y[valid.ravel()].mean() / dmat.BINWIDTH_S
        if rate >= MIN_RATE:
            total = total + y.reshape(valid.shape) / dmat.BINWIDTH_S / rate
            n += 1
    entry = t.center_entry_s.to_numpy(float)
    settings = trial_settings(mouse, date).set_index("trial_num")
    previous = [
        max([e for e in pokes if e < x - 0.002], default=np.nan)
        for pokes, x in zip(t.center_port_exit_times_s, entry)
    ]
    np.savez(
        root / f"{name}.npz",
        firing=(total / n).astype(np.float32),
        n_units=n,
        ms=np.rint(centers * 1000).astype(int),
        delay=(align - entry) * 1000,
        exit=(t.center_exit_s.to_numpy(float) - align) * 1000,
        since_last_exit=(entry - np.array(previous)) * 1000,
        set_delay=settings.pre_stim_delay_s.reindex(t.trial_num).to_numpy(float) * 1000,
    )


def mean_in(firing, ms, start, stop):
    """Mean over trials of the mean firing of each trial from start to stop (ms, by
    trial). Each trial counts once, also when its window is longer; a trial with
    no valid bin in the window is left out."""
    inside = (ms >= np.asarray(start)[..., None]) & (ms < np.asarray(stop)[..., None])
    values = np.where(np.broadcast_to(inside, firing.shape), firing, np.nan)
    seen = np.isfinite(values).any(-1)
    return np.nanmean(values[seen], -1).mean()


def levels(d):
    """Return the numbers and the two traces of one session."""
    f, ms, delay = d["firing"].astype(float), d["ms"], d["delay"]
    assert (np.diff(ms) == 1).all()
    f = np.where(ms < d["exit"][:, None], f, np.nan)
    pre = mean_in(f, ms, -40, 0)
    long, split = delay >= LONG_MS, delay > np.median(delay)
    enter = -delay
    out = {
        "units": int(d["n_units"]),
        "trials": len(f),
        "delay median": np.median(delay),
        "delay 5%": np.percentile(delay, 5),
        "delay 95%": np.percentile(delay, 95),
        "baseline window after entry, % of trials": 100 * (delay >= 40).mean(),
        "center port left < 500 ms before entry, % of trials": 100
        * np.mean(d["since_last_exit"] < 500),
        "delay minus set delay, median": np.median(delay - d["set_delay"]),
        "delay minus set delay, 5%": np.percentile(delay - d["set_delay"], 5),
        "delay minus set delay, 95%": np.percentile(delay - d["set_delay"], 95),
        "-500 to -200 ms": mean_in(f, ms, -500, -200),
        "200 ms before entry": mean_in(f, ms, enter - 200, enter),
        "entry to first flash": mean_in(f, ms, enter, 0 * enter),
        "pre-stimulus": pre,
        "train": mean_in(f, ms, *TRAIN_MS),
        "pre-stimulus, short delay": mean_in(f[~split], ms, -40, 0),
        "pre-stimulus, long delay": mean_in(f[split], ms, -40, 0),
        "long trials": int(long.sum()),
        "long: 200 ms before entry": mean_in(
            f[long], ms, enter[long] - 200, enter[long]
        ),
        "long: settled in port, no flash yet": mean_in(
            f[long], ms, enter[long] + SETTLE_MS, 0 * enter[long]
        ),
        "long: train": mean_in(f[long], ms, *TRAIN_MS),
    }
    first = np.nanmean(f, 0)
    lag = np.arange(-300, 150)
    at = np.rint(enter).astype(int)[:, None] + lag
    by_entry = np.take_along_axis(f, np.clip(at - ms[0], 0, len(ms) - 1), 1)
    by_entry[(at >= 0) | (at < ms[0])] = np.nan
    remain = np.isfinite(by_entry).mean(0)
    with np.errstate(all="ignore"):
        by_entry = np.nanmean(by_entry, 0)
    by_entry[remain < 0.25] = np.nan
    return out, (ms, first, (ms < d["exit"][:, None]).mean(0)), (lag, by_entry)


def binned(x, y, start, stop):
    """Mean of y in 10 ms bins from start to stop."""
    y = y[(x >= start) & (x < stop)].reshape(-1, BIN).mean(1)
    return np.arange(start, stop, BIN) + BIN / 2, y


def plot(root):
    names = [n for n in SESSIONS if (root / f"{n}.npz").exists()]
    mice = [n.split("_")[0] for n in names]
    data = [np.load(root / f"{n}.npz") for n in names]
    done = [levels(d) for d in data]
    df = pd.DataFrame([r[0] for r in done], index=mice).T
    pre = df.loc["pre-stimulus"]
    for row in list(df.index):
        if row in (
            "-500 to -200 ms",
            "200 ms before entry",
            "entry to first flash",
            "train",
        ):
            df.loc[f"{row}, minus pre-stimulus"] = df.loc[row] - pre
    df.loc["pre-stimulus, long minus short delay"] = (
        df.loc["pre-stimulus, long delay"] - df.loc["pre-stimulus, short delay"]
    )
    df.loc["long: settled minus before entry"] = (
        df.loc["long: settled in port, no flash yet"]
        - df.loc["long: 200 ms before entry"]
    )
    df.loc["long: train minus settled"] = (
        df.loc["long: train"] - df.loc["long: settled in port, no flash yet"]
    )
    values = df[mice].astype(float)
    stats = values.to_numpy()
    df["mean"], df["sem"] = stats.mean(1), stats.std(1, ddof=1) / np.sqrt(len(mice))
    df.to_csv(root / "prestim_level.csv")
    print(df.astype(float).round(3).to_string())
    print("in port at 400 and 500 ms:", [
        [round(float(r[1][2][r[1][0] == x][0]), 2) for x in (400, 500)] for r in done
    ])  # fmt: skip

    color = OBSERVED_COLOR
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=(12.5, 4.8), sharey=True, width_ratios=[1.7, 1]
        )
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.15, top=0.9, wspace=0.12)
        for ax, i, window in ((axes[0], 1, (-490, 500)), (axes[1], 2, (-300, 80))):
            rows = []
            for mouse, p, r in zip(mice, pre, done):
                x, y = binned(r[i][0], r[i][1] - p, *window)
                rows.append(y)
                ax.plot(x, y, color=color, lw=0.8, alpha=0.25)
                ax.plot(x[3::12], y[3::12], mouse_marker(mouse), color=color,
                        alpha=0.35, ms=5, mew=0)  # fmt: skip
            mean, sem = np.mean(rows, 0), np.std(rows, 0, ddof=1) / np.sqrt(len(rows))
            ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)
            ax.plot(x, mean, color=color, lw=2.4)
            ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.set_xlim(window)
        # The port entry times, means of the mice: 5 to 95 % of the trials and the median.
        delay = [d["delay"] for d in data]
        low, high = np.mean([np.percentile(-x, [5, 95]) for x in delay], 0)
        top = axes[0].get_ylim()[1]
        axes[0].plot(
            [low, high], [top, top], color="0.35", lw=2.5, solid_capstyle="butt"
        )
        middle = -np.mean([np.median(x) for x in delay])
        axes[0].plot(middle, top, "|", color="0.35", ms=16, mew=2.5)
        axes[0].text(low - 10, top, "port entry", color="0.35", ha="right", va="center")
        axes[0].text(
            495, 0.02, "pre-stimulus rate", color="0.45", ha="right", va="bottom"
        )
        axes[0].set(xlabel="time from first flash (ms)",
                    ylabel="firing minus pre-stimulus (÷ mean)")  # fmt: skip
        axes[1].set_xlabel("time from center entry (ms)")
        for ax, letter in zip(axes, "ab"):
            ax.text(
                -0.08, 1.05, letter, transform=ax.transAxes, weight="bold", fontsize=17
            )
        for suffix in ("svg", "png"):
            fig.savefig(root / f"prestim_level.{suffix}", dpi=200)


def demo():
    """Check the windows: a step at the first flash, and a step at the entry."""
    ms = np.arange(-500, 1000)
    delay = np.tile([30.0, 60.0, 90.0, 120.0], 10)
    d = dict(ms=ms, delay=delay, exit=np.full(40, 700.0), n_units=1,
             set_delay=delay, since_last_exit=delay * np.nan)  # fmt: skip
    flash = levels(d | {"firing": np.tile(np.where(ms < 0, 1.0, 0.5), (40, 1))})[0]
    assert flash["-500 to -200 ms"] == flash["pre-stimulus"] == 1
    assert flash["long: settled in port, no flash yet"] == 1 and flash["train"] == 0.5
    step = np.where(ms < -delay[:, None], 1.0, 0.5)
    entry, _, (lag, y) = levels(d | {"firing": step})
    assert entry["200 ms before entry"] == 1
    assert entry["long: settled in port, no flash yet"] == 0.5
    assert y[lag == -1] == 1 and y[lag == 0] == 0.5


if __name__ == "__main__":
    demo()
    folder = Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "extract":
        extract(folder, sys.argv[3])
    else:
        plot(folder)
