"""Does the early flash response appear at the center exit or build up before it?

Comparison: the flash response in 40 ms steps of the flash time from the
center exit, from -480 to 360 ms, in the port and after the exit.

Data: `sessions/<session>.npz` in the directory given as argument, extracted on
Hodgkin by the `extract.py` saved there: the main session of each of the 4 mice
(`SESSIONS`), units >=2 spikes/s, nonfirst flashes with a gap of >=160 ms
(`MIN_SLOTS`; the printed check uses >=120 ms) and empty flash slots with the same
rule, complete -40 to 120 ms windows before the response
entry. Windows may cross the exit. Firing of a unit is divided by its mean rate
and averaged over units. Baseline: the pre-stimulus rate of each unit (-40 to 0
ms before the first flash of the trial, `peaks.prestim_rate`), the same for every
event; the session x gap terms absorb it, so the response is flash minus empty
slot at the same 40 ms step (no correction for the offset of up to 40 ms between
them). The printed check takes the 40 ms before each event instead.

Estimate: one weighted least-squares fit for each mouse at every ms from the
flash. Session x gap class and the time from the exit (40 ms steps) describe
the firing without a flash, from the empty slots, so firing locked to the exit
does not count as a response. Flash x time from the exit is the response. Flash
x session and flash x gap class are centered, so every step stands for the same
mix of sessions and gaps. "Same time in trial" adds the time from the first
flash, alone and x flash (100 ms steps): late in-port flashes are also late in
the trial, and may follow the go cue.

Measure: early response = the standard window peak (`peaks.window_peak`): the
raw mean from -10 to +10 ms around the center of the largest raw 10-ms bin of the
post-exit response (`peak_at`, search in `peaks.PEAK_MS`, bins
aligned to the flash; nothing is smoothed). Every step is measured in this one
window, so a later peak in the port counts as a smaller early response. The bin is
found in one random half of the units (flashes 40 ms or more after the exit)
and the response is measured in the other half, on the same trials. Two printed
checks (`PICKS`) use all units: the bin and the response from the same trials, and
the bin from one half of the trials and the response from the other half.
Flashes before -40 ms have their early response before the exit.
Contrasts: build-up = (-120 to -40 ms) - (-480 to -280 ms);
jump = (0 to 80 ms) - (-120 to -40 ms).
Sampling unit: the mouse. Intervals of one mouse resample the trials of each
session (`DRAWS`). Every event is weighted by the number of units.
Figure: the mean of the mice; the early response shows each mouse as a light
marker and the mean of the mice +- SEM between mice, at flash times that every
mouse has. The heatmap is smoothed (Gaussian, sigma 3 ms) for display only.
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
from thesis.ephys.analyses.glm.peaks import (
    PEAK_HALF_MS,
    PEAK_MS,
    prestim_rate,
    window_peak,
)
from thesis.plotting import (
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_points,
)

STEPS = np.arange(-480, 361, 40)
CENTERS = STEPS[:-1] + 20
SPLITS = 20
MIN_SLOTS = 4  # gap before the flash >=160 ms (slots of 40 ms)
DRAWS = 1000
# Checks of the picking bias of the peak bin; the main result uses halves of the units.
PICKS = {
    "same": "all units, bin and response from the same trials",
    "trials": "all units, bin and response from different halves of the trials",
}
MODELS = ["observed", "same time in trial"]
GROUPS = {
    "early in-port": CENTERS < -280,
    "late in-port": (CENTERS > -120) & (CENTERS < -40),
    "after exit": (CENTERS > 0) & (CENTERS < 80),
}
CONTRASTS = {
    "build-up": ("late in-port", "early in-port"),
    "jump": ("after exit", "late in-port"),
}


def dummies(x):
    return (x[:, None] == np.unique(x)).astype(float)


def design(session, gap, flash, exit_ms, elapsed_ms, weight, adjust):
    """Return the design; its first columns are flash x time from the exit."""
    step = np.digitize(exit_ms, STEPS) - 1
    flash = flash.astype(float)
    on = flash * weight
    steps = (step[:, None] == np.arange(len(CENTERS))).astype(float)
    parts = [steps * flash[:, None], dummies(session * 10 + gap), steps[:, 1:]]
    mixes = [dummies(session), dummies(gap)]
    if adjust:
        late = dummies((np.clip(elapsed_ms, 0, 999) // 100).astype(int))
        parts.append(late[:, 1:])
        mixes.append(late)
    for d in mixes:
        parts.append((d - on @ d / on.sum())[:, 1:] * flash[:, None])
    return np.hstack(parts)


def solve(x, w, y):
    """Return the flash x step rows of the weighted fit (steps x time)."""
    xw = x * w[:, None]
    return np.linalg.lstsq(xw.T @ x, xw.T @ y, rcond=1e-9)[0][: len(CENTERS)]


def peak_at(trace):
    """Return the first sample of the largest raw 10-ms bin in `PEAK_MS`.

    `trace` (..., ms) is raw firing in 1-ms bins from -40 ms, never smoothed. The
    bins are aligned to the flash; the bin center is the result - 35 ms.
    """
    first = 40 + PEAK_MS[0]
    bins = trace[..., first:].reshape(*trace.shape[:-1], -1, 10).mean(-1)
    return first + 10 * bins.argmax(-1)


def around(measure, at):
    """Return the mean of `measure` (..., ms) within `PEAK_HALF_MS` of the center of
    the 10-ms bin that starts at sample `at` (`peaks.window_peak` on 1-ms bins)."""
    return measure[..., at + 5 - PEAK_HALF_MS : at + 5 + PEAK_HALF_MS].mean(-1)


def pairs(pick, halves, whole, weights, events, rng):
    """Return pairs of (trace, weight); one sets the peak bin, the other is measured.

    `pick`: "units" = halves of the units, "same" = twice all units and trials,
    "trials" = all units, `SPLITS` random halves of the trials.
    """
    if pick == "units":
        return [[(h, weights) for h in pair] for pair in halves]
    if pick == "same":
        return [[(whole, weights)] * 2]
    _, ids = np.unique(events[:, 0] * 1e5 + events[:, 1], return_inverse=True)
    sets = [rng.permutation(ids.max() + 1) % 2 for _ in range(SPLITS)]
    return [[(whole, weights * (s[ids] == h)) for h in (0, 1)] for s in sets]


def empty_steps(events, weight, side=None):
    """Return the steps (or side x step) without a flash of nonzero weight.

    The fit gives exactly 0 there (no data), so callers set these steps to NaN.
    """
    on = (events[:, 4] == 1) & (weight > 0)
    step = np.digitize(events[:, 6], STEPS) - 1
    if side is None:
        return np.bincount(step[on], minlength=len(CENTERS)) == 0
    return np.array([empty_steps(events[k], weight[k]) for k in (side < 0, side > 0)])


# The self-check bump and the share of its peak that `around` keeps.
BUMP = np.exp(-((np.arange(-40, 120) - 35) ** 2) / 50)
KEEP = around(BUMP, peak_at(BUMP))


def early(select, measure):
    """Return the early response at each step and the bin center (ms); `select` sets the bin."""
    at = peak_at(select[CENTERS > 40].mean(0))
    return around(measure, at), at - 35


def kept(e, min_slots=MIN_SLOTS):
    """Return the events of a session file that `load` keeps."""
    return (e[:, 5] >= STEPS[0]) & (e[:, 5] < STEPS[-1]) & (e[:, 2] >= min_slots)


def load(files, rng, min_slots=MIN_SLOTS, local=False):
    """Return the events of one mouse and the traces of two halves of the units.

    Baseline: the pre-stimulus rate of each unit (`peaks.prestim_rate`, from
    `prestim/<session>.npz` beside `sessions`); `local`: the 40 ms before each
    event instead (the check).
    """
    events, whole, halves, weights = [], [], [], []
    for i, f in enumerate(files):
        d = np.load(f)
        e = d["events"]
        keep = kept(e, min_slots)
        z = d["spikes"][:, keep].astype(np.float32) * 1000 / d["rate"][:, None, None]
        if local:
            z -= z[..., :40].mean(-1, keepdims=True)
        else:
            prestim = prestim_rate(f.parents[1] / "prestim" / f.name)
            assert len(prestim) == len(z), f"{f.name}: prestim units differ"
            z -= prestim[:, None, None]
        order = [np.array_split(rng.permutation(len(z)), 2) for _ in range(SPLITS)]
        halves.append(np.array([[z[h].mean(0) for h in o] for o in order], np.float32))
        whole.append(z.mean(0))
        weights.append(np.full(keep.sum(), float(len(z))))
        events.append(np.column_stack([np.full(keep.sum(), i), e[keep]]))
    return (
        np.concatenate(events),
        np.concatenate(whole),
        np.concatenate(halves, 2),
        np.concatenate(weights),
    )


def analyze(events, whole, halves, weights, draws, rng, pick="units"):
    session, trial, _, slots, flash, _, exit_ms, elapsed = events.T
    gap = np.digitize(slots, [4, 5, 7])
    _, ids = np.unique(session * 1e5 + trial, return_inverse=True)
    by_session = [np.unique(ids[session == s]) for s in np.unique(session)]
    result = {}
    for m, name in enumerate(MODELS):
        x = design(session, gap, flash, exit_ms, elapsed, weights, bool(m))
        got = []
        for pair in pairs(pick, halves, whole, weights, events, rng):
            p = [solve(x, w, h) for h, w in pair]
            for a in (0, 1):
                value, at = early(p[a], p[1 - a])
                value[empty_steps(events, pair[1 - a][1])] = np.nan
                got.append((value, at))
        values = [np.nanmean([g[0] for g in got], 0)]
        for d in range(draws):
            copies = np.zeros(ids.max() + 1)
            for k in by_session:
                np.add.at(copies, rng.choice(k, len(k)), 1)
            w = weights * copies[ids]
            p = [solve(x, w, h) for h in halves[d % len(halves)]]
            value = np.mean([early(p[a], p[1 - a])[0] for a in (0, 1)], 0)
            value[empty_steps(events, w)] = np.nan
            values.append(value)
        trace = solve(x, weights, whole)
        trace[empty_steps(events, weights)] = np.nan
        result[name] = (np.array(values), trace, np.array([g[1] for g in got]))
    return result


def mouse_job(args):
    mouse, files, min_slots, local, pick = args
    rng = np.random.default_rng(int(mouse[3:]))
    data = load(files, rng, min_slots, local)
    flash = data[0][:, 4] == 1
    counts = [np.histogram(data[0][k, 6], STEPS)[0] for k in (flash, ~flash)]
    draws = DRAWS if pick == "units" else 0
    return mouse, analyze(*data, draws, rng, pick), counts


def contrasts(values):
    means = {k: np.nanmean(values[:, g], 1) for k, g in GROUPS.items()}
    return means, {k: means[a] - means[b] for k, (a, b) in CONTRASTS.items()}


def interval(draws):
    """Return the 95 % percentile interval (NaN without draws)."""
    if len(draws) == 0:
        return np.full((2, *np.shape(draws)[1:]), np.nan)
    return np.nanpercentile(draws, [2.5, 97.5], axis=0)


def report(done):
    rows = []
    for mouse, result, counts in done:
        print(mouse, "flashes", counts[0], "empty", counts[1])
        for name, (values, _, at) in result.items():
            means, delta = contrasts(values)
            print(
                f"  {name}: post-exit peak bin center {at.mean():.0f} ms,"
                f" {(at < 20).sum()} of {len(at)} before 20 ms,",
                {k: v[0].round(2) for k, v in means.items()},
            )
            for kind, v in [*means.items(), *delta.items()]:
                rows.append([mouse, name, kind, v[0], *interval(v[1:])])
            for c, v in zip(CENTERS, values.T):
                rows.append([mouse, name, str(c), v[0], *interval(v[1:])])
    df = pd.DataFrame(rows, columns="mouse model what value lo hi".split())
    for (name, kind), g in df[df.what.isin(CONTRASTS)].groupby(["model", "what"]):
        d = g.value
        print(
            f"\n{name} | {kind}: mean [95% t], 4 mice",
            np.round([d.mean(), *t.interval(0.95, len(d) - 1, d.mean(), d.sem())], 3),
        )
        print(g.drop(columns=["model", "what"]).round(3).to_string(index=False))
    return df


ADJUSTED_COLOR = "0.5"  # the same data, compared at the same time in the trial


def all_mice(values):
    """Values (mice, points) with a point dropped unless every mouse has it."""
    values = np.array(values, dtype=float)
    values[:, np.isnan(values).any(0)] = np.nan
    return values


def mean_sem(values):
    return values.mean(0), values.std(0, ddof=1) / np.sqrt(len(values))


def plot(root, done, df):
    mice = [mouse for mouse, *_ in done]
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1, 1.3])
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.15, top=0.9, wspace=0.5)
        label_panels(axes, x=-0.22, y=1.04, size=17)
        ax = axes[0]
        trace = np.nanmean(
            [gaussian_filter1d(r["observed"][1], 3, axis=1) for _, r, _ in done], 0
        )
        limit = np.nanmax(np.abs(trace))
        image = ax.pcolormesh(
            np.arange(-40, 121) - 0.5,
            STEPS,
            trace,
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
        )
        ax.axhline(0, color="black", lw=1.2)
        ax.plot([0, 120], [0, -120], color="black", ls="--", lw=1.2)
        ax.text(98, -112, "exit", ha="right", va="bottom", fontsize=12)
        ax.set(
            xlim=(-20, 100),
            xticks=[0, 50, 100],
            xlabel="time from flash (ms)",
            ylim=(STEPS[-1], STEPS[0]),
            yticks=[-400, -200, 0, 200],
            ylabel="flash time from exit (ms)",
        )
        bar = fig.colorbar(image, ax=ax, fraction=0.06, pad=0.03)
        bar.set_label("evoked firing (÷ mean rate)")
        ax = axes[1]
        centers = CENTERS.astype(str)
        for model, color in [(MODELS[1], ADJUSTED_COLOR), (MODELS[0], OBSERVED_COLOR)]:
            g = df[(df.model == model) & df.what.isin(centers)]
            values = all_mice(
                g.pivot(index="mouse", columns="what", values="value").loc[
                    mice, centers
                ]
            )
            if model == MODELS[1]:
                mean, error = mean_sem(values)
                ax.fill_between(
                    CENTERS, mean - error, mean + error, color=color, alpha=0.25, lw=0
                )
                ax.plot(CENTERS, mean, color=color, lw=1.8)
            else:
                ax.plot(CENTERS, np.nanmean(values, 0), color=color, lw=1.4)
                mouse_points(ax, CENTERS, values, mice, color)
        ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        ax.set(
            xlim=(-490, 370),
            xticks=[-400, -200, 0, 200],
            xlabel="flash time from exit (ms)",
            ylabel="early response\n(÷ mean rate)",
        )
        for k, (label, color) in enumerate(
            [("observed", OBSERVED_COLOR), ("same time in trial", ADJUSTED_COLOR)]
        ):
            ax.text(
                0.02,
                0.98 - 0.09 * k,
                label,
                color=color,
                va="top",
                transform=ax.transAxes,
                fontsize=13,
            )
        fig.savefig(root / "approach.svg", bbox_inches="tight")
        fig.savefig(root / "approach.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def synthetic(seed):
    """Return the contrasts for known truths, with strong exit-locked firing."""
    rng = np.random.default_rng(seed)
    n, time = 4000, np.arange(-40, 120)
    trial = np.repeat(np.arange(n // 4), 4)
    leave = rng.uniform(500, 900, n // 4)[trial]
    elapsed = rng.integers(3, 25, n) * 40.0
    exit_ms = elapsed - leave
    flash = (rng.random(n) < 0.35).astype(float)
    events = np.column_stack(
        [trial % 3, trial, exit_ms >= 0, np.full(n, 3), flash, flash, exit_ms, elapsed]
    )
    keep = (exit_ms >= STEPS[0]) & (exit_ms < STEPS[-1])
    base = 1 + 1.2 * np.exp(-((exit_ms[:, None] + time - 40) ** 2) / 3000)
    bump = BUMP
    sizes = {
        "step": 0.2 + 0.8 * (exit_ms >= 0),
        "ramp": 0.2 + 0.8 * np.clip((exit_ms + 300) / 300, 0, 1),
        "trial time": 0.2 + elapsed / 1000,
    }
    out = []
    for size in sizes.values():
        y = base + (flash * size)[:, None] * bump
        halves = np.array([[y + 0.5 * rng.standard_normal(y.shape) for _ in "ab"]])
        halves -= halves[..., :40].mean(-1, keepdims=True)
        args = events[keep], halves[0, 0][keep], halves[:, :, keep], np.ones(keep.sum())
        result = analyze(*args, 0, rng)
        out.append(
            [[contrasts(result[m][0])[1][c][0] for c in CONTRASTS] for m in MODELS]
        )
    return out


def demo(pool):
    x, centers = np.random.default_rng(0).random((50, 160)), np.arange(-40, 120) + 0.5
    ours = [around(trace, peak_at(trace)) for trace in x]
    assert np.allclose(ours, window_peak(x, centers))
    got = np.mean(pool.map(synthetic, range(16)), 0).round(2)
    print("demo: rows observed, same time in trial; columns build-up, jump")
    for name, v in zip(["step", "ramp", "trial time"], got):
        print(" ", name, v.tolist())
    # No false build-up before a step; the window keeps `KEEP` of the bump peak.
    assert (np.abs(got[0] - [0, 0.8 * KEEP]) < 0.05).all()
    assert (got[1][:, 0] > 0.47 * KEEP).all()
    assert got[2][0, 0] > 0.12 * KEEP and np.abs(got[2][1]).max() < 0.06


def run(root):
    files = [root / "sessions" / f"{s}.npz" for s in SESSIONS]
    mice = sorted({f.stem[:6] for f in files})
    with Pool(4) as pool:
        demo(pool)
        jobs = [(m, [f for f in files if f.stem.startswith(m)]) for m in mice]
        done = pool.map(mouse_job, [(*j, MIN_SLOTS, False, "units") for j in jobs])
        df = report(done)
        df.to_csv(root / "approach.csv", index=False)
        plot(root, done, df)
        print("\ncheck: gaps >=120 ms (the earlier rule)")
        report(pool.map(mouse_job, [(*j, 3, False, "units") for j in jobs]))
        print("\ncheck: baseline = the 40 ms before each flash")
        report(pool.map(mouse_job, [(*j, MIN_SLOTS, True, "units") for j in jobs]))
        for pick, label in PICKS.items():
            print(f"\ncheck: {label}")
            report(pool.map(mouse_job, [(*j, MIN_SLOTS, False, pick) for j in jobs]))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
