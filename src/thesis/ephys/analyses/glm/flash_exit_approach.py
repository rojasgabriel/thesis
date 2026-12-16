"""Does the early flash response appear at the center exit or build up before it?

Comparison: the flash response in 40 ms steps of the flash time from the
center exit, from -480 to 360 ms, in the port and after the exit.

Data: `sessions/*.npz` in the directory given as argument, extracted on
Hodgkin by the `extract.py` saved there: 30 visual discrimination sessions,
units >=2 spikes/s, nonfirst flashes with a gap of >=120 ms and empty flash
slots with the same rule, complete -40 to 120 ms windows before the response
entry. Windows may cross the exit. Firing of a unit is divided by its mean rate
and averaged over units; the mean from -40 to 0 ms is the baseline.

Estimate: one weighted least-squares fit for each mouse at every ms from the
flash. Session x gap class and the time from the exit (40 ms steps) describe
the firing without a flash, from the empty slots, so firing locked to the exit
does not count as a response. Flash x time from the exit is the response. Flash
x session and flash x gap class are centered, so every step stands for the same
mix of sessions and gaps. "Same time in trial" adds the time from the first
flash, alone and x flash (100 ms steps): late in-port flashes are also late in
the trial, and may follow the go cue.

Measure: early response = mean within 5 ms of the post-exit peak. The peak time
is found in one random half of the units (flashes 40 ms or more after the exit)
and the response is measured in the other half.
Flashes before -40 ms have their early response before the exit.
Contrasts: build-up = (-120 to -40 ms) - (-480 to -280 ms);
jump = (0 to 80 ms) - (-120 to -40 ms).
Sampling unit: the mouse. Intervals of one mouse resample the trials of each
session (`DRAWS`). Every event is weighted by the number of units.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from thesis.plotting import FIGURE_STYLE, PERIOD_COLORS, REFERENCE_COLOR, mouse_marker

STEPS = np.arange(-480, 361, 40)
CENTERS = STEPS[:-1] + 20
SPLITS = 20
DRAWS = 1000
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


def early(select, measure):
    """Return the early response at each step; `select` sets the peak time."""
    late = gaussian_filter1d(select[CENTERS > 40].mean(0), 3)
    at = 55 + late[55:100].argmax()
    return measure[:, at - 5 : at + 6].mean(1), at - 40


def load(files, rng):
    """Return the events of one mouse and the traces of two halves of the units."""
    events, whole, halves, weights = [], [], [], []
    for i, f in enumerate(files):
        d = np.load(f)
        e = d["events"]
        keep = (e[:, 5] >= STEPS[0]) & (e[:, 5] < STEPS[-1])
        z = d["spikes"][:, keep].astype(np.float32) * 1000 / d["rate"][:, None, None]
        z -= z[..., :40].mean(-1, keepdims=True)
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


def analyze(events, whole, halves, weights, draws, rng):
    session, trial, _, slots, flash, _, exit_ms, elapsed = events.T
    gap = np.digitize(slots, [4, 5, 7])
    _, ids = np.unique(session * 1e5 + trial, return_inverse=True)
    by_session = [np.unique(ids[session == s]) for s in np.unique(session)]
    result = {}
    for m, name in enumerate(MODELS):
        x = design(session, gap, flash, exit_ms, elapsed, weights, bool(m))
        fits = [[solve(x, weights, h) for h in pair] for pair in halves]
        pairs = [early(p[a], p[1 - a]) for p in fits for a in (0, 1)]
        values = [np.mean([p[0] for p in pairs], 0)]
        for d in range(draws):
            copies = np.zeros(ids.max() + 1)
            for k in by_session:
                np.add.at(copies, rng.choice(k, len(k)), 1)
            w = weights * copies[ids]
            p = [solve(x, w, h) for h in halves[d % len(halves)]]
            values.append(np.mean([early(p[a], p[1 - a])[0] for a in (0, 1)], 0))
        result[name] = (
            np.array(values),
            solve(x, weights, whole),
            np.mean([p[1] for p in pairs]),
        )
    return result


def mouse_job(args):
    mouse, files = args
    rng = np.random.default_rng(int(mouse[3:]))
    data = load(files, rng)
    flash = data[0][:, 4] == 1
    counts = [np.histogram(data[0][k, 6], STEPS)[0] for k in (flash, ~flash)]
    return mouse, analyze(*data, DRAWS, rng), counts


def contrasts(values):
    means = {k: values[:, g].mean(1) for k, g in GROUPS.items()}
    return means, {k: means[a] - means[b] for k, (a, b) in CONTRASTS.items()}


def report(done):
    rows = []
    for mouse, result, counts in done:
        print(mouse, "flashes", counts[0], "empty", counts[1])
        for name, (values, _, at) in result.items():
            means, delta = contrasts(values)
            print(
                f"  {name}: post-exit peak {at:.0f} ms,",
                {k: v[0].round(2) for k, v in means.items()},
            )
            for kind, v in [*means.items(), *delta.items()]:
                rows.append(
                    [mouse, name, kind, v[0], *np.percentile(v[1:], [2.5, 97.5])]
                )
            for c, v in zip(CENTERS, values.T):
                rows.append(
                    [mouse, name, str(c), v[0], *np.percentile(v[1:], [2.5, 97.5])]
                )
    df = pd.DataFrame(rows, columns="mouse model what value lo hi".split())
    for (name, kind), g in df[df.what.isin(CONTRASTS)].groupby(["model", "what"]):
        d = g.value
        print(
            f"\n{name} | {kind}: mean [95% t], 4 mice",
            np.round([d.mean(), *t.interval(0.95, len(d) - 1, d.mean(), d.sem())], 3),
        )
        print(g.drop(columns=["model", "what"]).round(3).to_string(index=False))
    return df


def plot(root, done, df):
    orange, green = PERIOD_COLORS.values()
    style = {"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 12}
    with plt.rc_context({**FIGURE_STYLE, **style, "ytick.labelsize": 12}):
        fig, axes = plt.subplots(2, 4, figsize=(14, 8))
        fig.subplots_adjust(
            left=0.085, right=0.92, bottom=0.1, top=0.93, hspace=0.45, wspace=0.3
        )
        for i, ax in enumerate(axes.flat):
            ax.text(
                -0.18,
                1.06,
                "abcdefgh"[i],
                transform=ax.transAxes,
                weight="bold",
                fontsize=17,
            )
        limit = max(
            np.abs(gaussian_filter1d(r["observed"][1], 3, axis=1)).max()
            for _, r, _ in done
        )
        for i, (mouse, result, _) in enumerate(done):
            ax = axes[0, i]
            trace = gaussian_filter1d(result["observed"][1], 3, axis=1)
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
            if i == 0:
                ax.text(98, -112, "exit", ha="right", va="bottom", fontsize=12)
            ax.set(
                xlim=(-20, 100),
                xticks=[0, 50, 100],
                xlabel="time from flash (ms)",
                ylim=(STEPS[-1], STEPS[0]),
                yticks=[-400, -200, 0, 200],
            )
            ax.set_title(mouse, fontsize=15)
            ax = axes[1, i]
            g = df[(df.mouse == mouse) & df.what.isin(CENTERS.astype(str))]
            adjusted = g[g.model == MODELS[1]]
            ax.fill_between(CENTERS, adjusted.lo, adjusted.hi, color="0.85", lw=0)
            ax.plot(CENTERS, adjusted.value, color="0.55", lw=1.6)
            g = g[g.model == MODELS[0]]
            for k, color in [(CENTERS < 0, orange), (CENTERS > 0, green)]:
                ax.vlines(CENTERS[k], g.lo[k], g.hi[k], color=color, lw=1.4)
                ax.plot(
                    CENTERS[k],
                    g.value[k],
                    mouse_marker(mouse),
                    color=color,
                    mfc="white",
                    ms=6,
                    mew=1.6,
                )
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.set(
                xlim=(-490, 370),
                xticks=[-400, -200, 0, 200],
                xlabel="flash time from exit (ms)",
            )
        low = min(ax.get_ylim()[0] for ax in axes[1])
        high = max(ax.get_ylim()[1] for ax in axes[1])
        for ax in axes[1]:
            ax.set_ylim(low, high)
        axes[0, 0].set_ylabel("flash time from exit (ms)")
        axes[1, 0].set_ylabel("early response\n(÷ mean rate)")
        for k, (label, color) in enumerate(
            [("in-port", orange), ("post-exit", green), (MODELS[1], "0.45")]
        ):
            axes[1, 0].text(
                0.02,
                0.98 - 0.11 * k,
                label,
                color=color,
                weight="bold",
                va="top",
                transform=axes[1, 0].transAxes,
                fontsize=13,
            )
        box = axes[0, 3].get_position()
        bar = fig.colorbar(image, cax=fig.add_axes([0.935, box.y0, 0.012, box.height]))
        bar.set_label("evoked firing (÷ mean rate)")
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
    bump = np.exp(-((time - 30) ** 2) / 50)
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
    got = np.mean(pool.map(synthetic, range(16)), 0).round(2)
    print("demo: rows observed, same time in trial; columns build-up, jump")
    for name, v in zip(["step", "ramp", "trial time"], got):
        print(" ", name, v.tolist())
    # No false build-up before a step. The mean over 11 ms keeps 0.86 of the peak.
    assert (np.abs(got[0] - [0, 0.8 * 0.86]) < 0.05).all()
    assert (got[1][:, 0] > 0.4).all()
    assert got[2][0, 0] > 0.1 and np.abs(got[2][1]).max() < 0.06


def run(root):
    files = sorted((root / "sessions").glob("GRB*.npz"))
    mice = sorted({f.stem[:6] for f in files})
    with Pool(4) as pool:
        demo(pool)
        done = pool.map(
            mouse_job, [(m, [f for f in files if f.stem.startswith(m)]) for m in mice]
        )
    df = report(done)
    df.to_csv(root / "approach.csv", index=False)
    plot(root, done, df)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
