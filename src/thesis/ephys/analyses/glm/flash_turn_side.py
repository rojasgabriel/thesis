"""Does the jump of the flash response at the center exit depend on the turn side?

A jump that only movement causes should be about the same after left and right
turns. A jump that the view of the LED panel causes should depend on the side:
the panel is above the center port, so after a left turn it lies to the right of
the head, contralateral to a probe in left V1. A turn signal in V1 could also
depend on the side, so a side difference alone does not prove the visual account.

Comparison: left against right choices, in 40 ms steps of the flash time from
the exit. Data, units, events, baseline, weights and the subtraction of empty
flash slots: `flash_exit_approach`. Here each side has its own firing without a
flash (session x gap class, and time from the exit) and its own response.
`sides/*.npy` gives the choice and the flash rate of each trial.

Fast trains are rewarded on the right, so the side goes with the flash rate.
"Same flash rate" adds flash rate (each rate) and time in the trial, alone and
x flash; error trials separate side and rate. In-port flashes are the control:
the head is still, but the coming choice and the flash rate are the same.

Measures, the standard window peak (`flash_exit_approach.around`: raw mean from
-10 to +10 ms around the center of the largest raw 10-ms bin, search in
`peaks.PEAK_MS`); one half of the units sets the bin, the other half is measured
(printed checks of this choice: `flash_exit_approach.PICKS`):
- early response: the post-exit peak bin of both sides together.
- own peak: the post-exit peak bin of each side.
Flashes: gap before the flash >=160 ms; the printed check uses >=120 ms.
Timing of each side: the time when 25 % of the evoked post-exit spikes have
arrived (`peaks.evoked_time`, `baseline=0`: the fit is flash minus empty slot, so
the shared baseline cancels), from the raw fit on all units (1-ms bins from -40
ms); draws without a response above noise have no time.
Periods: in-port = -480 to -40 ms, late in-port = -120 to -40 ms,
post-exit = 0 to 160 ms, after exit = 0 to 80 ms. Jump = after exit - late in-port.
Sampling unit: the mouse. Intervals of one mouse resample trials (`DRAWS`).
Sessions: the main session of each of the 4 mice (`SESSIONS`). The evoked traces
in the figure are smoothed (Gaussian, sigma 2 ms) for display only. Figure: the
mean of the mice +- SEM between mice; the early response shows each mouse as a
light marker, at flash times that every mouse has.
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
from thesis.ephys.analyses.glm.flash_exit_approach import (
    BUMP,
    CENTERS,
    KEEP,
    MIN_SLOTS,
    PICKS,
    STEPS,
    all_mice,
    around,
    dummies,
    empty_steps,
    interval,
    load,
    mean_sem,
    pairs,
    peak_at,
)
from thesis.ephys.analyses.glm.peaks import evoked_time
from thesis.plotting import (
    OBSERVED_COLOR,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_points,
)

N = len(CENTERS)
DRAWS = 1000
MODELS = ["observed", "same flash rate"]
PERIODS = {
    "in-port": CENTERS < -40,
    "late in-port": (CENTERS > -120) & (CENTERS < -40),
    "post-exit": (CENTERS > 0) & (CENTERS < 160),
    "after exit": (CENTERS > 0) & (CENTERS < 80),
}


def design(events, side, rate, weight, adjust):
    """Return the design; its first 2 N columns are flash x time from the exit (left, right)."""
    session, _, _, slots, flash, _, exit_ms, elapsed = events.T
    gap = np.digitize(slots, [4, 5, 7])
    step = np.digitize(exit_ms, STEPS) - 1 + N * (side > 0)
    steps = (step[:, None] == np.arange(2 * N)).astype(float)
    parts = [
        steps * flash[:, None],
        dummies(session * 100 + gap * 10 + (side > 0)),
        steps,
    ]
    mixes = [dummies(session), dummies(gap)]
    if adjust:
        extra = [dummies(rate), dummies((np.clip(elapsed, 0, 999) // 100).astype(int))]
        parts += extra
        mixes += extra
    on = flash * weight
    parts += [(d - on @ d / on.sum())[:, 1:] * flash[:, None] for d in mixes]
    return np.hstack(parts)


def solve(x, w, y):
    """Return the evoked traces: side (left, right) x step x time."""
    xw = x * w[:, None]
    beta = np.linalg.lstsq(xw.T @ x, xw.T @ y, rcond=1e-9)[0]
    return beta[: 2 * N].reshape(2, N, -1)


def peak_bins(select):
    """Return the post-exit peak bins: of both sides together (twice), of each side."""
    late = select[:, PERIODS["post-exit"]].mean(1)
    return np.repeat(peak_at(late.mean(0)), 2), peak_at(late)


def measures(select, measure):
    """Return early response and own peak (measure x side x step); `select` sets the bins."""
    value = [[around(measure[s], at[s]) for s in (0, 1)] for at in peak_bins(select)]
    return np.array(value)


def analyze(events, whole, halves, weights, side, rate, draws, rng, pick="units"):
    session, trial = events[:, 0], events[:, 1]
    _, ids = np.unique(session * 1e5 + trial, return_inverse=True)
    by_session = [np.unique(ids[session == s]) for s in np.unique(session)]
    result = {}
    for m, name in enumerate(MODELS):
        x = design(events, side, rate, weights, bool(m))

        def fit(w, splits):
            out, bins = [], []
            for pair in pairs(pick, splits, whole, w, events, rng):
                p = [solve(x, v, h) for h, v in pair]
                for a in (0, 1):
                    got = measures(p[a], p[1 - a])
                    got[:, empty_steps(events, pair[1 - a][1], side)] = np.nan
                    out.append(got)
                    common, own = peak_bins(p[a])
                    bins.append([common[0] - 35, *(own - 35)])
            return np.nanmean(out, 0), np.array(bins)

        point, bins = fit(weights, halves)

        def trace(w):
            out = solve(x, w, whole)
            out[empty_steps(events, w, side)] = np.nan
            return np.nanmean(out[:, PERIODS["post-exit"]], 1)

        values, shown = [point], [trace(weights)]
        for d in range(draws):
            copies = np.zeros(ids.max() + 1)
            for k in by_session:
                np.add.at(copies, rng.choice(k, len(k)), 1)
            w = weights * copies[ids]
            values.append(fit(w, halves[[d % len(halves)]])[0])
            shown.append(trace(w))
        shown = np.array(shown)
        timing = evoked_time(shown, 0.25, baseline=0)
        result[name] = np.array(values), timing, shown, bins
    return result


def contrasts(v):
    """v: draw x side x step. Return each reported quantity for every draw."""
    p = {k: np.nanmean(v[:, :, g], 2) for k, g in PERIODS.items()}
    jump = p["after exit"] - p["late in-port"]
    out = {}
    for k, x in [
        ("in-port", p["in-port"]),
        ("post-exit", p["post-exit"]),
        ("jump", jump),
    ]:
        out |= {
            f"{k}, left": x[:, 0],
            f"{k}, right": x[:, 1],
            f"{k}, left - right": x[:, 0] - x[:, 1],
        }
    return out


def mouse_job(args):
    mouse, files, min_slots, local, pick = args
    rng = np.random.default_rng(int(mouse[3:]))
    events, whole, halves, weights = load(files, rng, min_slots, local)
    side, rate = np.zeros((2, len(events)))
    for i, f in enumerate(files):
        lookup = {
            int(a): b for a, *b in np.load(f.parents[1] / "sides" / f"{f.stem}.npy")
        }
        k = events[:, 0] == i
        side[k], rate[k] = np.array([lookup[int(n)] for n in events[k, 1]]).T
    assert set(np.unique(side)) == {-1, 1}
    flash = events[:, 4] == 1
    counts = {
        f"{name} {p}": int(
            (
                flash & (side == s) & PERIODS[p][np.digitize(events[:, 6], STEPS) - 1]
            ).sum()
        )
        for name, s in [("left", -1), ("right", 1)]
        for p in ("in-port", "post-exit")
    }
    rates = [np.round(rate[flash & (side == s)].mean(), 1) for s in (-1, 1)]
    draws = DRAWS if pick == "units" else 0
    return (
        mouse,
        analyze(events, whole, halves, weights, side, rate, draws, rng, pick),
        counts,
        rates,
    )


def report(done):
    rows = []
    for mouse, result, counts, rates in done:
        print(mouse, "flashes", counts, "| mean flash rate left, right", rates)
        for name, (values, timing, _, bins) in result.items():
            print(
                f"  {name}: peak bins before 20 ms (both sides, left, right)",
                (bins < 20).sum(0).tolist(),
                f"of {len(bins)}, mean center",
                bins.mean(0).round().tolist(),
            )
            lo, hi = interval(timing[1:])
            d = timing[:, 0] - timing[:, 1]
            print(
                f"  {name}: post-exit 25 % evoked time, left {timing[0, 0]:.1f}"
                f" [{lo[0]:.1f}, {hi[0]:.1f}] ms, right {timing[0, 1]:.1f}"
                f" [{lo[1]:.1f}, {hi[1]:.1f}] ms, left - right {d[0]:.1f}"
                f" {interval(d[1:]).round(1)} ms; draws without"
                f" a time: left {np.isnan(timing[1:, 0]).mean():.0%},"
                f" right {np.isnan(timing[1:, 1]).mean():.0%}"
            )
            for i, measure in enumerate(["early response", "own peak"]):
                v = values[:, i]
                items = contrasts(v)
                for s, label in enumerate(["left", "right"]):
                    items |= {f"{c} {label}": v[:, s, k] for k, c in enumerate(CENTERS)}
                for what, x in items.items():
                    rows.append(
                        [
                            mouse,
                            name,
                            measure,
                            what,
                            x[0],
                            *interval(x[1:]),
                        ]
                    )
    df = pd.DataFrame(rows, columns="mouse model measure what value lo hi".split())
    for key, g in df[df.what.str.contains(",")].groupby(
        ["measure", "model", "what"], sort=False
    ):
        d = g.value
        each = "  ".join(
            f"{r.mouse} {r.value:.2f} [{r.lo:.2f}, {r.hi:.2f}]" for r in g.itertuples()
        )
        ci = np.round([d.mean(), *t.interval(0.95, len(d) - 1, d.mean(), d.sem())], 2)
        print(" | ".join(key), ci, " ", each)
    return df


def plot(root, done, df):
    green = PERIOD_COLORS["after exit"]
    x = np.arange(-40, 120)
    mice = [mouse for mouse, *_ in done]
    sides = [("left", "-", False), ("right", ":", True)]
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1, 1.3])
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.15, top=0.9, wspace=0.3)
        label_panels(axes, x=-0.2, y=1.04, size=17)
        for ax in axes:
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        traces = np.array(
            [gaussian_filter1d(r["observed"][2][0], 2, axis=-1) for _, r, *_ in done]
        )
        for s, (_, ls, _) in enumerate(sides):
            mean, error = mean_sem(traces[:, s])
            axes[0].fill_between(
                x, mean - error, mean + error, color=green, alpha=0.15, lw=0
            )
            axes[0].plot(x, mean, color=green, lw=2.2, ls=ls)
        axes[0].set(
            xlim=(-20, 110),
            xticks=[0, 50, 100],
            xlabel="time from flash (ms)",
            ylabel="evoked firing, post-exit\n(÷ mean rate)",
        )
        g = df[(df.model == "observed") & (df.measure == "early response")]
        for label, ls, hollow in sides:
            shift = -4 if label == "left" else 4
            values = all_mice(
                g.pivot(index="mouse", columns="what", values="value").loc[
                    mice, [f"{c} {label}" for c in CENTERS]
                ]
            )
            axes[1].plot(
                CENTERS + shift, np.nanmean(values, 0), color=OBSERVED_COLOR, ls=ls
            )
            mouse_points(axes[1], CENTERS + shift, values, mice, OBSERVED_COLOR, hollow)
        axes[1].set(
            xlim=(-490, 370),
            xticks=[-400, -200, 0, 200],
            xlabel="flash time from exit (ms)",
            ylabel="early response\n(÷ mean rate)",
        )
        axes[0].text(
            0.98,
            0.98,
            "left turn: solid, filled\nright turn: dotted, open",
            color=green,
            va="top",
            ha="right",
            transform=axes[0].transAxes,
            fontsize=13,
        )
        fig.savefig(root / "turn_side.svg", bbox_inches="tight")
        fig.savefig(root / "turn_side.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def synthetic(seed):
    """Left - right, in-port and post-exit, for known truths; the side goes with the rate."""
    rng = np.random.default_rng(seed)
    n, time = 5000, np.arange(-40, 120)
    trial = np.repeat(np.arange(n // 4), 4)
    rate = rng.choice([4, 8, 12, 16, 20], n // 4)[trial].astype(float)
    side = np.where(rng.random(n // 4)[trial] < 0.15 + 0.7 * (rate - 4) / 16, 1, -1)
    elapsed = rng.integers(3, 25, n) * 40.0
    exit_ms = elapsed - rng.uniform(500, 900, n // 4)[trial]
    flash = (rng.random(n) < 0.35).astype(float)
    events = np.column_stack(
        [trial % 3, trial, exit_ms >= 0, np.full(n, 3), flash, flash, exit_ms, elapsed]
    )
    keep = (exit_ms >= STEPS[0]) & (exit_ms < STEPS[-1])
    # Firing locked to the exit, larger for left turns, that is not a flash response.
    base = 1 + (1 + (side < 0))[:, None] * np.exp(
        -((exit_ms[:, None] + time - 40) ** 2) / 3000
    )
    bump = BUMP
    out = []
    for size in (0.3 + 0.6 * (exit_ms >= 0) * (side < 0), 0.2 + 0.05 * (20 - rate)):
        y = base + (flash * size)[:, None] * bump
        halves = np.array([[y + 0.5 * rng.standard_normal(y.shape) for _ in "ab"]])
        halves -= halves[..., :40].mean(-1, keepdims=True)
        args = events[keep], halves[0, 0][keep], halves[:, :, keep], np.ones(keep.sum())
        result = analyze(*args, side[keep], rate[keep], 0, rng)
        got = [contrasts(result[m][0][:, 0]) for m in MODELS]
        out.append(
            [
                [g[f"{p}, left - right"][0] for p in ("in-port", "post-exit")]
                for g in got
            ]
        )
    return out


def demo(pool):
    side, rate = np.mean(pool.map(synthetic, range(16)), 0).round(2)
    print("demo, left - right (in-port, post-exit), observed then same flash rate")
    print(
        "  side matters after the exit:",
        side.tolist(),
        " only flash rate matters:",
        rate.tolist(),
    )
    # The window keeps `KEEP` of the bump peak.
    assert (np.abs(side - [0, 0.6 * KEEP]) < 0.06).all()
    assert rate[0].min() > 0.18 * KEEP and np.abs(rate[1]).max() < 0.06


def run(root):
    files = [root / "sessions" / f"{s}.npz" for s in SESSIONS]
    mice = sorted({f.stem[:6] for f in files})
    with Pool(4) as pool:
        demo(pool)
        jobs = [(m, [f for f in files if f.stem.startswith(m)]) for m in mice]
        done = pool.map(mouse_job, [(*j, MIN_SLOTS, False, "units") for j in jobs])
        df = report(done)
        df.to_csv(root / "turn_side.csv", index=False)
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
