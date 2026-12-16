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

Measures, one half of the units sets the peak time, the other half is measured:
- early response: +-5 ms around the post-exit peak, one time for both sides.
- own peak: +-5 ms around the post-exit peak of each side.
Periods: in-port = -480 to -40 ms, late in-port = -120 to -40 ms,
post-exit = 0 to 160 ms, after exit = 0 to 80 ms. Jump = after exit - late in-port.
Sampling unit: the mouse. Intervals of one mouse resample trials (`DRAWS`).
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import t

from thesis.ephys.analyses.glm.flash_exit_approach import CENTERS, STEPS, dummies, load
from thesis.plotting import FIGURE_STYLE, PERIOD_COLORS, REFERENCE_COLOR, mouse_marker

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


def measures(select, measure):
    """Return early response and own peak (measure x side x step), and the peak times."""
    late = gaussian_filter1d(select[:, PERIODS["post-exit"]].mean(1), 3, axis=-1)
    common = np.repeat(late.mean(0)[55:100].argmax(), 2)
    own = late[:, 55:100].argmax(1)
    value = [
        [measure[s, :, 50 + at[s] : 61 + at[s]].mean(1) for s in (0, 1)]
        for at in (common, own)
    ]
    return np.array(value), own + 15


def analyze(events, whole, halves, weights, side, rate, draws, rng):
    session, trial = events[:, 0], events[:, 1]
    _, ids = np.unique(session * 1e5 + trial, return_inverse=True)
    by_session = [np.unique(ids[session == s]) for s in np.unique(session)]
    result = {}
    for m, name in enumerate(MODELS):
        x = design(events, side, rate, weights, bool(m))

        def fit(w, splits):
            out = []
            for pair in splits:
                p = [solve(x, w, h) for h in pair]
                out += [measures(p[a], p[1 - a]) for a in (0, 1)]
            return np.mean([o[0] for o in out], 0), np.mean([o[1] for o in out], 0)

        point, peak = fit(weights, halves)
        values, traces = [point], [solve(x, weights, whole)]
        for d in range(draws):
            copies = np.zeros(ids.max() + 1)
            for k in by_session:
                np.add.at(copies, rng.choice(k, len(k)), 1)
            w = weights * copies[ids]
            values.append(fit(w, halves[[d % len(halves)]])[0])
            traces.append(solve(x, w, whole))
        shown = np.array([tr[:, PERIODS["post-exit"]].mean(1) for tr in traces])
        result[name] = np.array(values), peak, shown
    return result


def contrasts(v):
    """v: draw x side x step. Return each reported quantity for every draw."""
    p = {k: v[:, :, g].mean(2) for k, g in PERIODS.items()}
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
    mouse, files = args
    rng = np.random.default_rng(int(mouse[3:]))
    events, whole, halves, weights = load(files, rng)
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
    return (
        mouse,
        analyze(events, whole, halves, weights, side, rate, DRAWS, rng),
        counts,
        rates,
    )


def report(done):
    rows = []
    for mouse, result, counts, rates in done:
        print(mouse, "flashes", counts, "| mean flash rate left, right", rates)
        for name, (values, peak, _) in result.items():
            print(
                f"  {name}: post-exit peak, left {peak[0]:.1f} ms, right {peak[1]:.1f} ms"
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
                            *np.percentile(x[1:], [2.5, 97.5]),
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
    orange, green = PERIOD_COLORS.values()
    x = np.arange(-40, 120)
    style = {"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 12}
    with plt.rc_context({**FIGURE_STYLE, **style, "ytick.labelsize": 12}):
        fig, axes = plt.subplots(2, 4, figsize=(14, 7.6), sharey="row")
        fig.subplots_adjust(
            left=0.085, right=0.987, bottom=0.1, top=0.93, hspace=0.45, wspace=0.22
        )
        for i, ax in enumerate(axes.flat):
            ax.text(
                -0.14,
                1.06,
                "abcdefgh"[i],
                transform=ax.transAxes,
                weight="bold",
                fontsize=17,
            )
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.tick_params(labelleft=True)
        for i, (mouse, result, *_) in enumerate(done):
            ax = axes[0, i]
            traces = gaussian_filter1d(result["observed"][2], 2, axis=-1)
            for s, ls in enumerate(["-", ":"]):
                lo, hi = np.percentile(traces[1:, s], [2.5, 97.5], axis=0)
                ax.fill_between(x, lo, hi, color=green, alpha=0.15, lw=0)
                ax.plot(x, traces[0, s], color=green, lw=2.2, ls=ls)
            ax.set(xlim=(-20, 110), xticks=[0, 50, 100], xlabel="time from flash (ms)")
            ax.set_title(mouse, fontsize=15)
            ax = axes[1, i]
            g = df[
                (df.mouse == mouse)
                & (df.model == "observed")
                & (df.measure == "early response")
            ]
            for label, ls, shift in [("left", "-", -4), ("right", ":", 4)]:
                r = g.set_index("what").loc[[f"{c} {label}" for c in CENTERS]]
                for k, color in [(CENTERS < 0, orange), (CENTERS > 0, green)]:
                    ax.vlines(
                        CENTERS[k] + shift,
                        r.lo[k],
                        r.hi[k],
                        color=color,
                        lw=1.1,
                        alpha=0.7,
                    )
                    ax.plot(
                        CENTERS[k] + shift,
                        r.value[k],
                        mouse_marker(mouse),
                        color=color,
                        ls=ls,
                        mfc=color if label == "left" else "white",
                        ms=5,
                        mew=1.4,
                        lw=1.4,
                    )
            ax.set(
                xlim=(-490, 370),
                xticks=[-400, -200, 0, 200],
                xlabel="flash time from exit (ms)",
            )
        axes[0, 0].set_ylabel("evoked firing, post-exit\n(÷ mean rate)")
        axes[1, 0].set_ylabel("early response\n(÷ mean rate)")
        axes[0, 0].text(
            0.98,
            0.98,
            "left turn: solid\nright turn: dotted",
            color=green,
            weight="bold",
            va="top",
            ha="right",
            transform=axes[0, 0].transAxes,
            fontsize=13,
        )
        axes[1, 0].text(
            0.02,
            0.98,
            "in-port",
            color=orange,
            weight="bold",
            va="top",
            transform=axes[1, 0].transAxes,
            fontsize=13,
        )
        axes[1, 0].text(
            0.02,
            0.87,
            "post-exit",
            color=green,
            weight="bold",
            va="top",
            transform=axes[1, 0].transAxes,
            fontsize=13,
        )
        axes[1, 0].text(
            0.02,
            0.76,
            "left: filled\nright: open",
            va="top",
            transform=axes[1, 0].transAxes,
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
    bump = np.exp(-((time - 30) ** 2) / 50)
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
    # The mean over 11 ms keeps 0.86 of the peak.
    assert (np.abs(side - [0, 0.6 * 0.86]) < 0.06).all()
    assert rate[0].min() > 0.15 and np.abs(rate[1]).max() < 0.06


def run(root):
    files = sorted((root / "sessions").glob("GRB*.npz"))
    mice = sorted({f.stem[:6] for f in files})
    with Pool(4) as pool:
        demo(pool)
        done = pool.map(
            mouse_job, [(m, [f for f in files if f.stem.startswith(m)]) for m in mice]
        )
    df = report(done)
    df.to_csv(root / "turn_side.csv", index=False)
    plot(root, done, df)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
