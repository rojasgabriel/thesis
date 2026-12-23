"""Does body speed set the size of the post-exit flash response?

If speed drives the increase, three things must hold: post-exit flashes at a
higher speed have a larger response, the increase over in-port flashes gets
smaller at the same speed, and the left - right difference gets smaller too.

Comparison: in-port flashes (-480 to -40 ms from the center exit) against
post-exit flashes (0 to 160 ms). Data, units, weights and the subtraction of
empty flash slots: `flash_turn_side`. Every fit has flash rate, side and time in
the trial, alone and x flash.

Two measures of speed:
- body speed at the flash: median displacement of tracked points on the mouse in
  the bottom view, -40 to 40 ms from the flash, pixels/s (`flash_video`, optical
  flow). 3 sessions of 3 mice; GRB006 has no bottom view. The body is seen, the
  head is not.
- movement time of the trial, center exit to side port entry: 4 sessions, 4 mice.
  One value for each trial; a short time is a fast trial.
Both are in log2 units, so a slope is the change for a speed two times higher.

Estimates:
- no speed: the reference, on the same events.
- matched speed: in each speed bin (half a doubling) in-port and post-exit events
  get the same total weight, for flashes and empty slots apart. Bins with one
  period only are out.
- speed in the fit: speed bins, alone and x flash.
- slopes: response change for a doubling of speed, one slope for each period.
  The left - right difference of this fit is at the same speed.

Sessions: the main session of each mouse (`SESSIONS`).

Measure: early response, the standard window peak (`flash_exit_approach.around`:
raw mean from -10 to +10 ms around the center of the largest raw 10-ms bin, search
in `peaks.PEAK_MS`); one half of the units sets the bin, the other half is
measured. The response by speed in the figure (no model) takes the bin from all
units and events (`by_speed`; printed with the check on halves of the trials).
Printed checks of the bin choice: `flash_exit_approach.PICKS`. Flashes: gap
before the flash >=160 ms; the printed check uses >=120 ms.
Sampling unit: the mouse. Intervals of one mouse resample trials (`DRAWS`) and do
the matching again each time. Figure: each mouse is a light marker; the mean of
the mice +- SEM between mice is shown where every mouse has the point (bins with
>=8 flashes).
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.flash_exit_approach import (
    BUMP,
    KEEP,
    MIN_SLOTS,
    PICKS,
    all_mice,
    around,
    dummies,
    empty_steps,
    interval,
    kept,
    load,
    pairs,
    peak_at,
)
from thesis.ephys.analyses.glm.flash_turn_side import PERIODS, N, design, measures
from thesis.plotting import (
    OBSERVED_COLOR,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_points,
)

DRAWS = 1000
FLOOR = 8  # pixels/s; slower is noise of the tracking
BIN = 0.5  # doublings
MODELS = ["no speed", "matched speed", "speed in the fit", "slopes"]
TIMES = np.arange(-480, 361, 40)
SHOWN = np.arange(3, 9)  # log2 speed, edges of the bins in the figure


def matched(weights, flash, post, speed):
    """Return weights that give both periods the same total in every speed bin."""
    ids = np.unique(np.floor(speed / BIN) * 10 + flash, return_inverse=True)[1]
    total = np.array([np.bincount(ids, weights * (post == p)) for p in (0, 1)])
    other = total[1 - post.astype(int), ids]
    return weights * other / np.maximum(total.sum(0)[ids], 1e-9)


def speed_terms(flash, post, speed, weights, name):
    """Return the speed columns of one model, alone and x flash (centered)."""
    if name == "speed in the fit":
        d = dummies(np.floor(speed / BIN))
        on = flash * weights
        return np.hstack([d, (d - on @ d / on.sum()) * flash[:, None]])
    if name == "slopes":
        d = np.column_stack([speed * (post == p) for p in (0, 1)])
        for p in (0, 1):
            on = (post == p) * flash * weights
            d[post == p, p] -= on @ speed / on.sum()
        return np.hstack([d, d * flash[:, None]])
    return np.empty((len(flash), 0))


def analyze(
    events,
    whole,
    halves,
    weights,
    side,
    rate,
    speed,
    draws,
    rng,
    pick="units",
    models=MODELS,
):
    """Return for each model: draw x (in-port, post left, post right, slope in-port,
    slope post, share of peak bins before 20 ms)."""
    ids = np.unique(events[:, 0] * 1e5 + events[:, 1], return_inverse=True)[1]
    by_session = [np.unique(ids[events[:, 0] == s]) for s in np.unique(events[:, 0])]
    flash, post = events[:, 4], (events[:, 6] >= 0).astype(float)
    base = design(events, side, rate, weights, True)
    designs = {
        m: np.hstack([base, speed_terms(flash, post, speed, weights, m)])
        for m in models
    }
    values = {m: [] for m in models}
    for d in range(draws + 1):
        w = weights
        if d:
            copies = np.zeros(ids.max() + 1)
            for k in by_session:
                np.add.at(copies, rng.choice(k, len(k)), 1)
            w = weights * copies[ids]
        for m, x in designs.items():
            out = []
            splits = halves if d == 0 else halves[[d % len(halves)]]
            for pair in pairs(pick, splits, whole, w, events, rng):
                beta, used = [], []
                for a, (h, v) in enumerate(pair):
                    # The fit has the same weights for both, but not for halves of trials.
                    if a == 0 or pick == "trials":
                        if m == "matched speed":
                            v = matched(v, flash, post, speed)
                        xw = x * v[:, None]
                        pinv = np.linalg.pinv(xw.T @ x, rcond=1e-9, hermitian=True)
                        pinv = pinv @ xw.T
                    else:
                        v = used[0]
                    used.append(v)
                    beta.append(pinv @ h)
                steps = [b[: 2 * N].reshape(2, N, -1) for b in beta]
                for a in (0, 1):
                    got = measures(steps[a], steps[1 - a])[0]
                    got[empty_steps(events, used[1 - a], side)] = np.nan
                    at = peak_at(steps[a][:, PERIODS["post-exit"]].mean((0, 1)))
                    slope = around(beta[1 - a][-2:], at) if m == "slopes" else [0, 0]
                    after = np.nanmean(got[:, PERIODS["post-exit"]], 1)
                    before = np.nanmean(got[:, PERIODS["in-port"]])
                    out.append([before, *after, *slope, at - 35 < 20])
            values[m].append(np.nanmean(out, 0))
    return {m: np.array(v) for m, v in values.items()}


def by_speed(events, whole, weights, speed, draws, rng, pick="units"):
    """Return flash - empty slot (draw x period x speed bin) in the early window, no model."""
    flash, post = events[:, 4] == 1, events[:, 6] >= 0
    ids = np.unique(events[:, 0] * 1e5 + events[:, 1], return_inverse=True)[1]
    ok = (speed >= SHOWN[0]) & (speed < SHOWN[-1])
    cell = (np.digitize(speed, SHOWN) - 1) * 4 + post * 2 + flash
    n, size = 4 * (len(SHOWN) - 1), ids.max() + 1

    def bin_at(w):
        on, off = (
            np.average(whole[k], axis=0, weights=w[k])
            for k in (post & flash, post & ~flash)
        )
        return peak_at(on - off)

    def value(y, w):
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.bincount(cell[ok], (w * y)[ok], n) / np.bincount(cell[ok], w[ok], n)
        m = m.reshape(-1, 2, 2)
        return (m[..., 1] - m[..., 0]).T

    counts = np.bincount(cell[ok & flash], minlength=n).reshape(-1, 2, 2)[..., 1].T
    if pick == "trials":
        out = [
            value(around(whole, bin_at(pair[a][1])), pair[1 - a][1])
            for pair in pairs(pick, None, whole, weights, events, rng)
            for a in (0, 1)
        ]
        return np.nanmean(out, 0)[None], counts
    y = around(whole, bin_at(weights))
    out = []
    for d in range(draws + 1):
        w = weights * (
            np.bincount(rng.integers(size, size=size), minlength=size)[ids] if d else 1
        )
        out.append(value(y, w))
    return np.array(out), counts


def read_speed(f):
    """Return log2 body speed for every event of the session (NaN: not measured)."""
    out = np.full(len(np.load(f)["events"]), np.nan)
    file = f.parents[1] / "speed" / f"{f.stem}.out"
    if file.exists():
        pairs = np.array(json.loads(file.read_text().splitlines()[-1])[2], float)
        row = np.load(file.with_name(f"{f.stem}_row.npy"))
        out[row] = np.log2(np.maximum(pairs[:, 1:3, 0].mean(1), FLOOR))
    return out


def pose_check(f, speed):
    """Return (feature speed, pose speed) for successive events 40 ms apart, from the body middle."""
    folder = f.parents[1] / "pose"
    files = list(folder.glob(f"{f.stem}DLC*.csv"))
    if not files:
        return np.empty((0, 2))
    p = pd.read_csv(files[0], header=[0, 1, 2], index_col=0)
    p.columns = p.columns.droplevel(0)
    z = np.load(folder / f"{f.stem}_index.npz")
    xy = p["body_mid"][["x", "y"]].to_numpy()[z["index"][:, z["index"].shape[1] // 2]]
    e = np.load(f)["events"][z["row"]]
    near = (np.diff(e[:, 0]) == 0) & (np.abs(np.diff(e[:, 5]) - 40) < 8)
    v = np.linalg.norm(np.diff(xy, axis=0), axis=1) / 0.04
    s = speed[z["row"]]
    return np.column_stack([(s[1:] + s[:-1]) / 2, v])[near]


def mouse_job(args):
    mouse, files, min_slots, local, pick = args
    draws = DRAWS if pick == "units" else 0
    rng = np.random.default_rng(int(mouse[3:]))
    events, whole, halves, weights = load(files, rng, min_slots, local)
    side, rate, speed, fast, check = [], [], [], [], []
    for i, f in enumerate(files):
        number = events[events[:, 0] == i, 1]
        lookup = {
            int(a): b for a, *b in np.load(f.parents[1] / "sides" / f"{f.stem}.npy")
        }
        s, r = np.array([lookup[int(n)] for n in number]).T
        duration = dict(np.load(f.parents[1] / "movetime" / f"{f.stem}.npy"))
        e = np.load(f)["events"]
        one = read_speed(f)
        side.append(s)
        rate.append(r)
        fast.append([-np.log2(duration[n]) for n in number])
        speed.append(one[kept(e, min_slots)])
        check.append(pose_check(f, one))
    side, rate, speed, fast = map(np.concatenate, (side, rate, speed, fast))
    check = np.concatenate(check)
    check = check[np.isfinite(check).all(1)]
    flash, exit_ms = events[:, 4] == 1, events[:, 6]
    used = (exit_ms < -40) | ((exit_ms >= 0) & (exit_ms < 160))
    k = used & np.isfinite(speed)
    info = {
        "flashes used": int((used & flash).sum()),
        "with speed": int((k & flash).sum()),
    }
    done = {
        "movement time": analyze(
            events[used],
            whole[used],
            halves[:, :, used],
            weights[used],
            side[used],
            rate[used],
            fast[used],
            draws,
            rng,
            pick,
            ["no speed", "slopes"],
        )
    }
    info["movement time, ms, quartiles"] = (
        np.percentile(2 ** -fast[used & flash], [25, 50, 75]).round().tolist()
    )
    info["movement time left, right, median"] = [
        float(np.median(2 ** -fast[used & flash & (side == s)]).round())
        for s in (-1, 1)
    ]
    curve = tuning = None
    if k.any():
        post = (exit_ms >= 0).astype(float)
        w = matched(weights[k], events[k, 4], post[k], speed[k])
        for label, p in [("in-port", 0), ("post-exit", 1)]:
            g = flash[k] & (post[k] == p)
            info[f"{label}: flashes"] = int(g.sum())
            info[f"{label}: speed quartiles"] = (
                np.percentile(2 ** speed[k][g], [25, 50, 75]).round().tolist()
            )
            info[f"{label}: effective n matched"] = int(
                w[g].sum() ** 2 / (w[g] ** 2).sum()
            )
            info[f"{label}: log2 speed before, matched"] = [
                round(float(np.average(speed[k][g], weights=v[g])), 2)
                for v in (weights[k], w)
            ]
        g = flash & k & (post == 1)
        info["post-exit speed left, right, median"] = [
            float(np.median(2 ** speed[g & (side == s)]).round()) for s in (-1, 1)
        ]
        info["speed against pose, rho, n"] = [
            round(float(spearmanr(*check.T)[0]), 2),
            len(check),
        ]
        info["speed against movement time, rho"] = round(
            float(spearmanr(speed[g], fast[g])[0]), 2
        )
        done["body speed"] = analyze(
            events[k],
            whole[k],
            halves[:, :, k],
            weights[k],
            side[k],
            rate[k],
            speed[k],
            draws,
            rng,
            pick,
        )
        s = np.isfinite(speed)
        table = pd.DataFrame(
            dict(
                trial=events[:, 0] * 1e5 + events[:, 1],
                speed=speed,
                bin=np.digitize(exit_ms, TIMES) - 1,
            )
        )[s]
        curve = (
            table.groupby(["trial", "bin"])
            .speed.mean()
            .groupby("bin")
            .quantile([0.25, 0.5, 0.75])
            .unstack()
        )
        tuning = by_speed(events[k], whole[k], weights[k], speed[k], draws, rng, pick)
    return mouse, info, done, curve, tuning


def report(done):
    rows = []
    for mouse, info, result, _, tuning in done:
        print(mouse, info)
        if tuning is not None:
            print("  response by speed (in-port, post-exit):", tuning[0][0].round(2))
        for source, models in result.items():
            for m, v in models.items():
                port, left, right, slope_in, slope_post, soon = v.T
                print(f"  {source}, {m}: {soon[0]:.0%} of peak bins before 20 ms")
                items = {
                    "in-port": port,
                    "post-exit": (left + right) / 2,
                    "increase": (left + right) / 2 - port,
                    "left - right": left - right,
                }
                if m == "slopes":
                    items |= {"slope in-port": slope_in, "slope post-exit": slope_post}
                if m != "no speed":
                    r = models["no speed"].T
                    items["change of increase"] = items["increase"] - (
                        (r[1] + r[2]) / 2 - r[0]
                    )
                    items["change of left - right"] = items["left - right"] - (
                        r[1] - r[2]
                    )
                for what, x in items.items():
                    rows.append(
                        [
                            mouse,
                            source,
                            m,
                            what,
                            x[0],
                            *interval(x[1:]),
                        ]
                    )
    df = pd.DataFrame(rows, columns="mouse source model what value lo hi".split())
    for key, g in df.groupby(["source", "model", "what"], sort=False):
        d = g.value
        ci = np.round([d.mean(), *t.interval(0.95, len(d) - 1, d.mean(), d.sem())], 2)
        each = "  ".join(
            f"{r.mouse} {r.value:.2f} [{r.lo:.2f}, {r.hi:.2f}]" for r in g.itertuples()
        )
        print(" | ".join(key), ci, " ", each)
    return df


def plot(root, done, df):
    orange, green = PERIOD_COLORS.values()
    video = [r for r in done if r[4] is not None]
    mice = [r[0] for r in video]
    ticks = np.arange(3, 10, 2)
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        fig.subplots_adjust(
            left=0.1, right=0.98, bottom=0.1, top=0.95, hspace=0.45, wspace=0.35
        )
        label_panels(axes.flat, x=-0.2, y=1.04, size=17)
        a, b, c, d = axes.flat
        curves = np.array([r[3][0.5].to_numpy() for r in video])
        x = TIMES[video[0][3].index] + 20
        a.plot(x, curves.mean(0), color=OBSERVED_COLOR, lw=1.4)
        mouse_points(a, x, curves, mice, OBSERVED_COLOR)
        a.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        a.set(
            xlabel="time from exit (ms)",
            xlim=(-490, 370),
            xticks=[-400, -200, 0, 200],
            ylabel="body speed (pixels/s)\nmedian",
        )
        a.set_yticks(np.arange(3, 8), 2 ** np.arange(3, 8))
        a.set_ylim(3, 7)
        for j, (color, shift) in enumerate([(orange, -0.06), (green, 0.06)]):
            values = np.array(
                [np.where(r[4][1][j] >= 8, r[4][0][0, j], np.nan) for r in video]
            )
            values = all_mice(values)
            mid = SHOWN[:-1] + 0.5 + shift
            b.plot(mid, np.nanmean(values, 0), color=color, lw=1.4)
            mouse_points(b, mid, values, mice, color)
        b.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        b.set(
            xlabel="body speed (pixels/s)",
            xlim=(SHOWN[0], SHOWN[-1]),
            ylabel="early response\n(÷ mean rate)",
        )
        b.set_xticks(ticks, 2**ticks)
        for y, label, color in [(0.97, "in-port", orange), (0.87, "post-exit", green)]:
            b.text(
                0.97, y, label, color=color, va="top", ha="right", transform=b.transAxes
            )
        body = df[(df.source == "body speed") & (df.what == "increase")]
        values = body.pivot(index="mouse", columns="model", values="value").loc[
            mice, MODELS[:3]
        ]
        mouse_points(c, np.arange(3), values, mice, green)
        c.set(
            xlim=(-0.5, 2.5), ylabel="increase, post-exit\nminus in-port (÷ mean rate)"
        )
        c.set_xticks(range(3), ["no speed", "matched\nspeed", "speed\nin fit"])
        for j, source in enumerate(["body speed", "movement time"]):
            g = df[df.source == source]
            subjects = sorted(g.mouse.unique())
            for k, (what, color) in enumerate(
                [("slope in-port", orange), ("slope post-exit", green)]
            ):
                values = g[g.what == what].set_index("mouse").loc[subjects, "value"]
                mouse_points(d, 2.4 * j + k, values, subjects, color)
        d.set(xlim=(-0.6, 4.0), ylabel="response change for\na doubling of speed")
        d.set_xticks(
            [0.5, 2.9],
            ["body speed\nat the flash", "speed of the trial\n(1 ÷ movement time)"],
        )
        for ax in (c, d):
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        fig.savefig(root / "body_speed.svg", bbox_inches="tight")
        fig.savefig(root / "body_speed.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def synthetic(seed):
    """Increase (no speed, matched, in fit) and slopes when the period, or only speed, sets the response."""
    rng = np.random.default_rng(seed)
    n, time = 6000, np.arange(-40, 120)
    trial = np.repeat(np.arange(n // 4), 4)
    rate = rng.choice([4, 8, 12, 16, 20], n // 4)[trial].astype(float)
    side = np.where(rng.random(n // 4)[trial] < 0.15 + 0.7 * (rate - 4) / 16, 1, -1)
    post = rng.random(n) < 0.35
    exit_ms = np.where(post, rng.uniform(0, 160, n), rng.uniform(-480, -40, n))
    elapsed = exit_ms + rng.uniform(500, 900, n // 4)[trial]
    speed = 4.5 + 1.5 * post + 0.9 * rng.standard_normal(n)
    flash = (rng.random(n) < 0.35).astype(float)
    events = np.column_stack(
        [trial % 3, trial, post, np.full(n, 3), flash, flash, exit_ms, elapsed]
    )
    base = 1 + speed[:, None] / 5 * np.exp(
        -((exit_ms[:, None] + time - 40) ** 2) / 3000
    )
    bump = BUMP
    out = []
    for size in (0.3 + 0.6 * post, 0.3 * (speed - 3)):
        y = base + (flash * size)[:, None] * bump
        halves = np.array([[y + 0.5 * rng.standard_normal(y.shape) for _ in "ab"]])
        halves -= halves[..., :40].mean(-1, keepdims=True)
        ones = np.ones(n)
        got = analyze(events, y, halves, ones, side, rate, speed, 0, rng)
        out.append(
            [got[m][0, 1:3].mean() - got[m][0, 0] for m in MODELS[:3]]
            + got["slopes"][0, 3:5].tolist()
        )
    return out


def demo(pool):
    period, speed = np.mean(pool.map(synthetic, range(16)), 0).round(2)
    print("demo, increase for", MODELS[:3], "and slopes in-port, post-exit")
    print(
        "  only the period matters:",
        period.tolist(),
        " only speed matters:",
        speed.tolist(),
    )
    # The window keeps `KEEP` of the bump peak.
    assert (np.abs(period - KEEP * np.array([0.6, 0.6, 0.6, 0, 0])) < 0.06).all()
    assert (
        speed[0] > 0.35 * KEEP
        and np.abs(speed[1:3]).max() < 0.06
        and np.abs(speed[3:] - KEEP * 0.3).max() < 0.04
    )


def run(root):
    files = [root / "sessions" / f"{s}.npz" for s in SESSIONS]
    mice = sorted({f.stem[:6] for f in files})
    with Pool(4) as pool:
        demo(pool)
        jobs = [(m, [f for f in files if f.stem.startswith(m)]) for m in mice]
        done = pool.map(mouse_job, [(*j, MIN_SLOTS, False, "units") for j in jobs])
        df = report(done)
        df.to_csv(root / "body_speed.csv", index=False)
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
