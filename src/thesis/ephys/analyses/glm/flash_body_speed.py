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
  flow). 21 sessions of 3 mice; GRB006 has no bottom view. The body is seen, the
  head is not.
- movement time of the trial, center exit to side port entry: 30 sessions, 4 mice.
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

Measure: early response, +-5 ms around the post-exit peak; one half of the units
sets the peak time, the other half is measured.
Sampling unit: the mouse. Intervals of one mouse resample trials (`DRAWS`) and do
the matching again each time.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t

from thesis.ephys.analyses.glm.flash_exit_approach import STEPS, dummies, load
from thesis.ephys.analyses.glm.flash_turn_side import PERIODS, N, design, measures
from thesis.plotting import FIGURE_STYLE, PERIOD_COLORS, REFERENCE_COLOR, mouse_marker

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


def analyze(events, halves, weights, side, rate, speed, draws, rng, models=MODELS):
    """Return for each model: draw x (in-port, post left, post right, slope in-port, slope post)."""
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
            v = matched(w, flash, post, speed) if m == "matched speed" else w
            xw = x * v[:, None]
            pinv = np.linalg.pinv(xw.T @ x, rcond=1e-9, hermitian=True) @ xw.T
            out = []
            for pair in halves if d == 0 else halves[[d % len(halves)]]:
                beta = [pinv @ h for h in pair]
                steps = [b[: 2 * N].reshape(2, N, -1) for b in beta]
                for a in (0, 1):
                    got = measures(steps[a], steps[1 - a])[0][0]
                    late = steps[a][:, PERIODS["post-exit"]].mean((0, 1))
                    at = 55 + late[55:100].argmax()
                    slope = (
                        beta[1 - a][-2:, at - 5 : at + 6].mean(1)
                        if m == "slopes"
                        else [0, 0]
                    )
                    after = got[:, PERIODS["post-exit"]].mean(1)
                    out.append([got[:, PERIODS["in-port"]].mean(), *after, *slope])
            values[m].append(np.mean(out, 0))
    return {m: np.array(v) for m, v in values.items()}


def by_speed(events, whole, weights, speed, draws, rng):
    """Return flash - empty slot (draw x period x speed bin) in the early window, no model."""
    flash, post = events[:, 4] == 1, events[:, 6] >= 0
    mean = [
        np.average(
            whole[post & (flash == f)], axis=0, weights=weights[post & (flash == f)]
        )
        for f in (1, 0)
    ]
    at = 55 + (mean[0] - mean[1])[55:100].argmax()
    y = whole[:, at - 5 : at + 6].mean(1)
    ids = np.unique(events[:, 0] * 1e5 + events[:, 1], return_inverse=True)[1]
    ok = (speed >= SHOWN[0]) & (speed < SHOWN[-1])
    cell = (np.digitize(speed, SHOWN) - 1) * 4 + post * 2 + flash
    n, size = 4 * (len(SHOWN) - 1), ids.max() + 1
    out = []
    for d in range(draws + 1):
        w = weights * (
            np.bincount(rng.integers(size, size=size), minlength=size)[ids] if d else 1
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.bincount(cell[ok], (w * y)[ok], n) / np.bincount(cell[ok], w[ok], n)
        m = m.reshape(-1, 2, 2)
        out.append((m[..., 1] - m[..., 0]).T)
    counts = np.bincount(cell[ok & flash], minlength=n).reshape(-1, 2, 2)[..., 1].T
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
    mouse, files = args
    rng = np.random.default_rng(int(mouse[3:]))
    events, whole, halves, weights = load(files, rng)
    side, rate, speed, fast, check = [], [], [], [], []
    for i, f in enumerate(files):
        number = events[events[:, 0] == i, 1]
        lookup = {
            int(a): b for a, *b in np.load(f.parents[1] / "sides" / f"{f.stem}.npy")
        }
        s, r = np.array([lookup[int(n)] for n in number]).T
        duration = dict(np.load(f.parents[1] / "movetime" / f"{f.stem}.npy"))
        e = np.load(f)["events"][:, 5]
        one = read_speed(f)
        side.append(s)
        rate.append(r)
        fast.append([-np.log2(duration[n]) for n in number])
        speed.append(one[(e >= STEPS[0]) & (e < STEPS[-1])])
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
            halves[:, :, used],
            weights[used],
            side[used],
            rate[used],
            fast[used],
            DRAWS,
            rng,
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
            halves[:, :, k],
            weights[k],
            side[k],
            rate[k],
            speed[k],
            DRAWS,
            rng,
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
        tuning = by_speed(events[k], whole[k], weights[k], speed[k], DRAWS, rng)
    return mouse, info, done, curve, tuning


def report(done):
    rows = []
    for mouse, info, result, *_ in done:
        print(mouse, info)
        for source, models in result.items():
            for m, v in models.items():
                port, left, right, slope_in, slope_post = v.T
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
                            *np.percentile(x[1:], [2.5, 97.5]),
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
    style = {
        "font.size": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
    video = [r for r in done if r[4] is not None]
    with plt.rc_context({**FIGURE_STYLE, **style}):
        fig = plt.figure(figsize=(15.5, 7.6))
        grid = fig.add_gridspec(
            2, 3, left=0.065, right=0.64, bottom=0.12, top=0.93, hspace=0.45, wspace=0.3
        )
        top = [fig.add_subplot(grid[0, i]) for i in range(3)]
        low = [fig.add_subplot(grid[1, i]) for i in range(3)]
        last = [fig.add_axes([0.72, y, 0.265, 0.327]) for y in (0.603, 0.12)]
        for letter, ax in zip("abcdefgh", [*top, *low, *last]):
            ax.text(
                -0.2, 1.06, letter, transform=ax.transAxes, weight="bold", fontsize=17
            )
        ticks = np.arange(3, 10, 2)
        for i, (mouse, _, _, curve, (tuning, counts)) in enumerate(video):
            marker = mouse_marker(mouse)
            for before, color in [(True, orange), (False, green)]:
                c = curve[(TIMES[curve.index] < 0) == before]
                x = TIMES[c.index] + 20
                top[i].vlines(x, c[0.25], c[0.75], color=color, lw=1.3)
                top[i].plot(x, c[0.5], marker, color=color, ls="-", ms=5, lw=1.6)
                j = int(not before)
                ok = counts[j] >= 8
                mid = SHOWN[:-1] + 0.5 + (0.06 if j else -0.06)
                lo, hi = np.nanpercentile(tuning[1:, j], [2.5, 97.5], axis=0)
                low[i].vlines(mid[ok], lo[ok], hi[ok], color=color, lw=1.2)
                low[i].plot(
                    mid[ok], tuning[0, j][ok], marker, color=color, ls="-", ms=7, lw=1.6
                )
            top[i].axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            low[i].axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            top[i].set_title(mouse, fontsize=15)
            top[i].set(
                xlabel="time from exit (ms)",
                xlim=(-490, 370),
                xticks=[-400, -200, 0, 200],
            )
            top[i].set_yticks(ticks, 2**ticks)
            low[i].set(xlabel="body speed (pixels/s)", xlim=(SHOWN[0], SHOWN[-1]))
            low[i].set_xticks(ticks, 2**ticks)
        for row in (top, low):
            lims = np.array([ax.get_ylim() for ax in row])
            for ax in row:
                ax.set_ylim(lims[:, 0].min(), lims[:, 1].max())
        top[0].set_ylabel("body speed (pixels/s)\nmedian, quartiles")
        low[0].set_ylabel("early response\n(÷ mean rate)")
        top[0].text(
            0.03,
            0.97,
            "in-port",
            color=orange,
            weight="bold",
            va="top",
            transform=top[0].transAxes,
        )
        top[0].text(
            0.03,
            0.85,
            "post-exit",
            color=green,
            weight="bold",
            va="top",
            transform=top[0].transAxes,
        )
        body = df[df.source == "body speed"]
        for i, (mouse, *_) in enumerate(video):
            g = (
                body[(body.mouse == mouse) & (body.what == "increase")]
                .set_index("model")
                .loc[MODELS[:3]]
            )
            x = np.arange(3) + (i - 1) * 0.2
            last[0].vlines(x, g.lo, g.hi, color=green, lw=1.3)
            last[0].plot(x, g.value, mouse_marker(mouse), color=green, ms=9)
        last[0].set(
            xlim=(-0.5, 2.5), ylabel="increase, post-exit\n- in-port (÷ mean rate)"
        )
        last[0].set_xticks(range(3), ["no speed", "matched\nspeed", "speed\nin fit"])
        for j, (source, n) in enumerate([("body speed", 3), ("movement time", 4)]):
            for k, (what, color) in enumerate(
                [("slope in-port", orange), ("slope post-exit", green)]
            ):
                g = df[(df.source == source) & (df.what == what)]
                x = 2.4 * j + k + (np.arange(n) - (n - 1) / 2) * 0.19
                last[1].vlines(x, g.lo, g.hi, color=color, lw=1.3)
                for a, r in zip(x, g.itertuples()):
                    last[1].plot(a, r.value, mouse_marker(r.mouse), color=color, ms=8)
        last[1].set(xlim=(-0.6, 4.0), ylabel="response change for\na doubling of speed")
        last[1].set_xticks(
            [0.5, 2.9],
            ["body speed\nat the flash", "speed of the trial\n(1 ÷ movement time)"],
        )
        for ax in last:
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
    bump = np.exp(-((time - 30) ** 2) / 50)
    out = []
    for size in (0.3 + 0.6 * post, 0.3 * (speed - 3)):
        y = base + (flash * size)[:, None] * bump
        halves = np.array([[y + 0.5 * rng.standard_normal(y.shape) for _ in "ab"]])
        halves -= halves[..., :40].mean(-1, keepdims=True)
        got = analyze(events, halves, np.ones(n), side, rate, speed, 0, rng)
        out.append(
            [got[m][0, 1:3].mean() - got[m][0, 0] for m in MODELS[:3]]
            + got["slopes"][0, 3:].tolist()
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
    # The mean over 11 ms keeps 0.86 of the peak.
    assert (np.abs(period - 0.86 * np.array([0.6, 0.6, 0.6, 0, 0])) < 0.06).all()
    assert (
        speed[0] > 0.3
        and np.abs(speed[1:3]).max() < 0.06
        and np.abs(speed[3:] - 0.86 * 0.3).max() < 0.04
    )


def run(root):
    files = sorted((root / "sessions").glob("GRB*.npz"))
    mice = sorted({f.stem[:6] for f in files})
    with Pool(4) as pool:
        demo(pool)
        done = pool.map(
            mouse_job, [(m, [f for f in files if f.stem.startswith(m)]) for m in mice]
        )
    df = report(done)
    df.to_csv(root / "body_speed.csv", index=False)
    plot(root, done, df)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
