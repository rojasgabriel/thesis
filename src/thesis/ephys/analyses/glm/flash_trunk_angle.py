"""Does the trunk angle explain the larger post-exit flash response of left turns?

If the response depends on where the body points, flashes of left and right turns
with the same trunk angle should have the same response.

Comparison: left against right choices, flashes 0 to 160 ms after the center exit.
Data, units, weights and the subtraction of empty flash slots: `flash_turn_side`.
Only events with a synchronized bottom-view frame within 8 ms are used, so GRB006
(no bottom view) is out. Head angle is not used: the head is hidden at these times.

Trunk angle: from the tail base to the body middle in the image (DeepLabCut
iteration 8, likelihood > 0.4), at the time of the flash or the empty slot. 0 =
toward the ports, positive = toward the left port of the mouse (mirrored view).

Estimates, all on the same events, all with flash rate and time in the trial:
- same flash rate: no pose, the reference.
- matched angle: in each cell (15 deg of angle x 80 ms from the exit) left and right
  events get the same total weight, for flashes and empty slots apart. Cells with
  one side only are out.
- angle in the fit: angle bins, alone and x flash.
- angle and position: also the body middle (x, y, linear and squared).
- slope: response change for 30 deg of angle at the same side.

Measure: early response, +-5 ms around the post-exit peak; one half of the units
sets the peak time, the other half is measured.
Sampling unit: the mouse. Intervals of one mouse resample trials (`DRAWS`) and
do the matching again each time.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from thesis.ephys.analyses.glm.flash_exit_approach import STEPS, dummies, load
from thesis.ephys.analyses.glm.flash_turn_side import PERIODS, N, design, measures
from thesis.plotting import FIGURE_STYLE, PERIOD_COLORS, REFERENCE_COLOR, mouse_marker

DRAWS = 1000
ANGLE_BIN = 15
MODELS = ["same flash rate", "matched angle", "angle in the fit", "angle and position"]
WIDE = np.array([-75, -45, -15, 15, 45, 75])
TIMES = np.arange(-40, 361, 40)


def matched(weights, flash, side, angle, exit_ms):
    """Return weights that give both sides the same total in every cell."""
    cell = np.floor(angle / ANGLE_BIN) * 100 + exit_ms // 80 * 10 + flash
    ids = np.unique(cell, return_inverse=True)[1]
    total = np.array([np.bincount(ids, weights * (side == s)) for s in (-1, 1)])
    other = total[(side < 0).astype(int), ids]
    return weights * other / np.maximum(total.sum(0)[ids], 1e-9)


def pose_terms(events, pose, weights, name):
    """Return the pose columns of one model, alone and x flash (centered)."""
    flash, (angle, x, y) = events[:, 4], pose.T
    if name == "slope":
        terms = [angle[:, None] / 30]
    elif name in MODELS[2:]:
        terms = [dummies(np.clip(angle // ANGLE_BIN, -6, 6))]
        if name == "angle and position":
            z = np.column_stack([(x - x.mean()) / x.std(), (y - y.mean()) / y.std()])
            terms.append(np.hstack([z, z**2]))
    else:
        return np.empty((len(events), 0))
    d = np.hstack(terms)
    on = flash * weights
    return np.hstack([d, (d - on @ d / on.sum()) * flash[:, None]])


def analyze(events, halves, weights, side, rate, pose, draws, rng):
    """Return, for each model, the early response (draw x side) and the slope (draw)."""
    ids = np.unique(events[:, 0] * 1e5 + events[:, 1], return_inverse=True)[1]
    by_session = [np.unique(ids[events[:, 0] == s]) for s in np.unique(events[:, 0])]
    flash, exit_ms, angle = events[:, 4], events[:, 6], pose[:, 0]
    designs = {
        name: np.hstack(
            [
                design(events, side, rate, weights, True),
                pose_terms(events, pose, weights, name),
            ]
        )
        for name in [*MODELS, "slope"]
    }
    values = {name: [] for name in designs}
    for d in range(draws + 1):
        w = weights
        if d:
            copies = np.zeros(ids.max() + 1)
            for k in by_session:
                np.add.at(copies, rng.choice(k, len(k)), 1)
            w = weights * copies[ids]
        for name, x in designs.items():
            v = (
                matched(w, flash, side, angle, exit_ms)
                if name == "matched angle"
                else w
            )
            xw = x * v[:, None]
            pinv = np.linalg.pinv(xw.T @ x, rcond=1e-9, hermitian=True) @ xw.T
            out = []
            for pair in halves if d == 0 else halves[[d % len(halves)]]:
                beta = [pinv @ h for h in pair]
                for a in (0, 1):
                    got, peak = measures(
                        beta[a][: 2 * N].reshape(2, N, -1),
                        beta[1 - a][: 2 * N].reshape(2, N, -1),
                    )
                    if name == "slope":
                        at = int(
                            beta[a][: 2 * N]
                            .reshape(2, N, -1)[:, PERIODS["post-exit"]]
                            .mean((0, 1))[55:100]
                            .argmax()
                        )
                        out.append(
                            np.repeat(beta[1 - a][-1, 50 + at : 61 + at].mean(), 2)
                        )
                    else:
                        out.append(got[0][:, PERIODS["post-exit"]].mean(1))
            values[name].append(np.mean(out, 0))
    return {name: np.array(v) for name, v in values.items()}


def by_angle(events, whole, weights, side, angle, draws, rng):
    """Return flash - empty slot (draw x side x angle bin) in the early window, no model."""
    flash = events[:, 4] == 1
    mean = [
        np.average(whole[flash == f], axis=0, weights=weights[flash == f])
        for f in (1, 0)
    ]
    at = 55 + (mean[0] - mean[1])[55:100].argmax()
    y = whole[:, at - 5 : at + 6].mean(1)
    ids = np.unique(events[:, 0] * 1e5 + events[:, 1], return_inverse=True)[1]
    cell = (np.digitize(angle, WIDE) - 1) * 4 + (side > 0) * 2 + flash
    ok = (angle >= WIDE[0]) & (angle < WIDE[-1])
    n = 4 * (len(WIDE) - 1)
    out = []
    for d in range(draws + 1):
        w = weights * (
            np.bincount(
                rng.integers(ids.max() + 1, size=ids.max() + 1), minlength=ids.max() + 1
            )[ids]
            if d
            else 1
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            m = np.bincount(cell[ok], (w * y)[ok], n) / np.bincount(cell[ok], w[ok], n)
        m = m.reshape(-1, 2, 2)
        out.append((m[..., 1] - m[..., 0]).T)
    return np.array(out), np.bincount(cell[ok & flash], minlength=n).reshape(-1, 2, 2)[
        ..., 1
    ].T


def read_pose(f):
    """Return angle, x and y of the trunk for every event of the session (NaN: no pose)."""
    folder = f.parents[1] / "pose"
    p = pd.read_csv(
        next(folder.glob(f"{f.stem}DLC*.csv")), header=[0, 1, 2], index_col=0
    )
    p.columns = p.columns.droplevel(0)
    z = np.load(folder / f"{f.stem}_index.npz")
    k = z["index"][:, z["index"].shape[1] // 2]
    body, tail = (p[q][["x", "y"]].to_numpy()[k] for q in ("body_mid", "tail_base"))
    good = np.all(
        [p[q]["likelihood"].to_numpy()[k] > 0.4 for q in ("body_mid", "tail_base")], 0
    )
    angle = np.degrees(np.arctan2(body[:, 0] - tail[:, 0], tail[:, 1] - body[:, 1]))
    out = np.full((len(np.load(f)["events"]), 3), np.nan)
    out[z["row"][good]] = np.column_stack([angle, body])[good]
    return out


def mouse_job(args):
    mouse, files = args
    rng = np.random.default_rng(int(mouse[3:]))
    events, whole, halves, weights = load(files, rng)
    side, rate, pose = [], [], []
    for i, f in enumerate(files):
        lookup = {
            int(a): b for a, *b in np.load(f.parents[1] / "sides" / f"{f.stem}.npy")
        }
        s, r = np.array([lookup[int(n)] for n in events[events[:, 0] == i, 1]]).T
        e = np.load(f)["events"][:, 5]
        side.append(s)
        rate.append(r)
        pose.append(read_pose(f)[(e >= STEPS[0]) & (e < STEPS[-1])])
    side, rate, pose = np.concatenate(side), np.concatenate(rate), np.concatenate(pose)
    seen = np.isfinite(pose[:, 0])
    # Angle by time from the exit: one value for each trial and bin.
    table = pd.DataFrame(
        dict(
            trial=events[:, 0] * 1e5 + events[:, 1],
            side=side,
            angle=pose[:, 0],
            bin=np.digitize(events[:, 6], TIMES) - 1,
        )
    )[seen]
    table = table.groupby(["trial", "side", "bin"]).angle.mean().reset_index()
    curve = (
        table.groupby(["side", "bin"]).angle.agg(["mean", "sem", "size"]).reset_index()
    )
    late = (events[:, 6] >= 0) & (events[:, 6] < 160)
    k = late & seen
    flash = events[:, 4] == 1
    w = matched(weights[k], events[k, 4], side[k], pose[k, 0], events[k, 6])
    info = {
        "sessions": len(files),
        "post-exit flashes": int((late & flash).sum()),
        "with pose": int((k & flash).sum()),
    }
    for label, s in [("left", -1), ("right", 1)]:
        g = flash[k] & (side[k] == s)
        info[f"{label}: flashes"] = int(g.sum())
        info[f"{label}: effective n matched"] = int(w[g].sum() ** 2 / (w[g] ** 2).sum())
        info[f"{label}: angle before"] = round(
            float(np.average(pose[k, 0][g], weights=weights[k][g])), 1
        )
        info[f"{label}: angle matched"] = round(
            float(np.average(pose[k, 0][g], weights=w[g])), 1
        )
    result = analyze(
        events[k], halves[:, :, k], weights[k], side[k], rate[k], pose[k], DRAWS, rng
    )
    return (
        mouse,
        info,
        curve,
        result,
        by_angle(events[k], whole[k], weights[k], side[k], pose[k, 0], DRAWS, rng),
    )


def report(done):
    rows = []
    for mouse, info, _, result, _ in done:
        print(mouse, info)
        for name, v in result.items():
            items = {
                "left": v[:, 0],
                "right": v[:, 1],
                "left - right": v[:, 0] - v[:, 1],
            }
            for what, x in (
                items.items() if name != "slope" else [("per 30 deg", v[:, 0])]
            ):
                rows.append(
                    [mouse, name, what, x[0], *np.percentile(x[1:], [2.5, 97.5])]
                )
            if name in MODELS[1:]:
                x = np.subtract(*v.T) - np.subtract(*result[MODELS[0]].T)
                rows.append(
                    [
                        mouse,
                        name,
                        "change of left - right",
                        x[0],
                        *np.percentile(x[1:], [2.5, 97.5]),
                    ]
                )
    df = pd.DataFrame(rows, columns="mouse model what value lo hi".split())
    for key, g in df.groupby(["model", "what"], sort=False):
        d = g.value
        ci = np.round([d.mean(), *t.interval(0.95, len(d) - 1, d.mean(), d.sem())], 2)
        print(
            " | ".join(key),
            ci,
            " ",
            "  ".join(
                f"{r.mouse} {r.value:.2f} [{r.lo:.2f}, {r.hi:.2f}]"
                for r in g.itertuples()
            ),
        )
    return df


def plot(root, done, df):
    green = list(PERIOD_COLORS.values())[1]
    style = {
        "font.size": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    }
    with plt.rc_context({**FIGURE_STYLE, **style}):
        fig = plt.figure(figsize=(15.5, 7.6))
        grid = fig.add_gridspec(
            2, 3, left=0.07, right=0.66, bottom=0.12, top=0.93, hspace=0.45, wspace=0.3
        )
        top = [fig.add_subplot(grid[0, i]) for i in range(3)]
        low = [fig.add_subplot(grid[1, i]) for i in range(3)]
        last = fig.add_axes([0.735, 0.12, 0.25, 0.81])
        for letter, ax in zip("abcdefg", [*top, *low, last]):
            ax.text(
                -0.2,
                1.06 if ax is not last else 1.025,
                letter,
                transform=ax.transAxes,
                weight="bold",
                fontsize=17,
            )
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        for i, (mouse, _, curve, _, (tuning, counts)) in enumerate(done):
            marker = mouse_marker(mouse)
            for s, ls, fill in [(-1, "-", green), (1, ":", "white")]:
                c = curve[
                    (curve.side == s)
                    & (curve["size"] >= 10)
                    & curve.bin.between(0, len(TIMES) - 2)
                ]
                top[i].errorbar(
                    TIMES[c.bin] + 20,
                    c["mean"],
                    1.96 * c["sem"],
                    color=green,
                    ls=ls,
                    marker=marker,
                    mfc=fill,
                    ms=6,
                    lw=1.6,
                    elinewidth=1.1,
                )
                j = int(s > 0)
                ok = counts[j] >= 8
                mid = (WIDE[:-1] + WIDE[1:]) / 2 + 3 * s
                lo, hi = np.nanpercentile(tuning[1:, j], [2.5, 97.5], axis=0)
                low[i].vlines(mid[ok], lo[ok], hi[ok], color=green, lw=1.1)
                low[i].plot(
                    mid[ok],
                    tuning[0, j][ok],
                    marker,
                    color=green,
                    ls=ls,
                    mfc=fill,
                    ms=7,
                    lw=1.6,
                )
            top[i].axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            top[i].set_title(mouse, fontsize=15)
            top[i].set(
                xlabel="time from exit (ms)", xlim=(-40, 360), xticks=[0, 100, 200, 300]
            )
            low[i].set(
                xlabel="trunk angle at the flash (°)",
                xlim=(-75, 75),
                xticks=[-60, -30, 0, 30, 60],
            )
        for row in (top, low):
            lims = np.array([ax.get_ylim() for ax in row])
            for ax in row:
                ax.set_ylim(lims[:, 0].min(), lims[:, 1].max())
        top[0].set_ylabel("trunk angle (°)\nright port ← → left port")
        low[0].set_ylabel("early response, 0-160 ms\n(÷ mean rate)")
        top[0].text(
            0.14,
            0.99,
            "left turn: filled\nright turn: open",
            color=green,
            weight="bold",
            va="top",
            transform=top[0].transAxes,
            fontsize=13,
        )
        for i, (mouse, *_) in enumerate(done):
            g = (
                df[(df.mouse == mouse) & (df.what == "left - right")]
                .set_index("model")
                .loc[MODELS]
            )
            x = np.arange(len(MODELS)) + (i - (len(done) - 1) / 2) * 0.2
            last.vlines(x, g.lo, g.hi, color=green, lw=1.3)
            last.plot(x, g.value, mouse_marker(mouse), color=green, ms=9)
        last.set(
            xlim=(-0.5, len(MODELS) - 0.5),
            ylabel="early response, left - right turn (÷ mean rate)",
        )
        last.set_xticks(
            range(len(MODELS)),
            ["no pose", "matched\nangle", "angle\nin fit", "angle,\nposition"],
        )
        fig.savefig(root / "trunk_angle.svg", bbox_inches="tight")
        fig.savefig(root / "trunk_angle.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def synthetic(seed):
    """Left - right of every model when the side, or only the angle, sets the response."""
    rng = np.random.default_rng(seed)
    n, time = 4000, np.arange(-40, 120)
    trial = np.repeat(np.arange(n // 4), 4)
    rate = rng.choice([4, 8, 12, 16, 20], n // 4)[trial].astype(float)
    side = np.where(rng.random(n // 4)[trial] < 0.15 + 0.7 * (rate - 4) / 16, 1, -1)
    exit_ms = rng.uniform(0, 160, n)
    elapsed = exit_ms + rng.uniform(300, 900, n // 4)[trial]
    angle = -20.0 * side * exit_ms / 160 - 8 * side + 22 * rng.standard_normal(n)
    pose = np.column_stack(
        [
            angle,
            300 + angle + 10 * rng.standard_normal(n),
            200 + 10 * rng.standard_normal(n),
        ]
    )
    flash = (rng.random(n) < 0.35).astype(float)
    events = np.column_stack(
        [trial % 3, trial, np.ones(n), np.full(n, 3), flash, flash, exit_ms, elapsed]
    )
    base = 1 + (1 + (side < 0))[:, None] * np.exp(
        -((exit_ms[:, None] + time - 40) ** 2) / 3000
    )
    bump = np.exp(-((time - 30) ** 2) / 50)
    out = []
    for size in (0.4 + 0.5 * (side < 0), 0.8 + 0.3 * angle / 30):
        y = base + (flash * size)[:, None] * bump
        halves = np.array([[y + 0.5 * rng.standard_normal(y.shape) for _ in "ab"]])
        halves -= halves[..., :40].mean(-1, keepdims=True)
        got = analyze(events, halves, np.ones(n), side, rate, pose, 0, rng)
        out.append([np.subtract(*got[m][0]) for m in MODELS] + [got["slope"][0, 0]])
    return out


def demo(pool):
    side, angle = np.mean(pool.map(synthetic, range(16)), 0).round(2)
    print("demo, left - right for", MODELS, "and slope")
    print(
        "  only the side matters:",
        side.tolist(),
        " only the angle matters:",
        angle.tolist(),
    )
    # The mean over 11 ms keeps 0.86 of the peak.
    assert (np.abs(side - 0.86 * np.array([0.5, 0.5, 0.5, 0.5, 0])) < 0.06).all()
    assert (
        angle[0] > 0.15
        and np.abs(angle[1:4]).max() < 0.06
        and abs(angle[4] - 0.86 * 0.3) < 0.04
    )


def run(root):
    files = [
        f
        for f in sorted((root / "sessions").glob("GRB*.npz"))
        if list((root / "pose").glob(f"{f.stem}DLC*.csv"))
    ]
    mice = sorted({f.stem[:6] for f in files})
    with Pool(4) as pool:
        demo(pool)
        done = pool.map(
            mouse_job, [(m, [f for f in files if f.stem.startswith(m)]) for m in mice]
        )
    df = report(done)
    df.to_csv(root / "trunk_angle.csv", index=False)
    plot(root, done, df)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
