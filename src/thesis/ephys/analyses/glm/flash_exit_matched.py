"""How does the flash response change after the center exit, with matched flashes?

Averages only: no regression and no model.

Response: the usual flash peak (`peaks.window_peak`): the mean population firing
within 20 ms of the largest 10 ms bin, found in each group of flashes apart,
minus the 40 ms before the same flashes. The search starts at 20 ms and not at
30 ms, because the post-exit peak is at about 25-35 ms; the result with the
usual 30 ms is printed too. The peak time is printed next to it: a sharp peak can
be much taller and still have a similar mean over the window. The pre-flash
baseline itself is higher after the exit than before the first flash; this
analysis does not ask why.

Comparisons:
- exit: post-exit (0 to 160 ms from the exit) against in-port flashes (-480 to
  -40 ms), all flashes, at the same time in the trial (100 ms steps), and at the
  same body speed (half a doubling; `flash_body_speed`, not for GRB006).
- turn side: left against right choices at the same time from the exit (40 ms
  steps), then also at the same flash rate, because fast trains are rewarded on
  the right. In-port flashes are the control.

Matching: flashes are compared only inside a cell = session x gap before the
flash (120, 160, 200-240, >=280 ms) x the matched variables. In every cell both
groups get the same total weight, n1 n2 / (n1 + n2), so a cell counts more when
it has many flashes of both groups. Cells with one group only are out.

Data: `sessions/*.npz` in the directory given as argument (30 visual
discrimination sessions, stable units of both signs, >=2 spikes/s, each divided
by its mean rate; nonfirst flashes with a gap of >=120 ms and a complete -40 to
120 ms window before the response entry). Sampling unit: the mouse. Intervals of
one mouse resample the trials of each session (`DRAWS`) and match again.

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

from thesis.ephys.analyses.glm.flash_body_speed import BIN, SHOWN, read_speed
from thesis.ephys.analyses.glm.peaks import window_peak
from thesis.plotting import (
    OBSERVED_COLOR,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    mouse_marker,
)

STEPS = np.arange(-480, 361, 40)
CENTERS = STEPS[:-1] + 20
BIN_MS = np.arange(-35, 120, 10)  # centers of the 10 ms bins
STARTS = {"": 20, ", search from 30 ms": 30}  # start of the peak search
DRAWS = 1000
EXIT = ["all flashes", "same time in trial", "same body speed"]
SIDE = ["same time from exit", "and same flash rate"]


def balance(cell, group, weight):
    """Return weights that give both groups the same total in every cell."""
    ids = np.unique(cell, axis=0, return_inverse=True)[1].ravel()
    total = np.array([np.bincount(ids, weight * (group == g)) for g in (0, 1)])
    other = total[1 - group.astype(int), ids]
    return weight * other / np.maximum(total.sum(0)[ids], 1e-12)


def load(files):
    """Return one row per event and its population trace minus the pre-flash firing."""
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
                    elapsed=e[:, 6] // 100,
                    right=(side > 0).astype(int),
                    rate=rate,
                    speed=read_speed(f),
                    weight=float(len(d["rate"])),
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
    on = e.used & e.flash
    out = {
        EXIT[0]: (on, "post", []),
        EXIT[1]: (on, "post", ["elapsed"]),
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
    binned = z.reshape(len(z), -1, 10).mean(-1)
    ids = np.unique(e.session * 1e5 + e.trial, return_inverse=True)[1]
    by_session = [np.unique(ids[e.session == s]) for s in e.session.unique()]
    copies = np.ones((draws + 1, ids.max() + 1))
    for d in range(1, draws + 1):
        copies[d] = 0
        for k in by_session:
            np.add.at(copies[d], rng.choice(k, len(k)), 1)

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

    means, traces, info = {}, {}, {}
    empty = e.assign(flash=~e.flash)
    for source, table in [("flash", e), ("empty", empty)]:
        for name, (mask, by, extra) in comparisons(table).items():
            rows = np.flatnonzero(mask)
            cell = e.loc[rows, ["session", "gap", *extra]].to_numpy(float)
            group = e.loc[rows, by].to_numpy()
            base = e.weight.to_numpy()[rows]
            values, shapes = {k: [] for k in STARTS}, []
            for c in copies:
                w = balance(cell, group, base * c[ids[rows]])
                trace = average(rows, group, 2, w, binned)
                for k, start in STARTS.items():
                    values[k].append(window_peak(trace, BIN_MS, start_ms=start))
                if source == "flash" and len(shapes) <= 300:
                    shapes.append(average(rows, group, 2, w, z))
            for k, v in values.items():
                means[source, name + k] = np.array(v)
            if source == "flash":
                traces[name] = np.array(shapes)
                w = balance(cell, group, base)
                fine = gaussian_filter1d(shapes[0], 2, axis=-1)[:, 60:]
                info[f"{name}: peak, ms"] = (fine.argmax(1) + 20).tolist()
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
    curves = {}
    n = len(CENTERS)
    for name, mask, group, size in [
        ("time", e.flash, e.step, n),
        ("time, side", e.flash, e.step + n * e.right, 2 * n),
        (
            "speed",
            e.flash & e.used & (e.speed >= SHOWN[0]) & (e.speed < SHOWN[-1]),
            (np.digitize(e.speed, SHOWN) - 1) + (len(SHOWN) - 1) * e.post,
            2 * (len(SHOWN) - 1),
        ),
    ]:
        rows = np.flatnonzero(mask)
        group = np.asarray(group)[rows]
        base = e.weight.to_numpy()[rows]
        values = [
            window_peak(
                average(rows, group, size, base * c[ids[rows]], binned),
                BIN_MS,
                start_ms=20,
            )
            for c in copies
        ]
        curves[name] = np.array(values), np.bincount(group, minlength=size)
    return means, traces, curves, info


def mouse_job(args):
    mouse, files = args
    e, z = load(files)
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
                rows.append(
                    [
                        mouse,
                        source,
                        name,
                        what,
                        x[0],
                        *np.nanpercentile(x[1:], [2.5, 97.5]),
                    ]
                )
    df = pd.DataFrame(rows, columns="mouse source name what value lo hi".split())
    for key, g in df.groupby(["source", "name", "what"], sort=False):
        d = g.value
        ci = np.round([d.mean(), *t.interval(0.95, len(d) - 1, d.mean(), d.sem())], 2)
        each = "  ".join(
            f"{r.mouse} {r.value:.2f} [{r.lo:.2f}, {r.hi:.2f}]" for r in g.itertuples()
        )
        print(" | ".join(key), ci, " ", each)
    return df


def panels(shape, size, **grid):
    """Return a slide-size figure whose axes have bold letters and zero lines."""
    fig, axes = plt.subplots(*shape, figsize=size, sharey="row")
    fig.subplots_adjust(**grid)
    for letter, ax in zip("abcdefgh", axes.flat):
        ax.text(-0.14, 1.06, letter, transform=ax.transAxes, weight="bold", fontsize=17)
        ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        ax.tick_params(labelleft=True)
    return fig, axes


def trace(ax, draws, color, ls="-"):
    x = np.arange(-40, 120) + 0.5
    y = gaussian_filter1d(draws, 2, axis=-1)
    ax.fill_between(
        x, *np.nanpercentile(y[1:], [2.5, 97.5], 0), color=color, alpha=0.15, lw=0
    )
    ax.plot(x, y[0], color=color, lw=2.2, ls=ls)
    ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
    ax.set(xlim=(-40, 110), xticks=[0, 50, 100], xlabel="time from flash (ms)")


def points(ax, x, draws, marker, color, **style):
    lo, hi = np.nanpercentile(draws[1:], [2.5, 97.5], axis=0)
    ax.vlines(x, lo, hi, color=color, lw=1.3)
    ax.plot(
        x,
        draws[0],
        marker,
        color=color,
        **{"mfc": "white", "ms": 6, "mew": 1.5, **style},
    )


def over_time(ax):
    ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
    ax.set(
        xlim=(-490, 370),
        xticks=[-400, -200, 0, 200],
        xlabel="flash time from exit (ms)",
    )


def label(ax, text, y, color="black", x=0.03, ha="left"):
    ax.text(
        x, y, text, color=color, va="top", ha=ha, transform=ax.transAxes, fontsize=13
    )


def differences(ax, df, names, ticks, color):
    """Plot the difference of each mouse for each comparison."""
    for i, name in enumerate(names):
        g = df[
            (df.source == "flash") & (df["name"] == name) & (df.what == "difference")
        ]
        x = i + (np.arange(len(g)) - (len(g) - 1) / 2) * 0.17
        ax.vlines(x, g.lo, g.hi, color=color[i], lw=1.3)
        for a, r in zip(x, g.itertuples()):
            ax.plot(a, r.value, mouse_marker(r.mouse), color=color[i], ms=8)
    ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_xticks(range(len(names)), ticks)


def plot(root, done, df):
    orange, green = PERIOD_COLORS.values()
    early = "flash response, ±20 ms\naround peak (÷ mean rate)"
    change = "firing minus pre-flash\n(÷ mean rate)"
    grid = dict(left=0.085, right=0.987, bottom=0.1, top=0.93, hspace=0.45, wspace=0.22)
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = panels((2, 4), (14, 7.6), **grid)
        for i, (mouse, _, traces, curves, *_) in enumerate(done):
            for g, color in enumerate([orange, green]):
                trace(axes[0, i], traces[EXIT[0]][:, g], color)
            axes[0, i].set_title(mouse, fontsize=14)
            points(
                axes[1, i],
                CENTERS,
                curves["time"][0],
                mouse_marker(mouse),
                OBSERVED_COLOR,
            )
            over_time(axes[1, i])
        axes[0, 0].set_ylabel(change)
        axes[1, 0].set_ylabel(early)
        label(axes[0, 0], "in-port", 0.98, orange, 0.98, "right")
        label(axes[0, 0], "post-exit", 0.87, green, 0.98, "right")
        save(fig, root, "matched_exit")

        fig, axes = panels((2, 4), (14, 7.6), **grid)
        for i, (mouse, _, traces, curves, *_) in enumerate(done):
            for g, ls in enumerate(["-", ":"]):
                trace(axes[0, i], traces[f"post-exit, {SIDE[0]}"][:, g], green, ls)
                points(
                    axes[1, i],
                    CENTERS + (4 if g else -4),
                    curves["time, side"][0][:, g * len(CENTERS) :][:, : len(CENTERS)],
                    mouse_marker(mouse),
                    OBSERVED_COLOR,
                    mfc="white" if g else OBSERVED_COLOR,
                    ls=ls,
                    ms=5,
                )
            axes[0, i].set_title(mouse, fontsize=14)
            over_time(axes[1, i])
        axes[0, 0].set_ylabel("post-exit " + change)
        axes[1, 0].set_ylabel(early)
        label(
            axes[0, 0],
            "left turn: solid\nright turn: dotted",
            0.98,
            green,
            0.98,
            "right",
        )
        axes[1, 0].set_ylim(top=1.65)
        label(axes[1, 0], "left turn: filled\nright turn: open", 0.98)
        save(fig, root, "matched_side")

        video = [r for r in done if not r[-1].empty]
        fig, axes = panels((2, 3), (11, 7.6), **{**grid, "left": 0.11})
        ticks = np.arange(3, 10, 2)
        n = len(SHOWN) - 1
        for i, (mouse, _, _, curves, _, speed) in enumerate(video):
            marker = mouse_marker(mouse)
            ax = axes[0, i]
            x = CENTERS[speed.index]
            ax.vlines(x, speed[0.25], speed[0.75], color=OBSERVED_COLOR, lw=1.3)
            ax.plot(x, speed[0.5], marker, color=OBSERVED_COLOR, ls="-", ms=5)
            ax.lines[0].remove()
            over_time(ax)
            ax.set_xlabel("time from exit (ms)")
            ax.set_yticks(ticks, 2**ticks)
            ax.set_ylim(2.8, 7.6)
            ax.set_title(mouse, fontsize=14)
            values, count = curves["speed"]
            for g, color in enumerate([orange, green]):
                k = np.arange(n) + g * n
                k = k[count[k] >= 10]
                x = SHOWN[:-1][k - g * n] + 0.5 + (0.06 if g else -0.06)
                points(
                    axes[1, i], x, values[:, k], marker, color, mfc=color, ls="-", ms=7
                )
            axes[1, i].set(
                xlabel="body speed at the flash (pixels/s)", xlim=(SHOWN[0], SHOWN[-1])
            )
            axes[1, i].set_xticks(ticks, 2**ticks)
        axes[0, 0].set_ylabel("body speed (pixels/s)\nmedian, quartiles")
        axes[1, 0].set_ylabel(early)
        label(axes[1, 0], "post-exit", 0.98, green)
        label(axes[1, 0], "in-port", 0.87, orange)
        save(fig, root, "matched_speed")

        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
        fig.subplots_adjust(left=0.1, right=0.98, bottom=0.2, top=0.9, wspace=0.32)
        for letter, ax in zip("ab", (a, b)):
            ax.text(
                -0.17, 1.05, letter, transform=ax.transAxes, weight="bold", fontsize=17
            )
        differences(
            a,
            df,
            EXIT,
            ["all\nflashes", "same time\nin trial", "same body\nspeed"],
            ["black"] * 3,
        )
        a.set_ylabel("response, post-exit\nminus in-port (÷ mean rate)")
        names = [f"{p}, {s}" for s in SIDE for p in ("in-port", "post-exit")]
        differences(b, df, names, [""] * 4, [orange, green] * 2)
        b.set_xticks([0.5, 2.5], ["same time\nfrom exit", "same time and\nflash rate"])
        b.set_ylabel("response, left minus\nright turn (÷ mean rate)")
        label(b, "in-port", 0.98, orange)
        label(b, "post-exit", 0.88, green)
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
    files = sorted((root / "sessions").glob("*.npz"))
    mice = sorted(
        {f.stem[:6] for f in files}, key=["GRB006", "GRB061", "GRB064", "GRB068"].index
    )
    with Pool(len(mice)) as pool:
        done = pool.map(
            mouse_job, [(m, [f for f in files if f.stem[:6] == m]) for m in mice]
        )
    df = report(done)
    df.to_csv(root / "matched.csv", index=False)
    plot(root, done, df)


if __name__ == "__main__":
    demo() if sys.argv[1] == "--demo" else main(Path(sys.argv[1]))
