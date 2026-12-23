"""Does the in-port build-up of noise correlation follow the flashes or the time in the port?

Data: `<root>/trials/*.npz` from `flash_variability_data` (the analyzed session
of each mouse, `SESSIONS`; units of `fit.analysis_units(..., "all")` with >= 2
spikes/s; raw 10 ms counts from -0.6 to 1.5 s around the first flash).

Noise correlation: counts in 40 ms windows (20 ms steps), across the trials of
one group. In each window, a regression over these trials removes the
intercept, the side, slow drift (trial number and its square), the exit and
response times, the entry time (part 2 only) and the flashes in the 200 ms
before the window end (4 x 50 ms). r = mean Pearson r of the residuals of unit
pairs. Same mean counts: pair weights give the geometric mean count of the two
units the same distribution (half-octave bins) in every window and group. The
correlation uses raw counts, so a constant baseline does not change it.
Exclusions: a trial is out of a window that ends after its center exit, so
late windows hold only the trials with a late exit; a window with fewer than 15
trials in a group is out. A pair is out when its r is not defined (a unit with
no spikes in those trials) in any window of any group, so that every window has
the same pairs; the number of pairs dropped is printed.

Firing: the change from the pre-stimulus rate (-40 to 0 ms before the first
flash, mean of all trials; the shared baseline), divided by the mean rate of
the unit, mean of the units.

1. Port entry against the first flash. Mice enter the port only about 60 ms
   before the first flash, so the only handle is the delay from the entry to
   the first flash. Trials of the shortest and longest thirds of this delay
   (same number of trials), aligned to the port entry; the entry time is not a
   regressor here. If the build-up follows the first flash, r and firing change
   later after the entry in the long-delay trials.
2. Number of flashes against time. In each window and inside each side, the
   trials still in the port split at the median number of flashes so far
   (before the window end; fewer against more flashes; same number of trials),
   aligned to the first flash; the curves are the mean of the two sides. If r
   follows the number of flashes, it is higher with more flashes. Checks: the
   same without the regression (intercept only), each side alone, and only the
   trials with an exit after the last window (the same trials in all windows).
   The change of r with time is given for all trials and for these same
   trials.

Sampling unit: the mouse. The figure shows the mean of the mice (thick), the SEM
between the mice (band) and each mouse (thin).

Run: `uv run python -m thesis.ephys.analyses.glm.correlation_buildup <root>`
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.plotting import (
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_curves,
)

W, STEP, T0, BIN = 0.04, 0.02, -0.6, 0.01  # window, step, first bin, bin width (s)
MIN_TRIALS = 15
# Not a concept color: the second group of each split (long delay, more flashes).
SECOND_COLOR = "#332288"


def residual_r(y, X):
    """y trial x unit, X trial x regressor -> r of the residuals (pairs), mean counts (units)."""
    u, s, _ = np.linalg.svd(X, full_matrices=False)
    u = u[:, s > 1e-8 * s[0]]
    e = y - u @ (u.T @ y)
    c = e.T @ e
    sd = np.sqrt(np.diag(c))
    i, j = np.triu_indices(y.shape[1], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return c[i, j] / (sd[i] * sd[j]), y.mean(0)


def match(level):
    """Weights (window x pair) with one distribution of `level` in every window."""
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.floor(np.log2(level) * 2)
    out = np.zeros(level.shape)
    for v in np.unique(b[np.isfinite(b)]):
        hit = b == v
        n = hit.sum(1, keepdims=True)
        out += hit * np.divide(n.min(), n, out=np.zeros(n.shape), where=n > 0)
    return out


def curves(q, zero, starts, groups, entry_regressor=True, clean=True):
    """r at the same mean counts and firing (group x window).

    zero: alignment time of each trial (s from the first flash); groups: trial
    indices, or a function of the window start that gives them. Also returns the
    number of pairs dropped and of all pairs.
    """
    counts = q["n_first"]
    run = np.concatenate(
        [np.zeros((*counts.shape[:2], 1)), np.cumsum(counts, -1, dtype=float)], -1
    )
    pre = (
        counts[..., int(round((-W - T0) / BIN)) : int(round(-T0 / BIN))].sum(-1).mean(1)
        / W
    )
    ex, rs, en = q["exit_s"], q["response"], q["entry"]
    n, k = len(ex), np.arange(len(ex), dtype=float)
    fl = q["flashes"] - zero[:, None]
    w = int(round(W / BIN))
    R, G, F = [], [], []
    for group in groups:
        for a in starts:
            g = group(a) if callable(group) else group
            z = lambda x: (x - x[g].mean()) / (x[g].std() + 1e-12)  # noqa: E731
            base = [np.ones(n), q["side"], z(k), z(k) ** 2, z(ex - zero), z(rs - zero)]
            base += [z(en)] if entry_regressor else []
            i = np.rint((zero + a - T0) / BIN).astype(int)
            ok = g[
                (zero[g] + a + W <= ex[g]) & (i[g] >= 0) & (i[g] + w < run.shape[-1])
            ]
            if len(ok) < MIN_TRIALS:
                R.append(np.full(len(pre) * (len(pre) - 1) // 2, np.nan))
                G.append(R[-1])
                F.append(np.nan)
                continue
            y = (run[:, ok, i[ok] + w] - run[:, ok, i[ok]]).T
            lag = [
                ((fl[ok] >= a + W - 0.05 * (s + 1)) & (fl[ok] < a + W - 0.05 * s)).sum(
                    1
                )
                for s in range(4)
            ]
            X = (
                np.column_stack([b[ok] for b in base] + lag)
                if clean
                else np.ones((len(ok), 1))
            )
            r, mu = residual_r(y, X)
            ii, jj = np.triu_indices(len(mu), 1)
            R.append(r)
            G.append(np.sqrt(mu[ii] * mu[jj]))
            F.append(((mu / W - pre) / q["rate"]).mean())
    R, G = np.array(R), np.array(G)
    have = np.isfinite(G[:, 0])  # windows with enough trials
    good = np.isfinite(R[have]).all(0)  # pairs with a value in all these windows
    wt = np.zeros((len(R), good.sum()))
    wt[have] = match(G[have][:, good])
    rm = np.where(
        have,
        (wt * np.nan_to_num(R[:, good])).sum(1) / np.maximum(wt.sum(1), 1e-12),
        np.nan,
    )
    return (
        rm.reshape(len(groups), -1),
        np.array(F).reshape(len(groups), -1),
        (int((~good).sum()), good.size),
    )


def count_split(q, side, more, jitter, min_exit=0.0):
    """Trials of one side with fewer or more flashes so far, for each window start.

    Only trials whose exit is after the window end (and after `min_exit`) are
    split, at the median count of the flashes before the window end; ties are
    broken by `jitter`. Both halves have the same number of trials.
    """

    def pick(a):
        end = a + W
        t = np.flatnonzero((q["side"] == side) & (q["exit_s"] >= max(end, min_exit)))
        order = t[np.argsort((q["flashes"][t] < end).sum(1) + jitter[t])]
        h = len(t) // 2
        return np.sort(order[h : 2 * h] if more else order[:h])

    return pick


def equal(a, b, rng):
    m = min(len(a), len(b))
    return np.sort(rng.choice(a, m, replace=False)), np.sort(
        rng.choice(b, m, replace=False)
    )


def mouse(q, rng):
    out = {}
    delay = -q["entry"]
    lo, hi = np.quantile(delay, [1 / 3, 2 / 3])
    short, long_ = equal(np.flatnonzero(delay <= lo), np.flatnonzero(delay >= hi), rng)
    *out["entry"], out["dropped"] = curves(
        q, q["entry"], ENTRY_STARTS, [short, long_], entry_regressor=False
    )
    out["delay"] = [delay[short].mean() * 1000, delay[long_].mean() * 1000, len(short)]
    jitter = rng.uniform(0, 0.1, len(delay))
    last = FLASH_STARTS[-1] + W
    out["counts"] = []
    for sd in (-1, 1):  # flashes so far at the window 200-240 ms
        a, b = (count_split(q, sd, more, jitter)(0.2) for more in (False, True))
        so_far = (q["flashes"] < 0.2 + W).sum(1)
        out["counts"].append((sd, np.median(so_far[a]), np.median(so_far[b]), len(a)))
    for key, clean, min_exit in (
        ("count", True, 0.0),
        ("count_raw", False, 0.0),
        ("count_same", True, last),
    ):
        # groups: fewer left, fewer right, more left, more right
        groups = [
            count_split(q, sd, more, jitter, min_exit)
            for more in (False, True)
            for sd in (-1, 1)
        ]
        r, f, out[f"dropped_{key}"] = curves(
            q, np.zeros(len(delay)), FLASH_STARTS, groups, clean=clean
        )
        both = [np.array([np.nanmean(x[:2], 0), np.nanmean(x[2:], 0)]) for x in (r, f)]
        out[key] = (*both, r)
    out["same_trials"] = int((q["exit_s"] >= last).sum())
    return out


ENTRY_STARTS = np.round(np.arange(-0.2, 0.4 + 1e-9, STEP), 3)
FLASH_STARTS = np.round(np.arange(0, 0.5 + 1e-9, STEP), 3)


def demo():
    """r rises 50 ms after the first flash: it must appear earlier after the entry in short-delay trials."""
    rng = np.random.default_rng(0)
    n, units = 240, 40
    entry = -np.where(np.arange(n) % 2, 0.04, 0.12)
    ex = np.full(n, 0.7)
    on = (np.arange(210) * BIN + T0 > 0.05)[None]
    gain = on * rng.gamma(4, 0.25, (n, 1)) + ~on
    c = rng.poisson(0.3 * gain[None], (units, n, 210)).astype(float)
    q = dict(
        n_first=c,
        exit_s=ex,
        response=ex + 0.5,
        entry=entry,
        side=rng.choice([-1.0, 1.0], n),
        flashes=np.zeros((n, 1)),
        rate=np.full(units, 30.0),
    )
    short, long_ = np.flatnonzero(entry > -0.08), np.flatnonzero(entry < -0.08)
    r, _, _ = curves(
        q, entry, np.array([0.1, 0.14, 0.3]), [short, long_], entry_regressor=False
    )
    assert r[0, 1] > r[1, 1] + 0.1 and abs(r[0, 2] - r[1, 2]) < 0.05, r.round(2)


def span(t, a, b):
    return (t - W / 2 >= a - 1e-6) & (t + W / 2 <= b + 1e-6)


def show(name, values, t, spans):
    print(f"\n{name}")
    for a, b in spans:
        x = np.array(
            [np.nanmean(m[:, span(t, a, b)], 1) for m in values]
        )  # mouse x group
        d = x[:, 0] - x[:, 1]
        print(
            f"   {a * 1000:4.0f}..{b * 1000:4.0f} ms  groups {np.nanmean(x, 0).round(3)}  "
            f"first minus second {d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f}  mice {d.round(3).tolist()}"
        )


def plot(root, res, t1, t2):
    spec = [
        (
            "entry",
            1,
            t1,
            "firing minus pre-stimulus\n(÷ mean rate)",
            "time from port entry (ms)",
            ("short delay", "long delay"),
        ),
        (
            "entry",
            0,
            t1,
            "noise correlation,\nsame mean counts",
            "time from port entry (ms)",
            None,
        ),
        (
            "count",
            0,
            t2,
            "noise correlation,\nsame mean counts",
            "time from first flash (ms)",
            ("fewer flashes", "more flashes"),
        ),
        (
            "count",
            1,
            t2,
            "firing minus pre-stimulus\n(÷ mean rate)",
            "time from first flash (ms)",
            None,
        ),
    ]
    colors = (OBSERVED_COLOR, SECOND_COLOR)
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.3))
        fig.subplots_adjust(left=0.06, right=0.99, bottom=0.2, top=0.9, wspace=0.42)
        for ax, (key, what, t, ylab, xlab, names) in zip(axes, spec):
            for g, color in enumerate(colors):
                mouse_curves(ax, t * 1000, [o[key][what][g] for o in res], color)
                if names:
                    ax.text(
                        0.97,
                        0.97 - 0.09 * g,
                        names[g],
                        color=color,
                        ha="right",
                        va="top",
                        transform=ax.transAxes,
                    )
            if key == "entry":  # mean time of the first flash in each group
                for g, color in enumerate(colors):
                    ax.axvline(
                        np.mean([o["delay"][g] for o in res]),
                        color=color,
                        ls=":",
                        lw=1.2,
                    )
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            if what == 1:
                ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.set(xlabel=xlab, ylabel=ylab)
        axes[0].text(
            0.03,
            0.03,
            "dotted: mean first flash",
            transform=axes[0].transAxes,
            fontsize=11,
            color="0.3",
        )
        label_panels(axes, x=-0.2, y=1.05, size=17)
        fig.savefig(root / "correlation_buildup.svg")
        plt.close(fig)


def main(root):
    res = []
    for s in sorted(SESSIONS):
        out = mouse(
            dict(np.load(root / "trials" / f"{s}.npz")), np.random.default_rng(4)
        )
        res.append(out)
        print(
            f"\n{s}: delay from entry to first flash, short {out['delay'][0]:.0f} ms, long {out['delay'][1]:.0f} ms, "
            f"{out['delay'][2]} trials per group"
        )
        print(
            "   flashes so far at 200-240 ms (side, median fewer, median more, trials per group)",
            out["counts"],
        )
        print(
            f"   pairs dropped (no r in some window), of all: entry split {out['dropped']}, "
            f"flash split {out['dropped_count']}; trials with exit after 540 ms {out['same_trials']}"
        )
    t1, t2 = ENTRY_STARTS + W / 2, FLASH_STARTS + W / 2
    entry_spans = [
        (-0.2, 0),
        (0, 0.08),
        (0.06, 0.14),
        (0.1, 0.18),
        (0.14, 0.22),
        (0.2, 0.3),
        (0.3, 0.4),
    ]
    show(
        "1. r after port entry: short minus long delay",
        [o["entry"][0] for o in res],
        t1,
        entry_spans,
    )
    show(
        "1. firing after port entry: short minus long delay",
        [o["entry"][1] for o in res],
        t1,
        entry_spans,
    )
    flash_spans = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.2, 0.5)]
    for key, how in (("count", "regression"), ("count_raw", "no regression")):
        show(
            f"2. r after first flash: fewer minus more flashes ({how})",
            [o[key][0] for o in res],
            t2,
            flash_spans,
        )
    show(
        "2. firing after first flash: fewer minus more flashes",
        [o["count"][1] for o in res],
        t2,
        flash_spans[:5],
    )
    for sd, idx in (("left", [0, 2]), ("right", [1, 3])):
        show(
            f"2. {sd} side only: r fewer minus more flashes",
            [o["count"][2][idx] for o in res],
            t2,
            [(0.2, 0.5)],
        )
    show(
        "2. same trials in all windows (exit after 540 ms): r fewer minus more flashes",
        [o["count_same"][0] for o in res],
        t2,
        [(0.2, 0.5)],
    )
    for key, trials in (("count", "all trials"), ("count_same", "same trials")):
        late = np.array(
            [
                np.nanmean(o[key][0][:, span(t2, 0.3, 0.5)])
                - np.nanmean(o[key][0][:, span(t2, 0.06, 0.16)])
                for o in res
            ]
        )
        print(
            f"\n2. time ({trials}): r 300-500 minus 60-160 ms {late.mean():+.3f} ± "
            f"{late.std(ddof=1) / np.sqrt(len(late)):.3f} mice {late.round(3).tolist()}"
        )
    plot(root, res, t1, t2)


if __name__ == "__main__":
    demo()
    main(Path(sys.argv[1]))
