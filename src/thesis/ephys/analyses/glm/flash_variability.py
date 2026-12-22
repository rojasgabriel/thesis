"""Is firing less variable and less correlated after the center exit?

Comparison: firing, Fano factor and noise correlation around in-port flashes
against post-exit flashes, in 20 ms count windows (5 ms steps) from -40 to
120 ms from the flash. Main value: the window from 20 to 40 ms after the
flash; the mean of the windows that end before the flash is the "before" value.

Data: `<root>/sessions/*.npz` from `flash_variability_data` (the analyzed
session of each mouse, `SESSIONS`; units of `fit.analysis_units(..., "all")`
with >= 2 spikes/s; raw 1 ms counts).

Flashes (standard set): nonfirst flashes with no flash in the 160 ms before
(gap >= 160 ms; >= 120 ms is printed as a check). In-port flashes from -480 to
-120 ms from the exit, so that the whole window (to 120 ms) ends before the
exit; post-exit flashes from 0 to 160 ms after the exit. Empty flash slots with
the same rules are printed as a check without a flash. Weights give the two
periods the same mix of gaps (160, 200-240, >= 280 ms) and response sides.

Noise = the count minus the mean count of its cell: gap class x response side x
20 ms step of the time from the exit x period. So firing that is locked to the
exit, the gap or the side is not counted as noise. Cells with one flash are
out. Printed check: the cells without the side and with 40 ms steps.
- Fano factor: weighted sum of the variances / weighted sum of the means of the
  raw counts over the units, with the weights of "same mean counts". Without
  this match ("fano_all", printed only), each unit is divided by its mean rate.
- Noise correlation: mean Pearson r of the noise of unit pairs of one session.
- Same mean counts: weights give the units (Fano factor) or the pairs
  (geometric mean of the two units; noise correlation) the same distribution of
  mean counts (half-octave bins) at every time and in both periods, so a change
  of firing alone cannot change the result.
Both use raw counts, so a constant baseline does not change them.

The next flash can come 40 ms or more after the flash. Its response starts at
about 60 ms, so it cannot change the 20-40 ms value, but it can change the
curves after about 60 ms. Printed check: flashes with no next flash for 120 ms.

Firing (panel a): the change from the pre-stimulus rate (-40 to 0 ms before the
first flash of the trial, the same value for in-port and post-exit), divided by
the mean rate of the unit, mean of the units.

Sampling unit: the mouse. The figure shows the mean of the mice (thick), the SEM
between the mice (band) and each mouse (thin).

Run: `uv run python -m thesis.ephys.analyses.glm.flash_variability <root>`
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.plotting import (
    PERIOD_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_curves,
)

MICE = ["GRB006", "GRB061", "GRB064", "GRB068"]
WIDTH = 20  # ms
STARTS = np.arange(0, 161 - WIDTH, 5)  # window starts, ms from -40 ms
TIMES = STARTS - 40 + WIDTH / 2  # window centers, ms from the flash


def balance(cell, group):
    """Weights that give both groups the same total weight in every cell."""
    ids = np.unique(cell, axis=0, return_inverse=True)[1].ravel()
    total = np.array([np.bincount(ids, group == g, ids.max() + 1) for g in (0, 1)])
    return total[1 - group, ids] / total.sum(0)[ids]


def session(c, e, flash, min_gap=4, side=None, step_ms=20, min_next=0):
    """Mean and variance (unit x window x period), pair r and pair geometric mean.

    side: response side of each event (None: not in the cells); step_ms: step
    of the time from the exit in the cells; min_next: least time to the next
    flash (ms).
    """
    x = e[:, 5]
    post = (x >= 0).astype(int)
    side = np.zeros(len(e)) if side is None else side
    k = np.flatnonzero(
        (e[:, 3] == flash)
        & (e[:, 2] >= min_gap)
        & (e[:, 4] >= min_next)
        & (((x >= -480) & (x < -120)) | ((x >= 0) & (x < 160)))
    )
    gap, step = np.digitize(e[k, 2], [4, 5, 7]), np.floor(x[k] / step_ms)
    cell = np.column_stack([gap, side[k], step, post[k]])
    sub = np.unique(cell, axis=0, return_inverse=True)[1].ravel()
    ok = np.bincount(sub)[sub] > 1
    k, cell, sub = k[ok], cell[ok], np.unique(sub[ok], return_inverse=True)[1]
    p = post[k]
    w = balance(cell[:, :2], p)
    n = np.bincount(sub)
    if min((w[p == g] > 0).sum() for g in (0, 1)) < 10:
        return None
    run = np.concatenate(
        [np.zeros((*c.shape[:2], 1)), np.cumsum(c, -1, dtype=float)], -1
    )
    y = (run[..., STARTS + WIDTH] - run[..., STARTS])[:, k]  # unit x event x window
    order, first = np.argsort(sub, kind="stable"), np.r_[0, np.cumsum(n)[:-1]]
    cellmean = np.stack([np.add.reduceat(u[order], first) / n[:, None] for u in y])
    res = (y - cellmean[:, sub]) * np.sqrt(n / (n - 1))[sub][None, :, None]
    mean, cov = [], []
    for g in (0, 1):
        v = w * (p == g)
        v = v / v.sum()
        mean.append(np.einsum("uet,e->ut", y, v))
        cov.append(np.einsum("uet,vet,e->uvt", res, res, v, optimize=True))
    mean, cov = np.stack(mean, -1), np.stack(cov, -1)
    i, j = np.triu_indices(len(c), 1)
    var = np.einsum("uutp->utp", cov)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = cov[i, j] / np.sqrt(var[i] * var[j])
    return (
        mean,
        var,
        r,
        np.sqrt(mean[i] * mean[j]),
        [(w[p == g] > 0).sum() for g in (0, 1)],
    )


def match(level):
    """Weights (point x window x period) with one distribution of `level` everywhere."""
    with np.errstate(divide="ignore"):
        b = np.floor(np.log2(level) * 2)
    out = np.zeros(level.shape)
    for v in np.unique(b[np.isfinite(b)]):
        hit = b == v
        count = hit.sum(0)
        out += hit * np.divide(
            count.min(), count, out=np.zeros(count.shape), where=count > 0
        )
    return out


def mouse(files, flash, min_gap=4, by_side=True, step_ms=20, min_next=0):
    parts, rates, pres, n = [], [], [], np.zeros(2, int)
    for f in files:
        d = np.load(f)
        side = None
        if by_side:
            t = np.load(f.parents[1] / "trials" / f.name)
            side = dict(zip(t["trial"], t["side"]))
            side = np.array([side[i] for i in d["events"][:, 0].astype(int)])
        got = session(d["spikes"], d["events"], flash, min_gap, side, step_ms, min_next)
        if got is not None:
            parts.append(got[:4])
            rates.append(d["rate"])
            pres.append(d["prestim"])
            n += got[4]
    if not parts:  # fewer than 10 flashes in a period in every session
        return None
    mean, var, r, geo = (np.concatenate(q) for q in zip(*parts))
    rate, pre = (np.concatenate(q)[:, None, None] for q in (rates, pres))
    w, wp = match(mean), match(np.where(np.isfinite(r), geo, 0))
    good = np.isfinite(r).all((1, 2))
    return dict(
        firing=((mean * 1000 / WIDTH - pre) / rate).mean(0),
        fano=(w * var).sum(0) / (w * mean).sum(0),
        corr=(wp * np.nan_to_num(r)).sum(0) / wp.sum(0),
        fano_all=(var / rate).sum(0) / (mean / rate).sum(0),
        corr_all=r[good].mean(0),
        flashes=n.tolist(),
        kept=f"units {w.sum(0).mean() / len(mean):.2f}, pairs {wp.sum(0).mean() / len(r):.2f} of {len(mean)} units",
    )


def demo():
    """Poisson counts with a shared gain after the exit: Fano > 1 and r > 0 there only."""
    rng = np.random.default_rng(1)
    m = 1500
    x = rng.uniform(-480, 160, m)
    e = np.zeros((m, 7))
    e[:, 5], e[:, 2], e[:, 3] = x, 4, 1
    gain = np.where(x >= 0, rng.gamma(4, 0.25, m), 1)
    c = rng.poisson(0.1 * gain[None, :, None], (30, m, 160))
    mean, var, r, _, _ = session(c, e, 1)
    f = (var.sum(0) / mean.sum(0))[[0, 14]]
    rr = r.mean(0)[[0, 14]]
    assert (
        abs(f[:, 0] - 1).max() < 0.05 and abs(f[:, 1] - 1.5).max() < 0.15
    )  # 1 + 2 x 0.25
    assert abs(rr[:, 0]).max() < 0.02 and abs(rr[:, 1] - 1 / 3).max() < 0.06


def report(name, res):
    print(f"\n{name}")
    for m, q in zip(MICE, res):
        print(
            f"   {m}: fewer than 10 flashes in a period, left out"
            if q is None
            else f"   {m}: flashes in-port {q['flashes'][0]}, post-exit {q['flashes'][1]}; kept {q['kept']}"
        )
    res = [q for q in res if q is not None]
    before = TIMES + WIDTH / 2 <= 0
    peak = (TIMES - WIDTH / 2 >= 20) & (TIMES + WIDTH / 2 <= 40)
    for k in ("firing", "fano", "corr", "fano_all", "corr_all"):
        v = np.array([q[k] for q in res])
        for label, s in (("before", before), ("20-40 ms", peak)):
            a = v[:, s].mean(1)
            d = a[:, 1] - a[:, 0]
            print(
                f"   {k:9s}{label:9s} in-port {a[:, 0].mean():.3f} post-exit {a[:, 1].mean():.3f} "
                f"diff {d.mean():+.3f} ± {d.std(ddof=1) / np.sqrt(len(d)):.3f} mice {d.round(3).tolist()}"
            )


def plot(root, res):
    panels = [
        ("firing", "firing minus pre-stimulus\n(÷ mean rate)", 0),
        ("fano", "Fano factor,\nsame mean counts", 1),
        ("corr", "noise correlation,\nsame mean counts", 0),
    ]
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
        fig.subplots_adjust(left=0.08, right=0.985, bottom=0.18, top=0.9, wspace=0.36)
        for ax, (k, label, ref) in zip(axes, panels):
            v = np.array([q[k] for q in res])
            for g, color in enumerate(PERIOD_COLORS.values()):
                mouse_curves(ax, TIMES, v[..., g], color)
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.axhline(ref, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.set(
                xlabel="time from flash (ms)",
                ylabel=label,
                xticks=[0, 50, 100],
                xlim=(TIMES[0], TIMES[-1]),
            )
        for y, text, color in zip(
            (0.98, 0.88), ("in-port", "post-exit"), PERIOD_COLORS.values()
        ):
            axes[0].text(
                0.98,
                y,
                text,
                color=color,
                ha="right",
                va="top",
                transform=axes[0].transAxes,
            )
        label_panels(axes, x=-0.2, y=1.04, size=17)
        fig.savefig(root / "flash_variability.svg")
        plt.close(fig)


def main(root):
    files = [root / "sessions" / f"{s}.npz" for s in sorted(SESSIONS)]
    runs = {}
    for name, flash, gap, options in (
        ("flashes, gap >= 160 ms", 1, 4, {}),
        ("check: flashes, gap >= 120 ms", 1, 3, {}),
        ("check: no flash, gap >= 160 ms", 0, 4, {}),
        ("check: no next flash for 120 ms", 1, 4, dict(min_next=120)),
        (
            "check: cells without side, 40 ms steps",
            1,
            4,
            dict(by_side=False, step_ms=40),
        ),
    ):
        runs[name] = [
            mouse([f for f in files if f.stem[:6] == m], flash, gap, **options)
            for m in MICE
        ]
        report(name, runs[name])
    plot(root, runs["flashes, gap >= 160 ms"])


if __name__ == "__main__":
    demo()
    main(Path(sys.argv[1]))
