"""After the center exit, are single units more excited by a flash, more suppressed, or both?

The unit size of flash_prefiring is an RMS, so it grows with more excitation and
with more suppression. This measures the signed flash response of each unit.

Comparison: post-exit (0 to 160 ms from the exit) against in-port (-480 to -40
ms) flashes, in the same units (paired). Data: `sessions/*.npz` in the directory
given as argument, only the analyzed session of each mouse (`SESSIONS`); units
>=2 spikes/s, firing divided by the mean rate of the unit. Flashes: nonfirst,
gap of >=160 ms (`MIN_SLOTS`); "all gaps" also keeps 120 ms gaps (a printed
check). In-port flashes are weighted to the gap mix of the post-exit flashes.

Baseline and control: every event minus the pre-stimulus rate of the unit
(`peaks.prestim_rate`, -40 to 0 ms before the first flash of the trial, all
trials), the same for both periods (Gabriel, 2026-12-17). Each flash gets the mean trace of all empty flash slots (no flash) of the same
period and gap class subtracted. Flash times are set by the task, so these slots
are a fair control without a match on pre-flash firing (the printed pre-flash
difference checks it). The nearest-slot match of flash_prefiring reuses a few
slots for many flashes; on synthetic units it made each unit 3x noisier. In flash
minus empty slot the pre-stimulus rate cancels exactly. Checks: "pre-stimulus
only" leaves out the empty slot, so a higher firing level post-exit counts;
"40 ms before each flash" takes each event minus its own -40 to 0 ms.

Measure: raw 1 ms counts, no smoothing. Main: the signed mean over 15-70 ms after
the flash. It has no selection bias and counts suppression. Check: +-10 ms around
the 10 ms bin (20-100 ms) of the largest absolute response, chosen in one half of
the trials and measured in the other half (both ways, mean of `SPLITS` splits).

Excited more excited? The sign of each unit comes from one half of the trials and
the change from the other half, so regression to the mean cannot make the effect.
Sign from the in-port response: the clean test. Sign from the mean of both periods
also uses the post-exit response, so units that change in different directions
split apart even if the in-port sign does not predict the change. Printed only;
figures have no excited/suppressed split.

Sampling unit: the mouse; the printed result is the mean of the mice and the SEM
between mice. One mouse: 95% interval from `DRAWS` resamples of its trials. The
detectable change is 2.8 x the resampled SE (5% two-sided, 80% power).

Figure: every unit, in-port (x) against post-exit (y) main response. Units past
the axis limit are open circles at the edge; they stay in all statistics.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm.peaks import PEAK_HALF_MS, prestim_rate
from thesis.plotting import MOUSE_MARKERS, OBSERVED_COLOR, REFERENCE_COLOR, SLIDE_STYLE

DRAWS = 1000
SPLITS = 50
MIN_SLOTS = 4  # gap in 40 ms slots: 4 = 160 ms
PERIODS = [(-480, -40), (0, 160)]
WINDOW = slice(55, 110)  # 15-70 ms; traces start at -40 ms
LIMIT_PERCENTILE = 99  # display limit of the scatter


def prepare(spikes, rate, events, min_slots, prestim=0.0, local=False):
    """Return unit x flash x time traces without and with the empty-slot control,
    and the period, trial and gap-mix weight of each flash.

    Baseline: `prestim` (each unit), or with `local` the 40 ms before each event.
    """
    z = spikes * (1000 / rate.astype(np.float32))[:, None, None]
    z -= np.reshape(prestim, (-1, 1, 1)).astype(np.float32)
    pre = z[..., :40].mean(-1)
    if local:
        z -= pre[..., None]
    ms, slots = events[:, 5], events[:, 2]
    period = np.full(len(events), -1)
    for p, (lo, hi) in enumerate(PERIODS):
        period[(ms >= lo) & (ms < hi) & (slots >= min_slots)] = p
    gap = np.digitize(slots, [4, 5, 7])
    flash = events[:, 3] == 1
    cells = [(p, g) for p in (0, 1) for g in range(4)]
    mask = [(period == p) & (gap == g) & ~flash for p, g in cells]
    empty = np.stack([z[:, m].mean(1) if m.any() else z[:, 0] * np.nan for m in mask])
    empty_pre = [pre[:, m].mean() if m.any() else np.nan for m in mask]
    keep = np.flatnonzero(flash & (period >= 0))
    p, g = period[keep], gap[keep]
    cell = 4 * p + g
    ok = np.array([m.any() for m in mask])[cell]
    keep, p, g, cell = keep[ok], p[ok], g[ok], cell[ok]
    n = np.array([np.bincount(g[p == j], minlength=4) for j in (0, 1)])
    ratio = np.divide(n[1], n[0], out=np.zeros(4), where=n[0] > 0)
    weight = np.where(p == 0, ratio[g], n[0][g] > 0)
    offset = pre[:, keep].mean(0) - np.array(empty_pre)[cell]
    print(
        f"  {len(z)} units, flashes in-port/post-exit {n[0].sum()}/{n[1].sum()}, "
        f"pre-flash firing flash minus empty slots {np.average(offset, weights=weight):.3f}"
    )
    control = z[:, keep] - empty[cell].transpose(1, 0, 2)
    return z[:, keep], control, p, events[keep, 0], weight


def per_period(x, w, period):
    """Weighted mean over flashes (axis 1) of each period: units x 2 (x time)."""
    out = [np.einsum("uf...,f->u...", x, w * (period == j)) for j in (0, 1)]
    return (
        np.stack(out, 1)
        / np.array([(w * (period == j)).sum() for j in (0, 1)])[
            (slice(None), *[None] * (x.ndim - 2))
        ]
    )


def halves_of(trial, rng):
    names, ids = np.unique(trial, return_inverse=True)
    first = rng.permutation(len(names))[ids] < len(names) / 2
    return first, ~first


def split_response(trace, w, period, trial, rng):
    """Return the +-10 ms response (units x 2) and the sign-split changes."""
    peak, signs, changes = [], [], []
    m = trace[..., WINDOW].mean(-1)
    for _ in range(SPLITS):
        first = halves_of(trial, rng)
        for a, b in (first, first[::-1]):
            choose, measure = (
                per_period(trace, w * a, period),
                per_period(trace, w * b, period),
            )
            bins = choose[..., 60:140].reshape(*choose.shape[:2], 8, 10).mean(-1)
            center = 65 + 10 * np.abs(bins).argmax(-1)
            index = center[..., None] + np.arange(-PEAK_HALF_MS, PEAK_HALF_MS)
            peak.append(np.take_along_axis(measure, index, -1).mean(-1))
            r = per_period(m, w * a, period)
            signs.append(np.sign([r.mean(1), r[:, 0]]))  # both periods, in-port
            r = per_period(m, w * b, period)
            changes.append(r[:, 1] - r[:, 0])
    return np.nanmean(peak, 0), np.array(signs), np.array(changes)


def summary(change):
    """Counts up and down, median, mean, and mean without the 10% largest |change|."""
    order = np.argsort(np.abs(change))
    trimmed = change[order[: len(change) - max(1, len(change) // 10)]]
    return dict(
        up=int((change > 0).sum()),
        down=int((change < 0).sum()),
        median=np.median(change),
        mean=change.mean(),
        trimmed=trimmed.mean(),
    )


def mouse(name, root, seed):
    rng = np.random.default_rng(seed)
    d = np.load(root / "sessions" / f"{name}.npz")
    spikes, rate, events = d["spikes"], d["rate"], d["events"]
    prestim = prestim_rate(root / "prestim" / f"{name}.npz")
    rows, units = [], {}
    for label, slots in [("main", MIN_SLOTS), ("all gaps", 3)]:
        print(name[:6], label)
        only, control, period, trial, w = prepare(spikes, rate, events, slots, prestim)
        r = per_period(control[..., WINDOW].mean(-1), w, period)
        measures = {label: r}
        if label == "main":
            units = dict(in_port=r[:, 0], post_exit=r[:, 1])
            measures["pre-stimulus only"] = per_period(
                only[..., WINDOW].mean(-1), w, period
            )
            _, local, *_ = prepare(spikes, rate, events, slots, local=True)
            measures["40 ms before each flash"] = per_period(
                local[..., WINDOW].mean(-1), w, period
            )
            del local
            peak, signs, changes = split_response(control, w, period, trial, rng)
            measures["+-10 ms around largest |response|, halves"] = peak
            # Bootstrap over trials: interval and detectable change.
            m = control[..., WINDOW].mean(-1)
            names, ids = np.unique(trial, return_inverse=True)
            boot = np.array(
                [
                    np.diff(per_period(m, w * c[ids], period), axis=1)[:, 0]
                    for c in rng.multinomial(
                        len(names), np.ones(len(names)) / len(names), DRAWS
                    )
                ]
            )
            means = np.nanmean(boot, 1)
            sign_rows = [
                dict(
                    mouse=name[:6],
                    sign_from=kind,
                    sign=s,
                    units=np.mean((signs[:, k] == s).sum(1)),
                    change=np.nanmean(np.where(signs[:, k] == s, changes, np.nan)),
                )
                for k, kind in enumerate(["both periods", "in-port"])
                for s in (1, -1)
            ]
        for what, v in measures.items():
            change = v[:, 1] - v[:, 0]
            row = dict(
                mouse=name[:6], analysis=what, units=len(change), **summary(change)
            )
            row.update(in_port=np.nanmean(v[:, 0]), post_exit=np.nanmean(v[:, 1]))
            if what == "main":
                row.update(
                    lo=np.percentile(means, 2.5),
                    hi=np.percentile(means, 97.5),
                    detectable_mean=2.8 * means.std(),
                    detectable_unit=2.8 * np.median(np.nanstd(boot, 0)),
                    typical_unit=np.median(np.abs(v).mean(1)),
                )
            rows.append(row)
    return rows, sign_rows, units


def run(root):
    rows, sign_rows, units = [], [], []
    for name in sorted(SESSIONS):
        r, s, u = mouse(name, root, int(name[7:15]))
        rows += r
        sign_rows += s
        units.append(pd.DataFrame(dict(mouse=name[:6], **u)))
    df, signs, units = pd.DataFrame(rows), pd.DataFrame(sign_rows), pd.concat(units)
    df.to_csv(root / "unit_sign.csv", index=False)
    units.to_csv(root / "unit_sign_units.csv", index=False)
    pd.set_option("display.width", 200)
    for what, g in df.groupby("analysis", sort=False):
        print(f"\n{what} (post-exit minus in-port, ÷ mean rate)")
        print(g.drop(columns="analysis").round(3).to_string(index=False))
        for column in ("mean", "median", "trimmed"):
            v = g[column]
            lo, hi = t.interval(0.95, len(v) - 1, v.mean(), v.sem())
            print(
                f"  mice: {column} {v.mean():.3f} ± {v.sem():.3f} SEM (95% {lo:.3f} to {hi:.3f})"
            )
    print("\nsign from one half of the trials, change in the other half")
    print(signs.round(3).to_string(index=False))
    for (kind, s), g in signs.groupby(["sign_from", "sign"]):
        print(
            f"  mice, sign {s:+d} from {kind}: change {g.change.mean():.3f} ± {g.change.sem():.3f} SEM"
        )
    return units


def plot(root, units):
    """Scatter of all units, in-port against post-exit; one color, marker = mouse."""
    values = units[["in_port", "post_exit"]].to_numpy()
    limit = np.ceil(np.percentile(np.abs(values), LIMIT_PERCENTILE))
    with plt.rc_context(SLIDE_STYLE):
        fig, ax = plt.subplots(figsize=(5.6, 5.4))
        ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        ax.axvline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        ax.plot(
            [-limit, limit],
            [-limit, limit],
            color=REFERENCE_COLOR,
            lw=1,
            ls="--",
            zorder=0,
        )
        past = 0
        for name, g in units.groupby("mouse"):
            v = g[["in_port", "post_exit"]].to_numpy()
            out = (np.abs(v) > limit).any(1)
            past += out.sum()
            c = np.clip(v, -limit, limit)
            ax.scatter(
                *c[~out].T,
                s=22,
                marker=MOUSE_MARKERS[name],
                color=OBSERVED_COLOR,
                alpha=0.45,
                lw=0,
            )
            ax.scatter(
                *c[out].T,
                s=26,
                marker="o",
                facecolor="none",
                edgecolor=OBSERVED_COLOR,
                lw=1,
            )
        ax.set(
            xlim=(-limit * 1.04, limit * 1.04),
            ylim=(-limit * 1.04, limit * 1.04),
            xlabel="in-port flash response\n(÷ mean rate)",
            ylabel="post-exit flash response\n(÷ mean rate)",
            aspect="equal",
        )
        text = f"{len(units)} units, {units.mouse.nunique()} mice"
        if past:
            text += f"\n{past} past the axis limit\n(open circles at the edge)"
        ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", fontsize=11)
        fig.savefig(root / "unit_sign.svg", bbox_inches="tight")
    plt.close(fig)
    print(
        f"display limit ±{limit:g}: {past} units drawn at the edge, all kept in statistics"
    )


def demo():
    """Synthetic units: the sign split finds real changes and none in pure noise."""
    rng = np.random.default_rng(0)
    n_units, n_events = 60, 1200
    events = np.zeros((n_events, 7))
    events[:, 0] = np.arange(n_events) // 4
    events[:, 2] = 4
    events[:, 3] = rng.random(n_events) < 0.4
    events[:, 5] = np.where(rng.random(n_events) < 0.5, -200, 80)
    sign = np.where(np.arange(n_units) < n_units // 2, 1, -1)
    for gain in (0.0, 1.0):
        base = 0.4 * sign[:, None] * (1 + gain * (events[:, 5] > 0))
        response = np.zeros((n_units, n_events, 160))
        response[..., WINDOW] = (base * events[:, 3])[..., None]
        p = np.clip(0.01 * (1 + response), 0, 1)
        spikes = (rng.random(p.shape) < p).astype(np.uint8)
        _, control, period, trial, w = prepare(
            spikes, np.full(n_units, 10.0), events, 4
        )
        _, signs, changes = split_response(control, w, period, trial, rng)
        up = np.nanmean(np.where(signs[:, 0] == 1, changes, np.nan))
        down = np.nanmean(np.where(signs[:, 0] == -1, changes, np.nan))
        print("demo gain", gain, round(up, 2), round(down, 2))
        if gain:
            assert up > 0.2 and down < -0.2, (up, down)
        else:
            assert abs(up) < 0.15 and abs(down) < 0.15, (up, down)
    print("demo passed")


if __name__ == "__main__":
    if sys.argv[1] == "--demo":
        demo()
    else:
        root = Path(sys.argv[1])
        plot(root, run(root))
