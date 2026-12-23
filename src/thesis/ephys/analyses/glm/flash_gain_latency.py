"""Is the earlier post-exit flash response what a larger response predicts?

Post-exit flash responses are larger and earlier than in-port responses. If one
mechanism (a larger drive) makes a response both larger and earlier, flashes
inside one context that give a larger response are also earlier, and the
post-exit flashes fall on the same amplitude-time curve as the in-port flashes.

Comparison: in-port flashes (-480 to -40 ms from the center exit) against
post-exit flashes (0 to 160 ms), each split by the gap before the flash
(160-240, >=280 ms; the 120 ms gap is only in a printed check). The gap changes
the response size inside each context. In every session x gap cell (classes
120, 160, 200-240, >=280 ms), the two contexts get the same total weight
(`flash_exit_matched.balance`), so both contexts have the same mix of sessions;
the 160 and 200-240 ms classes are then pooled, because some post-exit classes
have only 5-15 flashes.

Sessions: the main session of each mouse (`trials.SESSIONS`), from the
`sessions/*.npz` in the directory given as argument. Units, exclusions: as in
`flash_exit_matched` (stable units of both signs, >=2 spikes/s, each divided by
its mean rate; nonfirst flashes), gaps >=160 ms. Alignment: the flash.
Baseline: the pre-stimulus rate of each unit (-40 to 0 ms before the first flash
of the trial, `peaks.prestim_rate` from `prestim/<session>.npz`), the same for
both contexts. A firing level before the flash that differs from it adds to the
evoked sum: a higher level makes the time early, a lower level makes it late or
NaN (`demo` gives the size). So two checks are printed next to the time: the 40
ms before each flash as the baseline, and flash minus empty slot (the shared
baseline cancels; the empty slots are balanced the same way and can be up to
40 ms away from the flashes, which is not corrected).

Measures, on the raw (never smoothed) mean 1-ms population trace of each
mouse, context and gap:
- amplitude: `peaks.window_peak` (mean from -10 to +10 ms around the center of
  the largest 10 ms bin in `peaks.PEAK_MS`). Printed next to it: the amplitude with the bin found in one
  random half of the trials and the mean taken in the other half (both ways, mean
  of `SPLITS` splits), without the bias of picking and measuring on the same trials.
- time: `peaks.evoked_time`, the time to 25% of the evoked spikes from 0 to
  80 ms. NaN without a response above noise. One gain for all units keeps
  this time, so the paired difference (a) excludes that. Different gains of
  early and late units can still move it; `flash_unit_timing` tests that
  inside single units. The 25% time also gets earlier
  when a response only gets narrower; the 10/25/50% check helps to tell a
  shift (all fractions earlier by the same time) from a narrowing (later
  fractions earlier by more).

Results: (a) post-exit minus in-port time at the same gap, averaged over the
gaps that every mouse has (a gap without a time in one mouse is left out in all); (b) post-exit time minus the in-port time at the same
amplitude (straight line between the two nearest in-port points; amplitudes
outside the in-port range are not compared and are counted). The amplitude
difference is averaged over the same gaps as (a). Averages only: no
regression and no model.

Checks (printed): other fractions and windows; only flashes whose next flash
is >=80 ms later; count bias (in-port flashes drawn down to the post-exit
count); all gaps, with the 120 ms gap, whose baseline holds the tail of the
previous response; trial bootstrap intervals (trials resampled within the session).

Sampling unit: the mouse. Values are the mean of the mice +- SEM between mice.
The figure smooths the traces of a and b with a 2 ms Gaussian for display
only; all measures use the raw traces. Panel c shows the mean of the mice +-
SEM between mice in both directions; the color shade gives the gap. A point is
shown only if every mouse has a time.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from scipy.ndimage import gaussian_filter1d

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import peaks
from thesis.ephys.analyses.glm.flash_exit_approach import peak_at
from thesis.ephys.analyses.glm.flash_exit_matched import STEPS, balance, load
from thesis.plotting import PERIOD_COLORS, REFERENCE_COLOR, SLIDE_STYLE

GAPS = ["160-240", "≥280"]  # ms, the main set
MERGE = np.array([-1, 0, 0, 1])  # `load` gap classes 0-3 -> GAPS; -1: not used
ALL_GAPS = ["120", *GAPS]  # the check with all gaps
MERGE_ALL = np.array([0, 1, 1, 2])
CONTEXTS = ["in-port", "post-exit"]
CENTERS_MS = np.arange(-40, 120) + 0.5
SPLITS = 100
MICE = ["GRB006", "GRB061", "GRB064", "GRB068"]
FRACTION, END_MS = 0.25, 80
ISOLATED_MS = 79  # next flash >=80 ms later; times are rounded to 0.1-0.5 ms
DRAWS = 300


def mouse_events(files, local=False, flash=True):
    """Return the used flashes (`flash=False`: empty slots) of one mouse.

    Traces are minus the pre-stimulus rate; `local`: minus the 40 ms before each
    event (as `load` gives them).
    """
    e, z = load(files)
    ev, pre, shared = [], [], []
    for f in files:
        d = np.load(f)
        ev.append(d["events"])
        units = np.tensordot(1000 / d["rate"], d["spikes"][..., :40], (0, 0))
        pre.append(units.mean(-1) / len(d["rate"]))
        rate = peaks.prestim_rate(f.parents[1] / "prestim" / f.name)
        assert len(rate) == len(d["rate"]), f"{f.name}: prestim units differ"
        rate = rate.mean()
        shared.append(np.full(len(d["events"]), rate))
    keep = np.concatenate(ev)[:, 5]
    keep = (keep >= STEPS[0]) & (keep < STEPS[-1])  # the `load` keep rule
    ev, pre, shared = (np.concatenate(x)[keep] for x in (ev, pre, shared))
    assert np.allclose(ev[:, 5], e.exit_ms)
    if not local:
        z = z + (pre - shared)[:, None]
    e["next_ms"] = ev[:, 4]
    on = (e.used & (e.flash == flash)).to_numpy()
    e, z = e[on].reset_index(drop=True), z[on]
    e["g3"] = MERGE[e.gap]
    return e, z


def weights(e, weight=None):
    """Return balanced weights per session x original gap class (rows: draws)."""
    cell = e[["session", "gap"]].to_numpy(float)
    weight = np.atleast_2d(e.weight.to_numpy() if weight is None else weight)
    return np.array([balance(cell, e.post.to_numpy(), w) for w in weight])


def means(e, z, w, gaps=len(GAPS)):
    """Return weighted mean traces (draw, context, gap, ms) and flash counts."""
    out = np.full((len(w), 2, gaps, z.shape[1]), np.nan)
    count = np.zeros((2, gaps), int)
    for p in (0, 1):
        for g in range(gaps):
            k = (e.post == p).to_numpy() & (e.g3 == g).to_numpy()
            count[p, g] = (w[0, k] > 0).sum()
            total = w[:, k].sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[:, p, g] = w[:, k] @ z[k] / total[:, None]
    return out, count


def measures(traces, fraction=FRACTION, end_ms=END_MS):
    """Return amplitude and evoked time (..., context, gap) of raw mean traces."""
    # The traces are already minus their baseline.
    return (
        peaks.window_peak(traces, CENTERS_MS),
        peaks.evoked_time(traces, fraction, end_ms, 0),
    )


def split_amplitude(tables, rng):
    """Return the amplitude (context, gap) with the bin from the other trial half,
    and the share of these bins before 20 ms.

    tables: [(events, traces)] of the flashes; a second entry (the empty slots,
    with the same halves of the trials) is subtracted.
    """
    trials = np.unique(np.concatenate([e.session * 1e5 + e.trial for e, _ in tables]))
    half = np.tile(np.arange(len(trials)) % 2, (SPLITS, 1))
    half = rng.permuted(half, axis=1)
    both = []
    for h in (0, 1):
        parts = []
        for e, z in tables:
            at = np.searchsorted(trials, (e.session * 1e5 + e.trial).to_numpy())
            w = e.weight.to_numpy() * (half[:, at] == h)
            parts.append(means(e, z, weights(e, w))[0])
        both.append(parts[0] - parts[1] if len(parts) > 1 else parts[0])
    peak = [
        peaks.window_peak(x, CENTERS_MS, latency_from=y) for x, y in (both, both[::-1])
    ]
    both = np.concatenate(both)
    early = np.where(np.isnan(both[..., 0]), np.nan, peak_at(both) - 35 < 20)
    return np.nanmean(np.concatenate(peak), 0), np.nanmean(early, 0)


def early_peaks(mice, traces, early):
    """Print the peaks before 20 ms of each mouse and context."""
    print("    peak bins before 20 ms (same trials; halves of the trials), gaps", GAPS)
    for m, mouse in enumerate(mice):
        for p, context in enumerate(CONTEXTS):
            center = peak_at(traces[m, p]) - 35
            share = ", ".join(f"{x:.0%}" for x in early[m, p])
            print(
                f"      {mouse} {context}: {(center < 20).sum()} of {len(center)}"
                f" (centers {center.tolist()} ms); {share}"
            )


def split_all(tables, rng):
    """Return `split_amplitude` of every mouse: amplitudes, shares of early bins."""
    return map(np.array, zip(*(split_amplitude(list(t), rng) for t in tables)))


def common(x):
    """Return the mean over gaps (mouse, gap) of the gaps that every mouse has."""
    x = np.array(x, float)
    x[:, np.isnan(x).any(0)] = np.nan
    with np.errstate(all="ignore"):
        return np.nanmean(x, -1)


def amplitude_line(name, mice, amp):
    """Return post-exit minus in-port amplitude (mean of gaps): mean +- SEM, each mouse."""
    v = common(amp[:, 1] - amp[:, 0])
    each = "  ".join(f"{m} {x:.2f}" for m, x in zip(mice, v))
    return f"    amplitude, {name}: {v.mean():.2f} +- {sem(v):.2f}  ({each})"


def offset(amp, lat):
    """Return post-exit time minus the in-port time at the same amplitude.

    The in-port curve is a straight line between neighboring in-port points,
    sorted by amplitude; post-exit amplitudes outside its range give NaN.
    """
    ok = np.isfinite(amp[0])
    if not ok.any():
        return np.full(amp[1].shape, np.nan)
    order = np.argsort(amp[0][ok])
    a, t = amp[0][ok][order], lat[0][ok][order]
    inside = (amp[1] >= a[0]) & (amp[1] <= a[-1])
    return np.where(inside, lat[1] - np.interp(amp[1], a, t), np.nan)


def results(amp, lat):
    """Return (a) paired, (b) same-amplitude offset per mouse, and comparable points."""
    paired = common(lat[:, 1] - lat[:, 0])
    b = np.array([offset(a, t) for a, t in zip(amp, lat)])
    with np.errstate(all="ignore"):
        return paired, np.nanmean(b, axis=-1), f"{np.isfinite(b).sum()} of {b.size}"


def sem(x, axis=0):
    return np.nanstd(x, axis=axis, ddof=1) / np.sqrt(np.isfinite(x).sum(axis))


def line(name, mice, paired, same, n):
    def text(v):
        each = "  ".join(f"{m} {x:.1f}" for m, x in zip(mice, v))
        return f"{np.nanmean(v):.1f} +- {sem(v):.1f}  ({each})"

    return (
        f"{name}\n    (a) paired {text(paired)}\n"
        f"    (b) same amplitude {text(same)}; {n} points"
    )


def plot(root, traces, amp, lat):
    colors = list(PERIOD_COLORS.values())
    shade = np.linspace(0.35, 1, len(GAPS))
    with plt.rc_context(SLIDE_STYLE):
        fig = plt.figure(figsize=(15, 5))
        grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.32)
        axes = [fig.add_subplot(grid[0])]
        axes += [fig.add_subplot(grid[1], sharey=axes[0]), fig.add_subplot(grid[2])]
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.15, top=0.88)
        for letter, ax in zip("abc", axes):
            ax.text(
                -0.16, 1.06, letter, transform=ax.transAxes, weight="bold", fontsize=17
            )

        x = np.arange(-40, 120) + 0.5
        smooth = gaussian_filter1d(traces, 2, axis=-1)  # display only
        mean_trace, error = np.nanmean(smooth, 0), sem(smooth)
        for p, ax in enumerate(axes[:2]):
            for g, gap in enumerate(GAPS):
                color = 1 - shade[g] * (1 - np.array(to_rgb(colors[p])))
                m, e = mean_trace[p, g], error[p, g]
                ax.fill_between(x, m - e, m + e, color=color, alpha=0.2, lw=0)
                ax.plot(x, m, color=color, lw=2)
                ax.text(
                    0.97,
                    0.95 - 0.08 * g,
                    f"gap {gap} ms",
                    color=color,
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=12,
                )
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.set(xlim=(-40, 110), xticks=[0, 50, 100], xlabel="time from flash (ms)")
            ax.set_title(CONTEXTS[p], color=colors[p], fontsize=14)
        axes[0].set_ylabel("firing minus pre-stimulus\n(÷ mean rate)")

        ax = axes[2]
        for p in (0, 1):
            # mean, not nanmean: no point unless every mouse has a time
            ma, ml = amp[:, p].mean(0), lat[:, p].mean(0)
            xe, ye = sem(amp[:, p]), sem(lat[:, p])
            ax.plot(ma, ml, color=colors[p], lw=1.2, zorder=1)
            for g in range(len(GAPS)):
                color = 1 - shade[g] * (1 - np.array(to_rgb(colors[p])))
                ax.errorbar(
                    ma[g],
                    ml[g],
                    xerr=xe[g],
                    yerr=ye[g],
                    color=color,
                    marker="o",
                    ms=9,
                    capsize=0,
                    elinewidth=1.6,
                    zorder=2,
                )
        for p, y in [(0, 0.95), (1, 0.87)]:
            ax.text(
                0.97,
                y,
                CONTEXTS[p],
                color=colors[p],
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=13,
            )
        ax.set(
            xlabel="flash response amplitude\n(÷ mean rate)",
            ylabel="time to 25% of evoked spikes (ms)",
        )
        fig.savefig(root / "gain_latency.svg", bbox_inches="tight")
        fig.savefig(root / "gain_latency.png", bbox_inches="tight", dpi=150)
        plt.close(fig)


def demo():
    """Offset is zero on the in-port curve; evoked_time ignores gain, noise, late dips."""
    amp = np.array([[0.1, 0.2, 0.3, 0.4], [0.15, 0.25, 0.35, 0.5]])
    lat = np.array([[60.0, 50, 40, 30], [55.0, 45, 35, 0]])
    got = offset(amp, lat)
    assert np.allclose(got[:3], 0) and np.isnan(got[3]), got
    assert np.allclose(offset(amp, lat - [[0], [8]])[:3], -8)
    gap = amp.copy()
    gap[0, 3] = np.nan  # a NaN in-port amplitude must not remove the other points
    assert np.allclose(offset(gap, lat)[:2], 0), offset(gap, lat)

    t = np.arange(-40, 120) + 0.5
    broad = np.where(t > 20, (t - 20) * np.exp(-(t - 20) / 25), 0)
    broad /= broad.max()  # weak, broad response: peak 25 ms after onset at 20 ms
    rate = 0.8 * (1 + 0.5 * broad)  # counts per ms per flash
    true = peaks.evoked_time(rate, FRACTION)
    assert np.isclose(true, peaks.evoked_time(0.8 * (1 + 1.5 * broad), FRACTION))
    rng = np.random.default_rng(0)
    for n in (10, 150):
        got = peaks.evoked_time(rng.poisson(n * rate, (4000, t.size)) / n, FRACTION)
        bias = np.nanmean(got) - true
        print(f"n {n}: true {true:.1f} ms, bias {bias:+.2f} ms")
        assert abs(bias) < 0.5, bias
    none = peaks.evoked_time(rng.poisson(8, (4000, t.size)) / 10, FRACTION)
    print(f"no response: {np.isnan(none).mean():.0%} without a time")
    assert np.isnan(none).mean() > 0.9
    sharp = 1.5 * np.exp(-((t - 28) ** 2) / 50)
    dip = 0.5 * ((t > 45) & (t < 110))  # firing below baseline after the peak
    got = [peaks.evoked_time(1 + r, FRACTION) for r in (sharp, sharp - dip)]
    assert abs(got[1] - got[0]) < 0.5, got
    # A pure level change before and after the flash: the pre-stimulus baseline
    # counts it as evoked spikes, the 40 ms before the flash does not.
    for level in (-0.2, -0.1, 0.1, 0.2):
        shared = peaks.evoked_time(1 + level + sharp, FRACTION, baseline=1)
        own = peaks.evoked_time(1 + level + sharp, FRACTION)
        print(
            f"level {level:+.1f}: shift {shared - got[0]:+.1f} ms (own {own - got[0]:+.1f})"
        )
        assert np.isclose(own, got[0]) and (shared - got[0]) * level < 0
    print("demo passed")


def main(root):
    files = [root / "sessions" / f"{s}.npz" for s in SESSIONS]
    mice = [m for m in MICE if any(f.stem.startswith(m) for f in files)]
    data = [mouse_events([f for f in files if f.stem.startswith(m)]) for m in mice]
    w = [weights(e) for e, _ in data]
    done = [means(e, z, wi) for (e, z), wi in zip(data, w)]
    traces = np.array([d[0][0] for d in done])
    count = np.array([d[1] for d in done])
    amp, lat = measures(traces)
    rng = np.random.default_rng(1)
    split, early = split_all([[d] for d in data], rng)

    rows = [
        [mouse, c, gap, count[m, p, g], amp[m, p, g], split[m, p, g], lat[m, p, g]]
        for m, mouse in enumerate(mice)
        for p, c in enumerate(CONTEXTS)
        for g, gap in enumerate(GAPS)
    ]
    cols = [
        "mouse",
        "context",
        "gap",
        "flashes",
        "amplitude",
        "amplitude_split",
        "time25",
    ]
    df = pd.DataFrame(rows, columns=cols)
    print(df.to_string(index=False, float_format="%.3f"))
    df.to_csv(root / "gain_latency.csv", index=False)
    plot(root, traces, amp, lat)
    print("\npost-exit minus in-port time (ms), mean of mice +- SEM")
    print(line("main: 25% of evoked spikes, 0-80 ms", mice, *results(amp, lat)))
    print(f"    undefined times: {np.isnan(lat).sum()} of {lat.size}")
    early_peaks(mice, traces, early)
    print(amplitude_line("same trials", mice, amp))
    print(amplitude_line("halves of the trials", mice, split))
    print(line("main, amplitude from halves of the trials", mice, *results(split, lat)))
    level = traces[..., :40].mean(-1)
    print("    pre-flash level minus pre-stimulus (in-port, post-exit; mean of gaps):")
    for m, mouse in enumerate(mice):
        print(f"      {mouse} {np.round(np.nanmean(level[m], -1), 3).tolist()}")

    print("\ncheck: baseline = the 40 ms before each flash")
    local = [
        mouse_events([f for f in files if f.stem.startswith(m)], True) for m in mice
    ]
    tr = np.array([means(e, z, weights(e))[0][0] for e, z in local])
    a, t = measures(tr)
    print(line("40 ms before each flash", mice, *results(a, t)))
    print(f"    undefined times: {np.isnan(t).sum()} of {t.size}")
    split, early = split_all([[d] for d in local], rng)
    early_peaks(mice, tr, early)
    print(amplitude_line("same trials", mice, a))
    print(amplitude_line("halves of the trials", mice, split))
    print(line("(b) with amplitude from halves", mice, *results(split, t)))

    print("\ncheck: flash minus empty slot (no 40 ms offset correction)")
    empty = [
        mouse_events([f for f in files if f.stem.startswith(m)], flash=False)
        for m in mice
    ]
    tr0 = np.array([means(e, z, weights(e))[0][0] for e, z in empty])
    a, t = measures(traces - tr0)
    print(line("flash minus empty slot", mice, *results(a, t)))
    print(f"    undefined times: {np.isnan(t).sum()} of {t.size}")
    split, early = split_all(zip(data, empty), rng)
    early_peaks(mice, traces - tr0, early)
    print(amplitude_line("same trials", mice, a))
    print(amplitude_line("halves of the trials", mice, split))
    print(line("(b) with amplitude from halves", mice, *results(split, t)))

    print("\ncheck: fraction x window")
    for fraction in (0.10, 0.25, 0.50):
        for end in (50, 70, 80, 100):
            r = results(*measures(traces, fraction, end))
            print(line(f"{fraction:.2f}, 0-{end} ms", mice, *r))

    print("\ncheck: only flashes with the next flash >=80 ms later")
    iso = []
    for e, z in data:
        keep = (e.next_ms >= ISOLATED_MS).to_numpy()
        e, z = e[keep].reset_index(drop=True), z[keep]
        tr, c = means(e, z, weights(e))
        iso.append(tr[0])
        print("    flashes (in-port, post-exit by gap):", c.tolist())
    print(line("isolated", mice, *results(*measures(np.array(iso)))))

    # The baseline of a 120 ms gap holds the tail of the previous response.
    print("\ncheck: all gaps", ALL_GAPS)
    full = []
    for e, z in data:
        e = e.assign(g3=MERGE_ALL[e.gap])
        tr, c = means(e, z, weights(e), len(ALL_GAPS))
        full.append(tr[0])
        print("    flashes (in-port, post-exit by gap):", c.tolist())
    for end in (50, 80):
        a, t = measures(np.array(full), end_ms=end)
        print(line(f"gap >=120 ms, 0-{end} ms", mice, *results(a, t)))
        print(amplitude_line(f"gap >=120 ms, 0-{end} ms", mice, a))

    rng = np.random.default_rng(0)
    print("\ncheck: count bias, in-port drawn down to the post-exit count (ms)")
    for m, ((e, z), wi) in enumerate(zip(data, w)):
        bias = []
        for g in range(len(GAPS)):
            k = np.flatnonzero((e.post == 0) & (e.g3 == g) & (wi[0] > 0))
            draw = np.zeros((DRAWS, len(k)))
            for d in range(DRAWS):
                draw[d, rng.choice(len(k), count[m, 1, g], replace=False)] = 1
            sub = draw * wi[0, k]
            tr = sub @ z[k] / sub.sum(1, keepdims=True)
            bias.append(
                np.nanmean(peaks.evoked_time(tr, FRACTION, 80, 0)) - lat[m, 0, g]
            )
        print(f"    {mice[m]}: by gap {np.round(bias, 2).tolist()}")

    print("\ncheck: trial bootstrap, 95% interval per mouse (ms)")
    for m, (e, z) in enumerate(data):
        ids = np.unique(e.session * 1e5 + e.trial, return_inverse=True)[1].ravel()
        copies = np.zeros((DRAWS, ids.max() + 1))
        for s in e.session.unique():
            k = np.unique(ids[(e.session == s).to_numpy()])
            for d in range(DRAWS):
                np.add.at(copies[d], rng.choice(k, len(k)), 1)
        wb = weights(e, e.weight.to_numpy() * copies[:, ids])
        a, t = measures(means(e, z, wb)[0])
        paired, same, _ = zip(
            *(results(a[d : d + 1], t[d : d + 1]) for d in range(DRAWS))
        )
        for name, v in [("(a)", paired), ("(b)", same)]:
            lo, hi = np.nanpercentile(np.concatenate(v), [2.5, 97.5])
            ok = np.isfinite(np.concatenate(v)).mean()
            print(f"    {mice[m]} {name} {lo:.1f} to {hi:.1f} ({ok:.0%} draws defined)")


if __name__ == "__main__":
    demo() if sys.argv[1] == "--demo" else main(Path(sys.argv[1]))
