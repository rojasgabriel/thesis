"""Does the in-port flash response come earlier after a longer IFI, or only get larger?

Averages only: no model fit. The plan below was fixed on 2026-12-22, before the
result was seen (Gabriel, in the coordinating thread). Two corrections were made
on 2026-12-23 after the review, when the first result was known: the thinning
probability q of the noise control, and split halves with no trace, which are
now left out of the size at the own peak. The rule for "resolved" and the
reading of the post-exit difference (last items below) were also made stricter
then. The windows, groups, contrasts and units did not change.

Question: the growth of the in-port response from an IFI of 80 ms to one of
280 ms or more is read in a fixed window (25 to 45 ms). After a last IFI of 40
to 120 ms much of the in-port response comes at 50 to 95 ms (seen in PR 164, not
merged). So part of the growth can be a shift in time. If the
response comes earlier after a long IFI, the adaptation and the earlier
post-exit response can be one effect. Then the post-exit minus in-port
difference in time must go away at the same IFI. This test tries to break that
hypothesis.

- Sessions and units: the 4 main sessions, the fitted units of `MODEL` with a
  mean rate of `in_port_vs_exit.MIN_RATE_HZ` or more (438), all response
  signs, each ÷ its mean rate, then the mean over the units of a mouse. Raw
  1 ms counts; nothing is smoothed for a measure (the traces in a are drawn
  with a 2 ms Gaussian).
- Events: each 40 ms slot of the stimulus (1 s from the first flash) after the
  first flash, with a flash (a flash) or without (an empty slot), with its
  window (-40 to 120 ms) in the valid bins. In-port: the window ends before the
  center exit. Post-exit: the flash or slot is at or after the exit. The first
  flash is not used, only for the baseline.
- Last IFI: the time from the last flash before the event. Groups (`GROUPS`):
  80, 120, 160, 200-240 and 280 ms or more. 40 ms is only a check, because the
  responses overlap most there. A group is in the main results only if each
  mouse has `MIN_FLASHES` matched flashes or more in it in-port; the counts are
  printed for all groups.
- Response: flash minus empty slot. In each period and group, flashes and
  empty slots are compared only in a cell of the same last IFI (40 ms slots,
  280 ms or more is one) and the same slot in the trial. In a cell both get the
  same total weight, n1 n2 / (n1 + n2); cells with one kind only are out.
  Baseline: the pre-stimulus rate of each unit (-40 to 0 ms before the first
  flash of the trial); it is the same for every event, so it cancels in flash
  minus empty slot. Check: flash minus empty slot from -40 to 0 ms, about 0.
- Timing: the 25% time, `peaks.evoked_time` (fraction 0.25, `baseline=0`) with
  the same end, `END_MS` = 80 ms, for every IFI. Main contrast: 280 ms or more
  minus 80 ms, in-port. Also the slope of the 25% time over the main groups,
  against the mean last IFI of the used flashes of each group (ms per 100 ms).
- The next flash: it can respond inside the window after a short IFI. The same
  end is used for all groups, and the check "isolated" keeps only events with
  no flash for 120 ms or more after them.
- Noise: a small response can look late only because of noise. Control: in
  each of `DRAWS` draws, the flashes and empty slots of the 280 ms group are
  subsampled to the counts of the 80 ms group (a group with fewer keeps all),
  and each spike is kept with the probability q. The 25% time does not change
  with the size; the noise does. Thinning scales the response by q and the
  Poisson noise SD by sqrt(q). The noise variance of flash minus empty slot is
  also proportional to V, the sum of the squared cell weights ÷ the square of
  their sum, flashes plus empty slots (`noise_factor`), so it is larger with
  fewer events. The response-to-noise ratio of the 80 ms group thus needs
  q = (size 80 ms ÷ size 280 ms)^2 x V of the draw ÷ V of the 80 ms group
  (sizes at the own peak; the same baseline rate in both groups; the noise of
  the evoked spikes is left out). q cannot be above 1: then the
  response-to-noise ratio of the 280 ms group is already below that of the 80 ms
  group, the match is not reached, and the value of that mouse is no control for
  noise. If a size is not above 0
  there is no ratio to match and no thinning. Both cases are printed for each
  mouse, with the median 25% time of the draws, the share of draws with no
  defined time, and the reached part of the ratio, sqrt(q ÷ q needed).
- Size without a fixed window: the mean within `PEAK_HALF_MS` of the own peak
  of each group (search 0 to `END_MS`), the peak time from one half of the
  trials and the value from the other half (`SPLITS` random halves, both ways;
  a pair with a half that has no trace, because no cell has both kinds, is left
  out, and the share is printed). Next to it the fixed window (`FIXED`): 25 to
  45 ms in-port, 15 to 35 ms post-exit. Growth = 280 ms or more minus 80 ms. The
  part of the fixed-window growth that is not in the own-peak growth is a shift
  in time.
- Post-exit: the same measures by IFI, and post-exit minus in-port at the same
  IFI. A difference in time that stays at the same IFI speaks against
  adaptation to the last flash as the full explanation of the earlier post-exit
  response, but only if its interval leaves out 0. The post-exit time is not
  defined in each mouse at each IFI, so the post-exit means at different IFIs
  come from different sets of mice, and no trend over IFI can be read from them.

Sampling unit: the mouse. Mean of the mice ± SEM, the value of each mouse, and
the 95% t interval over the mice (df = mice - 1). A mouse with no defined value
is left out of that mean; the number of mice is printed. One rule for growth and
shift: an effect is resolved only if this interval leaves out 0.

Figure: a, in-port flash minus empty slot by last IFI (mean of the mice ± SEM);
b, 25% time against last IFI, in-port and post-exit, with the number of mice of
each post-exit mean; c, growth (280 ms or more minus 80 ms) in the fixed window
against growth at the own peak. Writes
results/glm/flash_ifi_timing.json and figures/glm/flash_ifi_timing.svg; run
`checks` first:

    uv run python -m thesis.ephys.analyses.glm.flash_ifi_timing
"""

import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import gaussian_filter1d

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.checks import OUT
from thesis.ephys.analyses.glm.fit import build_unit_counts
from thesis.ephys.analyses.glm.flash_by_ifi import PERIODS, shade
from thesis.ephys.analyses.glm.in_port_vs_exit import MIN_RATE_HZ
from thesis.ephys.analyses.glm.peaks import LAGS_MS, evoked_time, window_peak
from thesis.ephys.units import fetch_unit_table
from thesis.plotting import (
    FIGURE_STYLE,
    REFERENCE_COLOR,
    label_panels,
    mouse_marker,
    save_figure,
)

MODEL = "M5"  # only for its unit list and its trials
STIMULUS_SLOTS = 25
GROUPS = {1: "40", 2: "80", 3: "120", 4: "160", 5: "200-240", 7: "≥280"}
CHECK_GROUPS = [1]  # 40 ms: a check only
SHORT, LONG = 2, 7
END_MS = 80
FIXED = {"in-port": (25, 45), "post-exit": (15, 35)}
MIN_FLASHES = 20
DRAWS = 200
SPLITS = 50
MS = LAGS_MS + 0.5  # centers of the 1 ms bins
OUTPUT = Path("results/glm/flash_ifi_timing")
GROUPS_KEY = {v: k for k, v in GROUPS.items()}
MEASURES = ["25% time (ms)", "fixed window", "own peak, split half", "-40 to 0 ms"]


def group_of(last):
    """Return the IFI group of each last IFI (40 ms slots)."""
    return np.select([last >= 7, last >= 5], [7, 5], last)


def load(session):
    """Return the events, their population traces, the spike counts of the
    280 ms group, and the scale of each unit (counts to trace)."""
    root = OUT / MODEL / session
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    centers, start_s = prepared["relative_centers"], prepared["alignments"]
    valid = dmat._valid_bin_mask(prepared).reshape(len(trials), -1)
    rows, windows = [], []
    for i, (_, trial) in enumerate(trials.iterrows()):
        times = np.asarray(trial["stim_pulse_times_s"], float)
        slots = np.rint((times - times[0]) / dmat.FLASH_SLOT_S).astype(int)
        for slot in range(STIMULUS_SLOTS):
            flash, before = slot in slots, slots[slots < slot]
            time = times[0] + slot * dmat.FLASH_SLOT_S
            if flash:
                time = times[slots == slot][0]
            bins = (
                int(np.rint((time - start_s[i] - centers[0]) / dmat.BINWIDTH_S))
                + LAGS_MS
            )
            if bins[0] < 0 or bins[-1] >= len(centers) or not valid[i, bins].all():
                continue
            post = time >= trial["center_exit_s"]
            if not post and centers[bins[-1]] + start_s[i] >= trial["center_exit_s"]:
                continue
            rows.append(
                dict(
                    trial=i,
                    post=int(post),
                    flash=flash,
                    slot=slot,
                    last=slot - before[-1] if len(before) else 0,
                    following=min(slots[slots > slot], default=99) - slot,
                )
            )
            windows.append(i * len(centers) + bins)
    e, windows = pd.DataFrame(rows), np.array(windows)
    e["group"] = group_of(e["last"].to_numpy())

    subject, stamp = session.split("_", 1)
    data = pickle.loads((OUT / MODEL / "checks_units.pkl").read_bytes())
    units = next(d["units"] for d in data if d["subject"] == subject)
    units = [u for u in units if u["mean_rate_hz"] >= MIN_RATE_HZ]
    table = fetch_unit_table(subject, stamp, 1, 0, include_metrics=False)
    spikes = table.set_index("unit_id")["spike_times_s"]
    scale = np.array(
        [1 / dmat.BINWIDTH_S / u["mean_rate_hz"] / len(units) for u in units]
    )
    long = np.flatnonzero((e.group == LONG) & (e.slot > 0))
    trace = np.zeros(windows.shape)
    counts = np.zeros((len(long), len(units), windows.shape[1]), np.uint8)
    for k, u in enumerate(units):
        c = build_unit_counts(start_s, spikes[u["id"]])
        trace += c[windows] * scale[k]
        counts[:, k] = c[windows[long]]
    return e, trace, counts, long, scale


def weights(cell, flash, trial_weight):
    """Return the weight of each event: in a cell, flashes and empty slots get the
    same total, n1 n2 / (n1 + n2); 0 in a cell with one kind only."""
    ids = np.unique(cell, axis=0, return_inverse=True)[1].ravel()
    n = np.zeros((ids.max() + 1, 2))
    np.add.at(n, (ids, flash.astype(int)), trial_weight)
    with np.errstate(divide="ignore", invalid="ignore"):
        total = np.nan_to_num(n[:, 0] * n[:, 1] / n.sum(1))
        return np.nan_to_num(trial_weight * total[ids] / n[ids, flash.astype(int)])


def added(z, w, flash):
    """Return flash minus empty slot, the weighted means of `z` (event, ms)."""
    f, x = w * flash, w * ~flash
    if f.sum() == 0 or x.sum() == 0:
        return np.full(z.shape[1], np.nan)
    return f @ z / f.sum() - x @ z / x.sum()


def noise_factor(w, flash):
    """Return the noise variance of `added` for a variance of 1 of each event."""
    with np.errstate(invalid="ignore"):
        return sum((v**2).sum() / v.sum() ** 2 for v in (w[flash], w[~flash]))


def cells(e, rows):
    return np.column_stack([e["last"].clip(upper=7), e.slot])[rows]


def own_peak(e, z, rows, rng):
    """Return the split-half size at the own peak of flash minus empty slot, and
    the share of values left out because a half has no trace."""
    trial, flash, cell = (
        e.trial.to_numpy()[rows],
        e.flash.to_numpy()[rows],
        cells(e, rows),
    )
    names, ids = np.unique(trial, return_inverse=True)
    values = []
    for _ in range(SPLITS):
        half = rng.permutation(len(names))[ids] < len(names) // 2
        y = [
            added(z[rows], weights(cell, flash, (half == h).astype(float)), flash)
            for h in (True, False)
        ]
        for a, b in ((0, 1), (1, 0)):
            # argmax of a NaN trace is its first bin: a false window
            ok = np.isfinite(y[a]).all() and np.isfinite(y[b]).all()
            values.append(window_peak(y[b], MS, y[a], end_ms=END_MS) if ok else np.nan)
    out = np.isnan(values)
    return float(np.nanmean(values)) if not out.all() else np.nan, float(out.mean())


def measures(e, z, rows, period, rng):
    """Return the measures of one group of events."""
    flash = e.flash.to_numpy()[rows]
    w = weights(cells(e, rows), flash, np.ones(len(rows)))
    y = added(z[rows], w, flash)
    lo, hi = FIXED[period]
    own, left_out = own_peak(e, z, rows, rng)
    return {
        "25% time (ms)": float(evoked_time(y, 0.25, END_MS, baseline=0)),
        "fixed window": float(y[(MS >= lo) & (MS < hi)].mean()),
        "own peak, split half": own,
        "split halves left out": left_out,
        "-40 to 0 ms": float(y[:40].mean()),
        "flashes": int((w[flash] > 0).sum()),
        "empty slots": int((w[~flash] > 0).sum()),
        "mean last IFI (ms)": float(
            40 * np.average(e["last"].to_numpy()[rows][flash], weights=w[flash])
        )
        if w[flash].sum() > 0
        else np.nan,
    }, y


def thinned(e, z, counts, long, scale, rows_short, rows_long, ratio, rng):
    """Return the 25% times of `DRAWS` draws of the 280 ms group, subsampled to
    the counts of the 80 ms group and thinned to its response-to-noise ratio, and
    the q that each draw needs. `ratio`: size 80 ms ÷ size 280 ms, or NaN."""
    flash = e.flash.to_numpy()
    where = {r: k for k, r in enumerate(long)}
    w = weights(cells(e, rows_short), flash[rows_short], np.ones(len(rows_short)))
    noise_short = noise_factor(w, flash[rows_short])
    times, needed = [], []
    for _ in range(DRAWS):
        rows = np.concatenate(
            [
                rng.choice(
                    rows_long[flash[rows_long] == f],
                    min(n, (flash[rows_long] == f).sum()),
                    replace=False,
                )
                for f in (True, False)
                for n in [(flash[rows_short] == f).sum()]
            ]
        )
        w = weights(cells(e, rows), flash[rows], np.ones(len(rows)))
        q = ratio**2 * noise_factor(w, flash[rows]) / noise_short
        y = z[rows]
        if q < 1:
            c = counts[[where[r] for r in rows]]
            y = np.einsum("eum,u->em", rng.binomial(c, q), scale)
        needed.append(q)
        times.append(evoked_time(added(y, w, flash[rows]), 0.25, END_MS, baseline=0))
    return np.array(times, float), np.array(needed, float)


def mouse_job(session):
    """Return the rows of the table of one mouse and its in-port traces."""
    e, z, counts, long, scale = load(session)
    rng = np.random.default_rng(int(session[3:6]))
    noise_rng = np.random.default_rng([int(session[3:6]), 1])
    later = (e.slot > 0).to_numpy()
    out, traces = [], {}
    for p, period in enumerate(PERIODS):
        for view, keep in (
            ("main", later),
            ("isolated", later & (e.following >= 3).to_numpy()),
        ):
            for g, label in GROUPS.items():
                rows = np.flatnonzero(
                    keep & (e.post == p).to_numpy() & (e.group == g).to_numpy()
                )
                values, y = measures(e, z, rows, period, rng)
                out.append(
                    dict(
                        mouse=session[:6], period=period, view=view, ifi=label, **values
                    )
                )
                if view == "main" and period == "in-port":
                    traces[label] = y
        # noise control, main view: the 280 ms group at the response-to-noise
        # ratio of the 80 ms group, if q is not limited to 1
        short = np.flatnonzero(
            later & (e.post == p).to_numpy() & (e.group == SHORT).to_numpy()
        )
        long_rows = np.flatnonzero(
            later & (e.post == p).to_numpy() & (e.group == LONG).to_numpy()
        )
        size = {
            r["ifi"]: r["own peak, split half"]
            for r in out
            if r["period"] == period and r["view"] == "main"
        }
        a, b = size[GROUPS[SHORT]], size[GROUPS[LONG]]
        ratio = a / b if a > 0 and b > 0 else np.nan
        times, needed = thinned(
            e, z, counts, long, scale, short, long_rows, ratio, noise_rng
        )
        q = np.fmin(needed, 1)  # 1 without a ratio
        out.append(
            {
                "mouse": session[:6],
                "period": period,
                "view": "noise control",
                "ifi": GROUPS[LONG],
                "25% time (ms)": float(np.nanmedian(times)),
                "undefined": float(np.isnan(times).mean()),
                "q": float(np.median(q)),
                "q needed": float(np.median(needed)),
                "reached": float(np.median(np.sqrt(q / needed))),
                "limited": float((needed > 1).mean()),
            }
        )
    first = (e.slot == 0).to_numpy()
    print(
        f"{session}: {len(scale)} units, pre-stimulus level {z[first, :40].mean():.3f}"
    )
    return out, (session[:6], traces)


def summary(values):
    """Mean of the mice ± SEM, 95% t interval, each mouse; NaN mice left out."""
    v = pd.Series(values).dropna()
    n = len(v)
    sem = v.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    half = stats.t.ppf(0.975, n - 1) * sem if n > 1 else np.nan
    return {
        "mean": float(v.mean()),
        "sem": float(sem),
        "t_interval_95": [float(v.mean() - half), float(v.mean() + half)],
        "mice": int(n),
        "each mouse": {k: round(float(x), 2) for k, x in v.items()},
    }


def text(s):
    lo, hi = s["t_interval_95"]
    each = ", ".join(f"{k} {x:+.2f}" for k, x in s["each mouse"].items())
    return f"{s['mean']:+.2f} ± {s['sem']:.2f} [{lo:+.2f}, {hi:+.2f}] ({s['mice']} mice: {each})"


def summarize(df):
    """Print and return the summaries; each value is a Series over the mice."""
    report = {}

    def put(key, values):
        report[key] = r = summary(values)
        print(" | ".join(key), "|", text(r))

    def get(view, period, ifi, measure):
        g = df[(df.view == view) & (df.period == period) & (df.ifi == ifi)]
        return g.set_index("mouse")[measure]

    enough = [
        ifi
        for k, ifi in GROUPS.items()
        if k not in CHECK_GROUPS
        and (get("main", "in-port", ifi, "flashes") >= MIN_FLASHES).all()
    ]
    print(
        "groups with",
        MIN_FLASHES,
        "matched in-port flashes or more in each mouse:",
        enough,
    )
    for view in ("main", "isolated"):
        for period in PERIODS:
            for ifi in GROUPS.values():
                n = get(view, period, ifi, "flashes").astype(int)
                x = get(view, period, ifi, "empty slots").astype(int)
                print(
                    view,
                    "|",
                    period,
                    "|",
                    ifi,
                    "ms | flashes / empty slots:",
                    ", ".join(f"{m} {n[m]}/{x[m]}" for m in n.index),
                )
                out = get(view, period, ifi, "split halves left out")
                if out.any():
                    print(
                        "   split halves left out (no trace):",
                        ", ".join(f"{m} {v:.0%}" for m, v in out.items()),
                    )
                for measure in MEASURES:
                    put((view, period, ifi, measure), get(view, period, ifi, measure))
            for measure in MEASURES[:3]:
                put(
                    (view, period, "≥280 minus 80", measure),
                    get(view, period, GROUPS[LONG], measure)
                    - get(view, period, GROUPS[SHORT], measure),
                )
            slopes = {}
            for mouse in df.mouse.unique():
                x = np.array(
                    [get(view, period, i, "mean last IFI (ms)")[mouse] for i in enough]
                )
                t = np.array(
                    [get(view, period, i, "25% time (ms)")[mouse] for i in enough]
                )
                ok = np.isfinite(x) & np.isfinite(t)
                slopes[mouse] = (
                    100 * np.polyfit(x[ok], t[ok], 1)[0] if ok.sum() >= 3 else np.nan
                )
            put(
                (
                    view,
                    period,
                    "slope over " + ", ".join(enough),
                    "25% time, ms per 100 ms",
                ),
                pd.Series(slopes),
            )
        for ifi in GROUPS.values():
            for measure in MEASURES[:3]:
                put(
                    (view, "post-exit minus in-port", ifi, measure),
                    get(view, "post-exit", ifi, measure)
                    - get(view, "in-port", ifi, measure),
                )
    for period in PERIODS:
        n = df[(df.view == "noise control") & (df.period == period)].set_index("mouse")
        short = get("main", period, GROUPS[SHORT], "25% time (ms)")
        put(
            ("noise control", period, "≥280 thinned", "25% time (ms)"),
            n["25% time (ms)"],
        )
        put(
            ("noise control", period, "≥280 thinned minus 80", "25% time (ms)"),
            n["25% time (ms)"] - short,
        )
        for m, r in n.iterrows():
            why = (
                "NO MATCH: a size is not above 0"
                if np.isnan(r["q needed"])
                else f"needed {r['q needed']:.2f}, {r.reached:.0%} of the ratio reached"
                + f" | MATCH NOT REACHED in {r.limited:.0%} of draws" * (r.limited > 0)
            )
            print(f"   {m}: undefined draws {r.undefined:.0%}, q {r.q:.2f}, {why}")
    return report


def plot(df, traces, report):
    mice = sorted(traces)
    color = {p: c for p, (c, _) in PERIODS.items()}
    x_of = {"80": 80, "120": 120, "160": 160, "200-240": 220, "≥280": 300}
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(
            1, 3, figsize=(11.5, 3.3), gridspec_kw=dict(wspace=0.45)
        )
        a, b, c = axes
        for ifi in x_of:
            y = gaussian_filter1d([traces[m][ifi] for m in mice], 2)
            mean, sem = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(mice))
            k = GROUPS_KEY[ifi]
            tint = shade(color["in-port"], k)
            a.fill_between(MS, mean - sem, mean + sem, color=tint, alpha=0.15, lw=0)
            a.plot(MS, mean, color=tint, lw=1.2)
            a.text(
                0.03,
                0.97 - 0.08 * list(x_of).index(ifi),
                f"{ifi} ms",
                color=shade(color["in-port"], k),
                transform=a.transAxes,
                va="top",
                fontsize=6.5,
            )
        a.text(
            0.03,
            0.97 - 0.08 * len(x_of),
            f"{len(mice)} mice",
            transform=a.transAxes,
            va="top",
            fontsize=7,
            color="0.4",
        )
        lo, hi = FIXED["in-port"]
        for t in (lo, hi):
            a.axvline(t, color=REFERENCE_COLOR, lw=0.6, ls=":")
        a.text(
            (lo + hi) / 2,
            1.0,
            "fixed\nwindow",
            transform=a.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=6.5,
            color="0.4",
        )
        a.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.7)
        a.axhline(0, color=REFERENCE_COLOR, lw=0.6)
        a.set(
            xlim=(-40, 110),
            xlabel="time from the flash (ms)",
            ylabel="in-port flash minus empty slot\n(÷ mean rate)",
        )
        main = df[df.view == "main"]
        for j, period in enumerate(PERIODS):
            shift = -4 + 8 * j
            for ifi, x in x_of.items():
                v = main[(main.period == period) & (main.ifi == ifi)].set_index(
                    "mouse"
                )["25% time (ms)"]
                for m in mice:
                    b.plot(
                        x + shift,
                        v[m],
                        mouse_marker(m),
                        color=color[period],
                        alpha=0.35,
                        ms=3.5,
                        mew=0,
                    )
                s = report["main", period, ifi, "25% time (ms)"]
                b.errorbar(
                    x + shift,
                    s["mean"],
                    s["sem"],
                    fmt="_",
                    color=color[period],
                    ms=9,
                    mew=1.5,
                    lw=1.2,
                )
                if period == "post-exit":
                    b.text(
                        x,
                        0.98,
                        f"{s['mice']} mice" if ifi == "80" else s["mice"],
                        color=color[period],
                        transform=b.get_xaxis_transform(),
                        ha="center",
                        va="top",
                        fontsize=7,
                    )
            slope = next(
                v
                for key, v in report.items()
                if key[:2] == ("main", period) and key[2].startswith("slope")
            )
            b.text(
                0,
                1.09 - 0.08 * j,
                f"{period}: slope "
                + f"{slope['mean']:+.1f} ± {slope['sem']:.1f}".replace("-", "−")
                + f" ms per 100 ms ({slope['mice']} mice)",
                color=color[period],
                transform=b.transAxes,
                va="bottom",
                fontsize=6.5,
            )
        b.set_xticks(list(x_of.values()), list(x_of))
        b.set(
            xlim=(48, 325),
            ylim=(0, 72),
            xlabel="last IFI (ms)",
            ylabel="25% time, flash minus\nempty slot (ms)",
        )
        for period in PERIODS:
            sub = main[main.period == period].set_index(["ifi", "mouse"])
            fx = (
                sub.loc[GROUPS[LONG], "fixed window"]
                - sub.loc[GROUPS[SHORT], "fixed window"]
            )
            own = (
                sub.loc[GROUPS[LONG], "own peak, split half"]
                - sub.loc[GROUPS[SHORT], "own peak, split half"]
            )
            for m in mice:
                c.plot(
                    own[m],
                    fx[m],
                    mouse_marker(m),
                    color=color[period],
                    alpha=0.35,
                    ms=4,
                    mew=0,
                )
            c.errorbar(
                own.mean(),
                fx.mean(),
                xerr=own.sem(),
                yerr=fx.sem(),
                fmt="o",
                color=color[period],
                ms=5,
                lw=1.2,
            )
        lim = np.array(c.get_xlim() + c.get_ylim())
        lim = (min(lim.min(), 0), lim.max())
        c.plot(lim, lim, color=REFERENCE_COLOR, ls="--", lw=0.7)
        c.axhline(0, color=REFERENCE_COLOR, lw=0.6)
        c.axvline(0, color=REFERENCE_COLOR, lw=0.6)
        c.set(
            xlabel="growth at the own peak,\n≥280 minus 80 ms (÷ mean rate)",
            ylabel="growth in the fixed window,\n≥280 minus 80 ms (÷ mean rate)",
        )
        label_panels(axes, x=-0.25)
        return save_figure(fig, OUTPUT)


def demo():
    """Check `weights` and `added` on made-up events."""
    cell = np.array([[1, 0], [1, 0], [1, 0], [2, 0], [2, 0], [3, 0]])
    flash = np.array([True, False, False, True, False, True])
    w = weights(cell, flash, np.ones(6))
    assert np.allclose(w, [2 / 3, 1 / 3, 1 / 3, 0.5, 0.5, 0]), w
    z = np.array([[3.0], [1.0], [1.0], [5.0], [2.0], [9.0]])
    assert np.allclose(
        added(z, w, flash), (2 / 3 * 3 + 0.5 * 5) / (7 / 6) - (2 / 3 + 1) / (7 / 6)
    )
    assert np.isclose(noise_factor(np.ones(5), np.array([1, 1, 0, 0, 0], bool)), 5 / 6)
    half = weights(cell, flash, np.array([1.0, 0, 1, 1, 0, 1]))
    assert np.isfinite(half).all() and half[1] == 0, half
    assert list(group_of(np.array([1, 2, 4, 5, 6, 7, 12]))) == [1, 2, 4, 5, 5, 7, 7]


def main():
    demo()
    with Pool(len(SESSIONS)) as pool:
        done = pool.map(mouse_job, sorted(SESSIONS))
    df = pd.DataFrame([r for rows, _ in done for r in rows])
    traces = dict(t for _, t in done)
    report = summarize(df)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT.with_suffix(".csv"), index=False)
    OUTPUT.with_suffix(".json").write_text(
        json.dumps({" | ".join(k): v for k, v in report.items()}, indent=1)
    )
    print(plot(df, traces, report))


if __name__ == "__main__":
    main()
