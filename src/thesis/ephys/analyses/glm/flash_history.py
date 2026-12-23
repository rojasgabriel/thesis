"""Does the flash response depend only on the last IFI, or also on the flash before?

Averages only: no model fit. The answer decides the form of an adaptation term:
a term that starts again at each flash knows only the last IFI (flash n-1 to n).
The published prediction is that the earlier flashes matter too. In Li &
Glickfeld, 2023 (mouse V1, layer 2/3, awake, pairs of 0.1 s gratings), firing
recovers with a time constant of 0.82 s, and the suppression of the synaptic
currents accumulates and saturates over repeated stimuli. Their shortest interval
was 0.25 s, so they have no data for most IFIs of this task.

Comparison: at the same last IFI, the response to flash n after a short IFI
before (40 or 80 ms) minus the response after a long IFI before (160 ms or
more). An IFI before of 120 ms is in neither group. In-port and post-exit apart.

- Main test, one for each period: last IFI of 160 ms or more, where the response
  to flash n-1 has ended. Last IFIs of 40, 80 and 120 ms are the second result:
  there the responses overlap.
- Response: flash minus empty slot. An empty slot is a 40 ms slot of the stimulus
  (1 s from the first flash) with no flash. It has the same last IFI (time since
  the last flash), the same group of the IFI before, the same period and the same
  turn side. The subtraction takes off the responses to the flashes before and the
  firing level after that history. It is exact only if responses add. The next
  flash comes 40 ms later or more, so its response is not in the window.
- Window: `peaks.shared_window` on raw 1 ms bins, 25 to 45 ms in-port and 15 to
  35 ms post-exit. Baseline: the pre-stimulus rate of each unit, -40 to 0 ms before
  the first flash of the trial, the same for all conditions. It cancels in flash
  minus empty slot. Also printed for the same flashes: flash minus pre-stimulus,
  and the check "40 ms before each flash".
- Matching: short and long are compared only in a cell = last IFI (each 40 ms
  slot; 280 ms or more is one slot) x turn side. A short IFI is more frequent at
  high flash rates, which are rewarded on the right, and the post-exit response
  depends on the turn side. A cell needs flashes and empty slots of both groups.
  Its weight is 1 / (sum of 1 / n of the four groups), the same for the four.
  Checks: without the turn side; also the same time (in-port: 200 ms steps from
  the first flash; post-exit: 80 ms steps from the exit).
- Late part, a check chosen after the traces were seen: flash minus empty slot from
  50 to 95 ms. After a last IFI of 40 to 120 ms most of the response comes there, and
  the shared window misses it. The next flash can respond in it, so the view
  "isolated" keeps only flashes and empty slots with no flash for 120 ms or more
  after them.
- "mean" of the last IFIs: the mean of the four differences of a mouse.
- Second view: 3 or more flashes against 1 flash in the 300 ms before flash n
  (flash n-1 counts), at the same last IFI, with the first flash of the trial at
  least 320 ms before. It uses mostly the same flashes, so it is not independent.
- Units: the fitted units of the four sessions with a mean rate of
  `in_port_vs_exit.MIN_RATE_HZ` or more, all response signs, each ÷ its mean rate,
  then the mean over units. Windows (-40 to 120 ms) as in `flash_by_ifi`: valid
  bins only, and an in-port window ends before the center exit.
- Expected size ("scale"): the same comparison on the same flashes for a resource
  that each flash multiplies by a fraction (kept) and that recovers with a time
  constant: 214 ms (`flash_recovery`, in-port, saved; a check with pooled
  flash-excited units) or 820 ms (Li & Glickfeld, 2023). `SCALES` is not fitted
  here. In units of the fully recovered response.

Status of the results (2026-12-23). A check changed the steps of the method one by
one. It was made with scratch code that is not in this repository, so its numbers
cannot be made again from here. The late in-port effect (50 to 95 ms, short
minus long IFI before below 0) is probable, not proven. It is below 0 in all 14
in-port versions of the method, but the window was chosen after the traces were
seen, and the 95% interval includes 0 in 9 of the 14. The effect in the shared
window (25 to 45 ms in-port) depends on the method: it goes from -0.29 to +0.13
with single changes of the method (empty-slot subtraction, last IFIs, groups).
Do not use it.

Sampling unit: the mouse. Mean of the mice ± SEM between mice, paired t-test of
the four differences (df 3). The interval of one mouse resamples its trials
(`DRAWS`) and matches again. All mice stay in, also with few flashes; the counts
are printed.

Figure: a, the two histories; b, in-port and c, post-exit, flash minus empty slot:
left the trace of the main case (5 ms bins, mean of the mice ± SEM; light: short
IFI before, full color: long; gray: the shared window), right short minus long by
last IFI, in the shared window and in the late part (isolated); small markers: mice.
Writes flash_history.json and flash_history.svg; run `checks` first:

    uv run python -m thesis.ephys.analyses.glm.flash_history
"""

import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.checks import OUT
from thesis.ephys.analyses.glm.fit import build_unit_counts
from thesis.ephys.analyses.glm.flash_by_ifi import PERIODS, shade
from thesis.ephys.analyses.glm.in_port_vs_exit import MIN_RATE_HZ
from thesis.ephys.analyses.glm.peaks import (
    LAGS_MS,
    PEAK_HALF_MS,
    SHARED_PEAK_MS,
    shared_window,
    window_label,
)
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
LAST = {1: "40", 2: "80", 3: "120", 4: "≥160"}  # last IFI, 40 ms slots
MAIN = 4
MAIN_VIEW, MAIN_MATCH = "short minus long IFI before", "last IFI and side"
ISOLATED = MAIN_VIEW + ", isolated"
TRACE_MS = 5
DRAWS = 1000
# (kept, time constant in ms); kept 0: each flash starts the recovery again, so
# only the last IFI counts
SCALES = [(0.0, 214), (0.5, 214), (0.8, 214), (0.5, 820), (0.8, 820)]
MEASURES = ["flash minus empty slot", "pre-stimulus", "40 ms before each flash"]
LATE, LATE_MS = "late part, flash minus empty slot", (50, 95)


def resource(slots, kept, tau):
    """Return the response to each flash, first flash = 1."""
    out = [1.0]
    for gap in np.diff(slots) * 40:
        out.append(1 - (1 - kept * out[-1]) * np.exp(-gap / tau))
    return np.array(out)


def load(session):
    """Return one row per flash or empty slot and its population trace, 1 ms bins."""
    root = OUT / MODEL / session
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    centers, start_s = prepared["relative_centers"], prepared["alignments"]
    valid = dmat._valid_bin_mask(prepared).reshape(len(trials), -1)
    rows, windows = [], []
    for i, (_, trial) in enumerate(trials.iterrows()):
        times = np.asarray(trial["stim_pulse_times_s"], float)
        slots = np.rint((times - times[0]) / dmat.FLASH_SLOT_S).astype(int)
        states = [resource(slots, *scale) for scale in SCALES]
        for slot in range(STIMULUS_SLOTS):
            flash, before = slot in slots, slots[slots < slot]
            if slot and len(before) < 2:
                continue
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
                    last=slot - before[-1] if slot else 0,
                    before=before[-1] - before[-2] if slot else 0,
                    following=min(slots[slots > slot], default=99) - slot,
                    recent=int((slot - before <= 7).sum()),  # in the 300 ms before
                    side=trial["response"],
                    since_exit=1000 * (time - trial["center_exit_s"]),
                    **{
                        f"scale {k}": s[slots == slot][0] if flash else 0.0
                        for k, s in enumerate(states)
                    },
                )
            )
            windows.append(i * len(centers) + bins)
    e, windows = pd.DataFrame(rows), np.array(windows)

    subject, stamp = session.split("_", 1)
    data = pickle.loads((OUT / MODEL / "checks_units.pkl").read_bytes())
    units = next(d["units"] for d in data if d["subject"] == subject)
    units = [u for u in units if u["mean_rate_hz"] >= MIN_RATE_HZ]
    table = fetch_unit_table(subject, stamp, 1, 0, include_metrics=False)
    spikes = table.set_index("unit_id")["spike_times_s"]
    trace = np.zeros(windows.shape)
    for u in units:
        counts = build_unit_counts(start_s, spikes[u["id"]])
        trace += counts[windows] / dmat.BINWIDTH_S / u["mean_rate_hz"] / len(units)
    return e, trace, len(units)


def compare(e, rows, high, columns, values, copies):
    """Return the matched means (measure, draw, group) and the events used.

    Groups: empty slot low, high, flash low, high. `high` is the group of each row
    (bool), `values` (event, measure).
    """
    cell = np.unique(e.loc[rows, columns], axis=0, return_inverse=True)[1].ravel()
    group = 2 * e.flash.to_numpy(int)[rows] + high[rows]
    shape = (len(copies), cell.max() + 1, 4)
    member = np.zeros((len(cell), shape[1] * 4))
    member[np.arange(len(cell)), 4 * cell + group] = 1
    draws = copies[:, e.trial.to_numpy()[rows]].astype(float)
    n = (draws @ member).reshape(shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        weight = 1 / (1 / n).sum(-1)  # draw, cell; 0 if a group is missing
        weight /= weight.sum(1, keepdims=True)
        mean = np.stack(
            [
                np.nan_to_num((draws @ (member * v[:, None])).reshape(shape) / n)
                for v in values[rows].T
            ]
        )
    used = (weight[0] > 0)[:, None] * n[0]
    counts = [f"{int(u)} of {int(v)}" for u, v in zip(used.sum(0), n[0].sum(0))]
    return (weight[None, :, :, None] * mean).sum(2), counts


def measures(total):
    """Return {measure: (draw, low or high)} of the matched means."""
    response, pre, late, *scale = total
    return {
        MEASURES[0]: response[:, 2:] - response[:, :2],
        MEASURES[1]: response[:, 2:],
        MEASURES[2]: response[:, 2:] - pre[:, 2:],
        LATE: late[:, 2:] - late[:, :2],
        **{
            f"scale, kept {k}, {tau} ms": v[:, 2:] for (k, tau), v in zip(SCALES, scale)
        },
    }


def mouse_job(session):
    """Return the rows of the table of one mouse, and its traces of the main case."""
    e, trace, n_units = load(session)
    first = e.slot == 0
    level = trace[first, :40].mean()  # pre-stimulus rate
    window = np.stack([shared_window(trace, LAGS_MS + 0.5, p) for p in PERIODS])
    response = window[e.post, np.arange(len(e))] - level
    late = (LAGS_MS >= LATE_MS[0]) & (LAGS_MS < LATE_MS[1])
    scales = e[[f"scale {k}" for k in range(len(SCALES))]]
    values = np.column_stack(
        [
            response,
            trace[:, :40].mean(1) - level,
            trace[:, late].mean(1) - level,
            scales,
        ]
    )
    e["time"] = np.where(e.post == 1, e.since_exit // 80, e.slot // 5)
    e["ifi"] = e["last"].clip(upper=7)
    rng = np.random.default_rng(int(session[3:6]))
    n = e.trial.max() + 1
    draws = [np.bincount(rng.choice(n, n), minlength=n) for _ in range(DRAWS)]
    copies = np.array([np.ones(n), *draws])
    short = (e.before <= 2).to_numpy()
    many = (e.recent >= 3).to_numpy()
    views = {
        MAIN_VIEW: (short, short | (e.before >= 4)),
        ISOLATED: (short, (short | (e.before >= 4)) & (e.following >= 3)),
        "≥3 minus 1 flash in 300 ms": (
            many,
            (many | (e.recent == 1)) & (e.slot >= 8) & (e["last"] <= 6),
        ),
    }
    matching = {
        MAIN_MATCH: ["ifi", "side"],
        "last IFI": ["ifi"],
        "last IFI, side and time": ["ifi", "side", "time"],
    }
    print(session, n_units, "units, first flash", response[first].mean().round(2))
    binned = trace.reshape(len(trace), -1, TRACE_MS).mean(-1)
    out, traces = [], {}
    for view, (high, keep) in views.items():
        for p, period in enumerate(PERIODS):
            for last, label in LAST.items():
                rows = np.flatnonzero(
                    keep & ~first & (e.post == p) & (e.ifi.clip(upper=4) == last)
                )
                for name, columns in matching.items():
                    total, counts = compare(e, rows, high, columns, values, copies)
                    if (view, last, name) == (MAIN_VIEW, MAIN, MAIN_MATCH):
                        y = compare(e, rows, high, columns, binned, copies[:1])[0][:, 0]
                        traces[period] = y[:, 2:] - y[:, :2]  # time, low or high
                    for measure, v in measures(total).items():
                        change = v[:, 1] - v[:, 0]
                        interval = np.nanpercentile(change[1:], [2.5, 97.5])
                        out.append(
                            dict(
                                mouse=session[:6], units=n_units, view=view,
                                period=period, last=label, matching=name,
                                measure=measure, low=v[0, 0], high=v[0, 1],
                                change=change[0], ci_low=interval[0],
                                ci_high=interval[1], empty_low=counts[0],
                                empty_high=counts[1], flashes_low=counts[2],
                                flashes_high=counts[3],
                            )
                        )  # fmt: skip
    return out, (session[:6], traces)


def summarize(df):
    """Print and return the mean of the mice of each comparison."""
    out = []
    keys = ["view", "measure", "matching", "period", "last"]
    for key, g in df.groupby(keys, sort=False):
        d = g.change.dropna()
        half = stats.t.ppf(0.975, len(d) - 1) * d.sem()
        row = dict(
            zip(keys, key),
            mice=len(d),
            low=g.low.mean(),
            high=g.high.mean(),
            change=d.mean(),
            sem=d.sem(),
            ci=[d.mean() - half, d.mean() + half],
            p=float(stats.ttest_1samp(d, 0).pvalue) if d.std() > 0 else None,
        )
        out.append(row)
        each = "; ".join(
            f"{r.mouse} {r.change:+.2f}"
            + f" [{r.ci_low:+.2f}, {r.ci_high:+.2f}]" * (key[-1] != "mean")
            + f" ({r.flashes_high} / {r.flashes_low})" * (key[-1] != "mean")
            for r in g.itertuples()
        )
        print(
            " | ".join(key),
            f"| {row['low']:.2f} -> {row['high']:.2f}, {row['change']:+.2f} ±"
            f" {row['sem']:.2f} [{row['ci'][0]:+.2f}, {row['ci'][1]:+.2f}]"
            f" p {row['p'] or np.nan:.2f}, | {each}",
        )
    return out


def schematic(axis):
    """Draw the two histories and the empty slot."""
    color = "0.15"
    rows = [(2, [-5, -3, 0], "short"), (1, [-8, -3, 0], "long")]
    for y, at, name in rows:
        axis.vlines(at, y, y + 0.45, color=color, lw=2.2)
        axis.plot([-9, 1], [y, y], color=REFERENCE_COLOR, lw=0.8)
        axis.text(sum(at[:2]) / 2, y - 0.07, name, ha="center", va="top", fontsize=7)
        axis.text(-1.5, y - 0.07, "same", ha="center", va="top", fontsize=7)
    for x, name in zip([-3, 0], ["n−1", "n"]):
        axis.text(x, 2.5, name, ha="center", va="bottom", fontsize=7)
    axis.text(-5, 2.5, "n−2", ha="center", va="bottom", fontsize=7)
    axis.text(-5.2, 3.15, "IFI before", ha="center", fontsize=7, color="0.4")
    axis.text(-1.2, 3.15, "last IFI", ha="center", fontsize=7, color="0.4")
    axis.vlines([-3], 0, 0.45, color=color, lw=2.2)
    axis.vlines([-8, -5], 0, 0.45, color="0.7", lw=2.2)
    axis.vlines([0], 0, 0.45, color=color, lw=1, ls=":")
    axis.plot([-9, 1], [0, 0], color=REFERENCE_COLOR, lw=0.8)
    axis.text(-4, -0.1, "subtracted: empty slot,\nsame history", ha="center",
              va="top", fontsize=7)  # fmt: skip
    axis.set(xlim=(-9.5, 1.5), ylim=(-0.9, 3.4))
    axis.axis("off")


def plot(df, traces):
    df = df[df.matching == MAIN_MATCH]
    time = LAGS_MS.reshape(-1, TRACE_MS).mean(-1) + 0.5
    with plt.rc_context(FIGURE_STYLE):
        figure, axes = plt.subplots(
            1, 5, figsize=(12.5, 2.5),
            gridspec_kw=dict(wspace=0.72, width_ratios=[1.25, 1, 1, 1, 1]),
        )  # fmt: skip
        schematic(axes[0])
        axes[3].sharey(axes[1])
        axes[4].sharey(axes[2])
        for i, (period, (color, _)) in enumerate(PERIODS.items()):
            trace_axis, axis = axes[1 + 2 * i : 3 + 2 * i]
            y = np.array([t[period] for t in traces])  # mouse, time, low or high
            for group, c, name in [
                (0, color, "long IFI before"),
                (1, shade(color, 1), "short IFI before"),
            ]:
                mean, sem = y[..., group].mean(0), stats.sem(y[..., group])
                trace_axis.fill_between(
                    time, mean - sem, mean + sem, color=c, alpha=0.25, lw=0
                )
                trace_axis.plot(time, mean, color=c, lw=1.4)
                trace_axis.text(
                    0.97, 0.99 - 0.09 * group, name, color=c, va="top", ha="right",
                    fontsize=7, transform=trace_axis.transAxes,
                )  # fmt: skip
            for k, (view, measure, c, name) in enumerate(
                [
                    (MAIN_VIEW, MEASURES[0], color, window_label(period)),
                    (ISOLATED, LATE, "0.35", "{} to {} ms".format(*LATE_MS)),
                ]
            ):
                part = df[
                    (df["view"] == view)
                    & (df.measure == measure)
                    & (df.period == period)
                ]
                values = part.pivot(index="mouse", columns="last", values="change")
                values = values[list(LAST.values())]
                x = np.arange(len(LAST)) + 0.4 * k - 0.2
                for mouse, v in values.iterrows():
                    axis.plot(
                        x - 0.12, v, mouse_marker(mouse), color=c, alpha=0.4, ms=3.5,
                        mew=0,
                    )  # fmt: skip
                axis.errorbar(
                    x + 0.06, values.mean(), values.sem(), color=c, marker="o", ms=4,
                    lw=0, elinewidth=1.4,
                )  # fmt: skip
                axis.text(
                    0.03, 0.99 - 0.09 * k, name, color=c, va="top", fontsize=7,
                    transform=axis.transAxes,
                )  # fmt: skip
            at = SHARED_PEAK_MS[period]
            trace_axis.axvspan(
                at - PEAK_HALF_MS,
                at + PEAK_HALF_MS,
                color="0.92",
                lw=0,
                ymax=0.8,
                zorder=-1,
            )
            trace_axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.7)
            trace_axis.set(xlim=(-40, 120), ylim=(-0.9, 1.9))
            trace_axis.set_xlabel("time from flash n (ms)")
            trace_axis.set_title(f"{period}, last IFI ≥160 ms", color=color, fontsize=8)
            axis.set_ylim(-1, 1)
            axis.set_yticks([-1, -0.5, 0, 0.5, 1])
            axis.set_xticks(range(len(LAST)), LAST.values())
            axis.set_xlabel("last IFI (ms)")
            axis.set_title(f"{period}, all last IFIs", color=color, fontsize=8)
            for ax in (trace_axis, axis):
                ax.axhline(0, color=REFERENCE_COLOR, lw=0.6, zorder=0)
        axes[2].set_ylabel("short minus long IFI before\n(firing rate ÷ mean)")
        axes[1].set_ylabel("flash minus empty slot\n(firing rate ÷ mean)")
        label_panels(axes[[0, 1, 3]], x=-0.3, y=1.08)
        print(save_figure(figure, OUT / MODEL / "flash_history"))


def demo():
    """A response set by the last IFI and the side only must give no history effect."""
    rng = np.random.default_rng(0)
    n = 40000
    e = pd.DataFrame(
        dict(trial=np.arange(n), ifi=rng.integers(4, 8, n), side=rng.integers(0, 2, n))
    )
    e["flash"] = rng.random(n) < 0.5
    # short histories: more often on side 1 and at a short last IFI
    high = rng.random(n) < 0.15 + 0.4 * e.side + 0.08 * (7 - e.ifi)
    for effect in (0.0, -0.5):
        y = e.flash * (e.ifi - e.side + effect * high) + 0.7 * high
        values = np.column_stack([y + rng.normal(0, 1, n), np.zeros((n, 7))])
        got, _ = compare(
            e, np.arange(n), high.to_numpy(), ["ifi", "side"], values, np.ones((1, n))
        )
        change = np.diff(measures(got)[MEASURES[0]][0])[0]
        assert abs(change - effect) < 0.06, (effect, change)
    print("demo passed")


def main():
    demo()
    with Pool(len(SESSIONS)) as pool:
        rows, traces = zip(*pool.map(mouse_job, sorted(SESSIONS)))
    df = pd.DataFrame(sum(rows, []))
    keys = ["mouse", "view", "period", "matching", "measure"]
    mean = df.groupby(keys, sort=False)[["low", "high", "change"]]
    mean = mean.agg(lambda v: v.mean(skipna=False)).reset_index()
    df = pd.concat([df, mean.assign(last="mean")], ignore_index=True)
    report = {"mice": df.to_dict("records"), "mean of mice": summarize(df)}
    output = Path(OUT / MODEL / "flash_history.json")
    output.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float))
    print(output)
    plot(df, [t for _, t in traces])


if __name__ == "__main__":
    main()
