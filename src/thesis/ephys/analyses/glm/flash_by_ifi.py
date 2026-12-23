"""The observed flash response by inter-flash interval (IFI), in-port and post-exit.

Question (committee, 2026-12-11): how does the response to a flash change with
the IFI, and is it larger post-exit than in-port at the same IFI? The PSTHs and
the per-IFI numbers of the committee deck did not agree at the ≥280 ms IFI.
Here the traces and the numbers come from the same units, the same traces and
the same measure, so that a reader can find each number on its trace.

Comparison: post-exit against in-port flashes of the same IFI group, paired by
unit; and the IFI groups against each other. The figure has the observed data
only; the JSON also reads the held-out prediction of the model.

- Units, trials, alignment and exclusions: those of `checks.py` (the fitted
  units of the four sessions; its flash windows: an in-port flash only if its
  window ends before the center exit, a post-exit flash at or after the exit
  in the valid bins). A unit enters if its mean firing rate is
  `in_port_vs_exit.MIN_RATE_HZ` or more. No split by response class.
- IFI groups: the gap from the flash before, in 40-ms slots (`checks`
  keys 1 to 7); the last group holds every IFI of 280 ms or more (median
  about 320-400 ms by session; post-exit IFIs a little longer than in-port).
  For a post-exit flash the flash before can be in the port.
- Paired unit set: in one IFI group a unit is used only if it has
  `flash_recovery.MIN_FLASHES` flashes in both periods, so all panels of one
  IFI hold the same units. An IFI group is shown only if these units come from
  all mice; the others (post-exit 200 and 240 ms: one mouse) are listed in
  the JSON under "dropped".
- Firing rate ÷ the mean firing rate of the unit, 10-ms bins, flash at 0.
- Baseline: the pre-stimulus rate of each unit, the mean from -40 to 0 ms
  before the first flash of the trial (mouse at rest in the port; the
  first-flash windows of `checks`). The same baseline is taken off the in-port
  and the post-exit traces (the rule of `peaks.py`), so the higher rate
  before a post-exit flash stays visible as a shift of the trace above 0.
- Response: the mean of the trace of each unit in one window for each period
  (`peaks.shared_window`: 25 to 45 ms in-port, 15 to 35 ms post-exit), the same
  for all units, IFIs and series (Gabriel, 2026-12-18), minus the baseline. The
  window is ±10 ms around the largest bin of the mean trace of the mice at
  IFI >= 280 ms; the JSON gives that bin again. Before, each unit and IFI had
  its own peak, which is mostly noise at short IFIs, and the number was not on
  the mean trace. Now each point of c is the mean of its trace in the gray band
  of a or b. At 40 ms the window also holds the response to the flash before.
- Summary: the sampling unit is the mouse. The units are averaged within each
  mouse, then the mean of the mouse means ± SEM between mice; the JSON has the
  95% t interval (df = mice - 1), the number of mice, the units and the value of
  each mouse. JSON "check, pooled units" (the main result until 2026-12-23): mean
  ± SEM over the units of all mice.
- JSON "each period alone": every IFI and period with all its units, mean of
  the mice that have units, also the groups that are not in the figure, with the
  check "40 ms before each flash" (the mean from -40 to 0 ms of the same flashes
  as the baseline) and the growth of the response from 80 to >= 280 ms.
- JSON "model": mean of the mice ± SEM between mice, observed, the model in the
  same window, and the model in ±10 ms around the peak of its own mean trace at
  IFI >= 280 ms. The second reading shows how much of a too small prediction is
  only a late prediction.

Panels: a, b, the trace of each IFI, in-port and post-exit, mean of the mice ±
SEM between mice (light to full period color: short to long IFI; gray: the
window); c, the response of each IFI, in-port and post-exit, mean of the mice ±
SEM between mice (small open markers: each mouse).

Writes results/glm/models/<model>/flash_by_ifi.json and
figures/glm/models/<model>/flash_by_ifi.svg; run `checks` first:

    uv run python -m thesis.ephys.analyses.glm.flash_by_ifi
"""

from __future__ import annotations

import argparse
import json
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from scipy.stats import sem

from thesis.ephys.analyses.glm.checks import CENTERS_MS, OUT
from thesis.ephys.analyses.glm.flash_recovery import BASELINE
from thesis.ephys.analyses.glm.in_port_vs_exit import (
    DIFFERENCE,
    MIN_RATE_HZ,
    POOLED,
    across_mice,
)
from thesis.ephys.analyses.glm.peaks import (
    PEAK_HALF_MS,
    PEAK_MS,
    SHARED_PEAK_MS,
    shared_window,
    window_label,
)
from thesis.plotting import (
    FIGURE_STYLE,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    label_panels,
    mouse_points,
    save_figure,
)

IFIS = {k: f"{40 * k}" for k in range(1, 7)} | {7: "≥280"}  # `checks` gap keys
PERIODS = {  # name: (color, `checks` key of an IFI group)
    "in-port": (PERIOD_COLORS["in port"], lambda k: k),
    "post-exit": (PERIOD_COLORS["after exit"], lambda k: ("after", k)),
}
SEARCH = (CENTERS_MS >= PEAK_MS[0] - 1e-6) & (CENTERS_MS < PEAK_MS[1] - 1e-6)


def shade(color, k: int):
    """The period color mixed with white: IFI 40 ms lightest (45 %), ≥280 ms the full color."""
    f = 0.45 + 0.55 * (k - 1) / 6
    return tuple(1 - f * (1 - c) for c in to_rgb(color))


def mean_sem(values) -> dict:
    """Return the mean and the SEM of the finite values, and their number."""
    values = values[np.isfinite(values)]
    return {"mean": float(values.mean()), "sem": float(sem(values)), "n": len(values)}


def all_groups(units, subjects) -> dict:
    """Return each IFI and period with all its units, and the growth with the IFI."""
    out, mice = {}, np.unique(subjects).tolist()
    for period, (_, get) in PERIODS.items():
        # IFI, unit, bin
        traces = np.array([[u["trace", get(k)][0] for _, u in units] for k in IFIS])
        first = np.array([u["trace", "first flash"][0] for _, u in units])
        value = shared_window(traces, CENTERS_MS, period)
        for name, baseline in (
            ("pre-stimulus", first[:, BASELINE].mean(-1)),
            ("check, 40 ms before each flash", traces[..., BASELINE].mean(-1)),
        ):
            response = dict(zip(IFIS, value - baseline, strict=True))
            growth = response[7] - response[2]
            out[f"{period}, {name}"] = {
                **{
                    IFIS[k]: across_mice([v[subjects == m] for m in mice], mice)
                    for k, v in response.items()
                },
                POOLED: {IFIS[k]: mean_sem(v) for k, v in response.items()},
                "growth 80 to ≥280 ms, mean of mice": mean_sem(
                    np.array(
                        [np.nanmean(growth[subjects == m]) for m in np.unique(subjects)]
                    )
                ),
            }
        out[f"{period}, mice"] = {
            IFIS[k]: {
                str(m): int(np.isfinite(v[subjects == m]).sum())
                for m in np.unique(subjects)
            }
            for k, v in zip(IFIS, value, strict=True)
        }
    return out


def with_model(units, subjects, shown) -> dict:
    """Return the observed and the predicted responses, mean of the mice."""
    out = {}
    for period, (_, get) in PERIODS.items():
        # mouse, IFI, source (observed, model), bin
        traces = np.array(
            [
                [
                    u["trace", get(k)]
                    - u["trace", "first flash"][:, BASELINE].mean(-1, keepdims=True)
                    for k in shown
                ]
                for _, u in units
            ]
        )
        traces = np.array(
            [np.nanmean(traces[subjects == m], 0) for m in np.unique(subjects)]
        )
        longest = traces[:, -1].mean(0)[:, SEARCH]
        seen, own = (float(v) for v in CENTERS_MS[SEARCH][longest.argmax(-1)])
        out[period] = {
            "peak of the mean trace at ≥280 ms": {"observed": seen, "model": own},
            **{
                name: {
                    IFIS[k]: mean_sem(v) for k, v in zip(shown, value.T, strict=True)
                }
                for name, value in (
                    ("observed", shared_window(traces[:, :, 0], CENTERS_MS, period)),
                    (
                        "model, same window",
                        shared_window(traces[:, :, 1], CENTERS_MS, period),
                    ),
                    (
                        "model, own window",
                        shared_window(traces[:, :, 1], CENTERS_MS, period, own),
                    ),
                )
            },
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="M5")
    model = parser.parse_args().model
    data = pickle.loads((OUT / model / "checks_units.pkl").read_bytes())
    units = [
        (d["subject"], u)
        for d in data
        for u in d["units"]
        if u["mean_rate_hz"] >= MIN_RATE_HZ
    ]
    mice = sorted({d["subject"] for d in data})
    subjects = np.array([s for s, _ in units])
    prestim = np.array(
        [u["trace", "first flash"][0][BASELINE].mean() for _, u in units]
    )

    groups, report = {}, {"model": model, "dropped": {}, "ifi": {}}
    for k, label in IFIS.items():
        # unit, period, bin; minus the pre-stimulus baseline of the unit
        traces = np.array(
            [[u["trace", get(k)][0] for _, get in PERIODS.values()] for _, u in units]
        )
        traces -= prestim[:, None, None]
        keep = np.isfinite(traces).all((1, 2)) & np.isfinite(prestim)
        present = sorted(set(subjects[keep]))
        if present != mice:
            report["dropped"][label] = {
                p: sorted(set(subjects[np.isfinite(traces[:, i]).all(1)]))
                for i, p in enumerate(PERIODS)
            }
            continue
        traces = traces[keep]
        peak = np.stack(  # unit, period
            [shared_window(traces[:, i], CENTERS_MS, p) for i, p in enumerate(PERIODS)],
            axis=1,
        )
        change = peak[:, 1] - peak[:, 0]

        def by_mouse(values, owner=subjects[keep]):
            return [values[owner == m] for m in mice]

        # mouse, period(, bin): the mean of the units of each mouse
        mouse_traces = np.array([v.mean(0) for v in by_mouse(traces)])
        groups[k] = (mouse_traces, np.array([v.mean(0) for v in by_mouse(peak)]))
        report["ifi"][label] = {
            "units": ", ".join(f"{m} {int((subjects[keep] == m).sum())}" for m in mice),
            "n_units": int(keep.sum()),
            DIFFERENCE: across_mice(by_mouse(change), mice),
            **{
                p: {
                    "response": across_mice(by_mouse(peak[:, i]), mice),
                    "pre-flash level": across_mice(
                        by_mouse(traces[:, i, BASELINE].mean(-1)), mice
                    ),
                    "mean_trace": mouse_traces[:, i].mean(0).round(4).tolist(),
                    "sem_trace": sem(mouse_traces[:, i]).round(4).tolist(),
                }
                for i, p in enumerate(PERIODS)
            },
            POOLED: {
                DIFFERENCE: mean_sem(change),
                **{p: mean_sem(peak[:, i]) for i, p in enumerate(PERIODS)},
            },
        }
    report["window"] = {p: window_label(p) for p in PERIODS}
    report["each period alone"] = all_groups(units, subjects)
    report["model, mean of mice"] = with_model(units, subjects, list(groups))
    report["pre-stimulus baseline"] = "-40 to 0 ms before the first flash, per unit"
    report["centers_ms"] = CENTERS_MS.tolist()

    with plt.rc_context(FIGURE_STYLE):
        figure = plt.figure(figsize=(8.4, 2.5))
        grid = figure.add_gridspec(1, 3, wspace=1.0)
        trace_axes = [figure.add_subplot(grid[0, i]) for i in range(2)]
        trace_axes[1].sharey(trace_axes[0])
        summary = figure.add_subplot(grid[0, 2])
        for i, (axis, (name, (color, _))) in enumerate(
            zip(trace_axes, PERIODS.items(), strict=True)
        ):
            lines = [("IFI", "0.3")]
            for k, (traces, _) in groups.items():
                c = shade(color, k)
                mean, half = traces[:, i].mean(0), sem(traces[:, i])
                axis.fill_between(
                    CENTERS_MS, mean - half, mean + half, color=c, alpha=0.2, lw=0
                )
                axis.plot(CENTERS_MS, mean, color=c, lw=1.2)
                lines.append((f"{IFIS[k]} ms", c))
            for row, (text, c) in enumerate(lines):
                axis.text(
                    1.03, 1.0 - 0.1 * row, text, color=c,
                    transform=axis.transAxes, ha="left", va="top", fontsize=6.5,
                )  # fmt: skip
            at = SHARED_PEAK_MS[name]
            axis.axvspan(
                at - PEAK_HALF_MS, at + PEAK_HALF_MS, color="0.9", lw=0, zorder=-1
            )
            axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.7)
            axis.axhline(0, color=REFERENCE_COLOR, lw=0.6)
            axis.set_xlim(CENTERS_MS[0] - 5, CENTERS_MS[-1] + 5)
            axis.set_xlabel("time from the flash (ms)")
            axis.set_title(
                f"{name} flashes,\n{window_label(name)}", color=color, fontsize=8
            )
        trace_axes[0].set_ylabel("firing rate ÷ mean,\nminus pre-stimulus")

        x = np.arange(len(groups))
        for i, (name, (color, _)) in enumerate(PERIODS.items()):
            values = np.array([g[1][:, i] for g in groups.values()]).T  # mouse, IFI
            at = x + (i - 0.5) * 0.36
            summary.plot(at, values.mean(0), color=color, lw=1.2)
            mouse_points(summary, at, values, mice, color)
        summary.text(
            0.03, 0.97, "post-exit", color=PERIODS["post-exit"][0],
            transform=summary.transAxes, va="top", fontsize=7,
        )  # fmt: skip
        summary.text(
            0.97, 0.04, "in-port", color=PERIODS["in-port"][0],
            transform=summary.transAxes, ha="right", va="bottom", fontsize=7,
        )  # fmt: skip
        summary.axhline(0, color=REFERENCE_COLOR, lw=0.6)
        summary.margins(y=0.12)  # room for the two labels
        summary.set_xticks(x, [IFIS[k] for k in groups], fontsize=7)
        summary.set_xlabel("inter-flash interval (ms)")
        summary.set_ylabel("flash response (mean in the\nwindow minus pre-stimulus)")
        counts = {v["n_units"] for v in report["ifi"].values()}
        summary.set_title(
            f"{counts.pop()} units, mean of {len(mice)} mice ± SEM"
            if len(counts) == 1
            else "units: see JSON",
            color="0.3", fontsize=6.5,
        )  # fmt: skip
        label_panels([*trace_axes, summary], x=-0.3, y=1.08)
        print(save_figure(figure, OUT / model / "flash_by_ifi"))
    output = OUT / model / "flash_by_ifi.json"
    output.write_text(json.dumps(report, indent=1))
    print(output)
    for label, v in report["ifi"].items():
        print(
            label, v["units"], *(f"{p} {v[p]['response']['mean']:.2f}" for p in PERIODS)
        )
        d, pooled = v[DIFFERENCE], v[POOLED][DIFFERENCE]
        print(
            f"   {DIFFERENCE}: {d['mean']:+.2f} ± {d['sem']:.2f}"
            f" [{d['interval_95'][0]:+.2f}, {d['interval_95'][1]:+.2f}],"
            f" {d['n_mice']} mice:",
            ", ".join(f"{m} {x:+.2f}" for m, x in d["each mouse"].items()),
            f"| {POOLED}: {pooled['mean']:+.2f} ± {pooled['sem']:.2f}",
        )


if __name__ == "__main__":
    main()
