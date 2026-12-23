"""The flash response of each unit in the port against after the center exit.

Question (Anne, 2026-12-06): is the flash response of single units different
after the center exit than in the port? The grouping by flash-excited and
flash-suppressed units can average away units that change in other ways.

Comparison: for each unit, the response to the later flashes in the port
(x) against the flashes at or after the center exit (y), paired by unit.
Columns: the gap from the flash before (the inter-flash interval, IFI in
the figure; 40-ms slots as in
`flash_recovery.py`, but 200 ms or more in one group,
`checks.LONG_GAP_SLOTS`: with longer single groups some mice have too
few flashes after the exit), so that the two periods are compared at the same
adaptation. The flash before a flash after the exit can
be a flash in the port. Rows: observed; the held-out prediction of the model
(`checks`: each trial predicted by the fold that did not fit it),
measured in the same window.

- Units, trials, alignment and exclusions: those of `checks.py` (the
  fitted units of the four sessions of `SESSIONS`; its flash windows: an
  in-port flash only if its window ends before the exit). A unit enters if
  its mean rate is `MIN_RATE_HZ` or more (Anne, 2026-12-07: the measure is
  divided by the mean rate, so a small mean makes it unstable); the JSON
  gives the units left out per mouse. All units have one color: the
  StimulusResponse classes (`peaks.load_excited_units`,
  `peaks.load_suppressed_units`) are not clean groups in this plot. The class
  does not set the measure (Anne, 2026-12-10: no split by class); the JSON
  still gives each class.
- Sampling unit: the mouse. The units are averaged within each mouse, then
  the mean of the mouse means ± SEM between mice.
- Measure: rate ÷ the mean rate of the unit (`checks`), 10-ms bins. The
  response is the mean of the trace of the unit in one window for each period
  (`peaks.shared_window`: 25 to 45 ms in-port, 15 to 35 ms post-exit; ±10 ms
  around the peak of the mean trace of the mice at IFI >= 280 ms), the same for
  all units, IFIs and series (Gabriel, 2026-12-18; before: the split-half peak
  of each unit, mostly noise at short IFIs), minus the pre-stimulus level of the unit (the mean from -40 to 0 ms before the first
  flash of the trial; Gabriel, 2026-12-17), the same for both periods, so a
  higher rate before the flash after the exit stays in the comparison. Until
  2026-12-17 the baseline was the mean from -40 to 0 ms of the in-port flashes
  of the same gap group; the paired difference (post-exit minus in-port) is
  the same with both, only the level of each period changes. All units have
  the same measure (until 2026-12-10 a flash-suppressed unit had the window
  dip, around its smallest bin). The model trace is measured in the same
  window, minus the pre-stimulus level of the model. JSON check "40 ms before
  each flash": with the mean from -40 to 0 ms of the same flashes as the
  baseline.
- Summary: the points only (no mean marker). Under each observed panel: the
  paired difference (post-exit minus in-port, Δ), mean of the mouse means ±
  SEM between mice, with its 95% t interval (df = mice - 1) and the two-sided
  p with the Holm correction over the IFI panels. The interval has no such
  correction. The JSON gives this for the observed and the model values, for
  all units and for each class, with the value of each mouse.
- JSON "check, pooled units" (the main result until 2026-12-23): the mean over
  the units of all mice, a one-sided paired t-test over units (Anne,
  2026-12-10; Holm p) and the hierarchical median (mice, then units) with its
  bootstrap 95% interval. The t-test counts the units of one mouse as
  independent, so its p is too small.
- A unit needs `MIN_FLASHES` flashes in the gap group in both periods; if not,
  it is not in that panel. The units and mice are given once, under the class
  labels, if all panels have the same; if not, each panel gives its own.
  The display limits are those of the JSON ("display_limits"); points outside
  them are drawn at the edge with an open marker and stay in the statistics
  (the JSON gives their number).

- Second figure (in_port_vs_exit_psth): the flash-aligned traces behind the
  points, for the same units and the same IFI groups: mean of the mouse means ±
  SEM between mice of the in-port and the post-exit trace on the same axes (the
  period colors), observed (top) and model prediction (bottom).
  The baseline of the scatter is taken off both traces of each unit (its
  pre-stimulus level), so the higher rate before a flash after the exit stays
  visible. A unit is in a panel if it has a point in that scatter panel.

Writes results/glm/models/<model>/in_port_vs_exit.json and
figures/glm/models/<model>/in_port_vs_exit.svg and in_port_vs_exit_psth.svg;
run `checks` first:

    uv run python -m thesis.ephys.analyses.glm.in_port_vs_exit
    uv run python -m thesis.ephys.analyses.glm.in_port_vs_exit M5_500_LOG16

With `--hz` the responses are in spikes/s (the same values × the mean rate of
the unit), in in_port_vs_exit_hz.json and .svg; the display limits are then
the `HZ_PERCENTILES` of all plotted values.
"""

from __future__ import annotations

import argparse
import json
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy.stats import ttest_1samp

from thesis.ephys.analyses.glm.checks import (
    CENTERS_MS,
    LONG_GAP,
    LONG_GAP_SLOTS,
    OUT,
)
from thesis.ephys.analyses.glm.flash_recovery import BASELINE
from thesis.ephys.analyses.glm.flash_speed import summary
from thesis.ephys.analyses.glm.peaks import shared_window
from thesis.plotting import (
    FIGURE_STYLE,
    OBSERVED_COLOR,
    PERIOD_COLORS,
    POINT_ALPHA,
    REFERENCE_COLOR,
    hierarchical_interval,
    label_panels,
    save_figure,
)

CLASSES = ("flash-excited", "flash-suppressed", "neither")
PANELS = {  # gap from the flash before: (in port, after exit) of `checks`
    **{f"{40 * k} ms": (k, ("after", k)) for k in range(1, LONG_GAP_SLOTS)},
    f"≥{40 * LONG_GAP_SLOTS} ms": (LONG_GAP["in port"], LONG_GAP["after"]),
}
MIN_RATE_HZ = 2.0  # a unit enters if its mean rate is this or more
POINT_COLOR = OBSERVED_COLOR
LIMITS = (-1.5, 3.5)  # display only (rate ÷ mean); see the JSON for points outside
HZ_PERCENTILES = (1, 99)  # with --hz: the display limits hold these (all panels)


def unit_class(unit) -> str:
    if unit["excited"]:
        return "flash-excited"
    return "flash-suppressed" if unit["suppressed"] else "neither"


DIFFERENCE, POOLED = "post-exit minus in-port", "check, pooled units"
SOURCES = ("observed", "model")  # index in the traces of `checks`


def response(unit, key, source: int = 0, reference="first flash") -> float:
    """The mean of the trace of the flashes of `key` in the shared window.

    `source` 0 is the observed trace, 1 the model prediction, in the same
    window (`peaks.shared_window`, that of the period of `key`). The baseline is the mean from -40 to 0 ms of
    the flashes of `reference` (default: the first flash, the pre-stimulus
    level; `key` gives the check "40 ms before each flash"). NaN without
    `MIN_FLASHES` flashes in either.
    """
    period = "post-exit" if "after" in str(key) else "in-port"
    value = shared_window(unit["trace", key][source], CENTERS_MS, period)
    baseline = unit["trace", reference][source]
    return float(value - baseline[BASELINE].mean())


def across_mice(groups, mice) -> dict:
    """Return the mean of the mouse means, its SEM and 95% t interval (`summary`).

    `groups` holds the unit values of each mouse of `mice`. A mouse with no
    finite value is left out; one mouse alone has no SEM and no interval.
    """
    means = {
        m: float(np.nanmean(g))
        for m, g in zip(mice, groups, strict=True)
        if np.isfinite(g).any()
    }
    out = {"n_mice": len(means), "each mouse": means}
    if len(means) < 2:
        return out
    result = summary(list(means.values()))
    return {
        "mean": float(result["mean"]),
        "sem": float(result["sem"]),
        "interval_95": [float(v) for v in result["ci"]],
        "p_two_sided": float(result["p"]),
        **out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="M5")
    parser.add_argument("--hz", action="store_true", help="responses in spikes/s")
    args = parser.parse_args()
    model, hz = args.model, args.hz
    unit_label = "spikes/s" if hz else "firing rate ÷ mean"
    name = "in_port_vs_exit_hz" if hz else "in_port_vs_exit"
    data = pickle.loads((OUT / model / "checks_units.pkl").read_bytes())
    mice = [d["subject"] for d in data]

    # values[source, panel][class] = one (unit, 2) array per mouse: in port,
    # after exit
    values = {}
    for panel, keys in PANELS.items():
        for j, source in enumerate(SOURCES):
            values[source, panel] = {
                c: [
                    np.array(
                        [
                            [
                                response(u, k, j) * (u["mean_rate_hz"] if hz else 1)
                                for k in keys
                            ]
                            for u in d["units"]
                            if unit_class(u) == c and u["mean_rate_hz"] >= MIN_RATE_HZ
                        ]
                    ).reshape(-1, 2)
                    for d in data
                ]
                for c in CLASSES
            }

    limits = LIMITS
    if hz:  # symmetric about the diagonal: one range for both axes, all panels
        finite = np.concatenate(
            [np.concatenate(g).ravel() for v in values.values() for g in v.values()]
        )
        low, high = np.percentile(finite[np.isfinite(finite)], HZ_PERCENTILES)
        limits = (float(np.floor(low)), float(np.ceil(high)))

    def statistics(groups) -> dict:
        both = [g[np.isfinite(g).all(1)] for g in groups]
        out = {
            "units": dict(zip(mice, (len(g) for g in both), strict=True)),
            "units_without_value": int(sum(len(g) for g in groups))
            - sum(len(g) for g in both),
        }
        if sum(len(g) for g in both) < 2:
            return out
        stack = np.concatenate(both)
        paired = stack[:, 1] - stack[:, 0]
        test = ttest_1samp(paired, 0, alternative="greater")
        return {
            **out,
            "in-port": across_mice([g[:, 0] for g in both], mice),
            "post-exit": across_mice([g[:, 1] for g in both], mice),
            DIFFERENCE: across_mice([g[:, 1] - g[:, 0] for g in both], mice),
            POOLED: {
                "mean_in_port": float(stack[:, 0].mean()),
                "mean_after_exit": float(stack[:, 1].mean()),
                "mean_difference": float(paired.mean()),
                "paired_t_test": {
                    "t": float(test.statistic),
                    "df": int(test.df),
                    "p_one_sided": float(test.pvalue),
                },
                "hierarchical_median_difference": hierarchical_interval(
                    [g[:, 1] - g[:, 0] for g in both if len(g)]
                ),
                "fraction_after_exit_larger": float(np.mean(stack[:, 1] > stack[:, 0])),
            },
            "outside_display_limits": int(
                np.sum((stack < limits[0]) | (stack > limits[1]))
            ),
        }

    for v in values.values():  # all classes together, per mouse
        v["all units"] = [np.concatenate(g) for g in zip(*v.values(), strict=True)]
    left_out = {
        d["subject"]: int(sum(u["mean_rate_hz"] < MIN_RATE_HZ for u in d["units"]))
        for d in data
    }
    stats = {
        "model": model,
        "min_mean_rate_hz": MIN_RATE_HZ,
        "units_below_min_rate": left_out,
        "measure": ("spikes/s" if hz else "rate ÷ unit mean rate")
        + "; mean in the shared window of each period minus the pre-stimulus "
        "level of the unit (-40 to 0 ms before the first flash of the trial)",
        "display_limits": limits,
        **{
            panel: {
                **{
                    source: {c: statistics(g) for c, g in values[source, panel].items()}
                    for source in SOURCES
                },
            }
            for panel in PANELS
        },
    }
    for panel, keys in PANELS.items():  # observed, all units
        check = [
            np.array(
                [
                    [
                        response(u, k, 0, k) * (u["mean_rate_hz"] if hz else 1)
                        for k in keys
                    ]
                    for u in d["units"]
                    if u["mean_rate_hz"] >= MIN_RATE_HZ
                ]
            )
            for d in data
        ]
        check = [g[np.isfinite(g).all(1)] for g in check]
        stats[panel]["check, 40 ms before each flash"] = {
            "in-port": across_mice([g[:, 0] for g in check], mice),
            "post-exit": across_mice([g[:, 1] for g in check], mice),
            DIFFERENCE: across_mice([g[:, 1] - g[:, 0] for g in check], mice),
            POOLED: {
                "mean_difference": float(np.diff(np.concatenate(check).mean(0))[0])
            },
        }
    for source in SOURCES:  # Holm over the IFI panels, all units
        results = [stats[p][source]["all units"] for p in PANELS]
        for tests, key in (
            ([r[DIFFERENCE] for r in results], "p_two_sided"),
            ([r[POOLED]["paired_t_test"] for r in results], "p_one_sided"),
        ):
            p = np.array([t[key] for t in tests])
            order = np.argsort(p)
            steps = p[order] * (len(p) - np.arange(len(p)))
            for i, value in zip(order, np.maximum.accumulate(steps), strict=True):
                tests[i]["p_holm"] = float(min(1, value))
    out = OUT / model / f"{name}.json"
    out.write_text(json.dumps(stats, indent=2))
    print(out)
    print(json.dumps(stats, indent=1))

    with plt.rc_context({**FIGURE_STYLE, "font.size": 10}):
        figure, axes = plt.subplots(
            2, len(PANELS), figsize=(2.05 * len(PANELS), 4.3), sharex=True,
            sharey=True, layout="constrained",
        )  # fmt: skip
        counts = {}
        for (row, source), (col, panel) in (
            (r, c) for r in enumerate(SOURCES) for c in enumerate(PANELS)
        ):
            axis = axes[row, col]
            axis.plot(limits, limits, color=REFERENCE_COLOR, ls="--", lw=0.8)
            axis.axhline(0, color=REFERENCE_COLOR, lw=0.6)
            axis.axvline(0, color=REFERENCE_COLOR, lw=0.6)
            groups = [
                g[np.isfinite(g).all(1)] for g in values[source, panel]["all units"]
            ]
            with_units = {m for m, g in zip(mice, groups, strict=True) if len(g)}
            stack = np.concatenate(groups)
            units = len(stack)
            inside = ((stack >= limits[0]) & (stack <= limits[1])).all(1)
            clipped = np.clip(stack, *limits)
            axis.scatter(
                *clipped[inside].T, s=7, color=POINT_COLOR, alpha=POINT_ALPHA, lw=0,
                zorder=2,
            )  # fmt: skip
            axis.scatter(
                *clipped[~inside].T, s=10, facecolor="none", edgecolor=POINT_COLOR,
                lw=0.6, clip_on=False, zorder=2,
            )  # fmt: skip
            counts[row, col] = f"{units} units, {len(with_units)} " + (
                "mouse" if len(with_units) == 1 else "mice"
            )
            axis.set_xlim(limits)
            axis.set_ylim(limits)
            axis.set_aspect("equal")
            for side in (axis.xaxis, axis.yaxis):  # the same ticks on both
                side.set_major_locator(MaxNLocator(5, integer=True))
            if row == 0:
                axis.set_title(f"IFI {panel}", fontsize=10)
                result = stats[panel][source]["all units"][DIFFERENCE]
                low, high = result["interval_95"]
                axis.set_xlabel(  # under the panel: no points there
                    f"Δ = {result['mean']:+.2f} ± {result['sem']:.2f}\n"
                    + f"[{low:+.2f}, {high:+.2f}]".replace("-", "−")
                    + f"\np = {result['p_holm']:.2f}",
                    fontsize=8,
                )
        same = len(set(counts.values())) == 1
        if same:  # once, next to the last panel
            axes[0, -1].text(
                1.08, 0.5,
                counts[0, 0].replace(", ", ",\n")
                + "\n\nΔ: post-exit −\nin-port, mean of\nthe mice ± SEM\n[95% interval];\n"
                "t-test over mice,\nHolm p",
                color="0.3",
                transform=axes[0, -1].transAxes, ha="left", va="center", fontsize=9,
            )  # fmt: skip
        else:
            for (row, col), text in counts.items():
                axes[row, col].text(
                    0.97, 0.03, text, color="0.3", transform=axes[row, col].transAxes,
                    ha="right", va="bottom", fontsize=8.5,
                )  # fmt: skip
        figure.supxlabel(f"in-port flash response ({unit_label})", fontsize=10)
        prediction = "model" if model == "M5" else model.lower()  # M5 is "the model"
        for axis, source in zip(
            axes[:, 0], ("observed", f"{prediction} prediction"), strict=True
        ):
            axis.set_ylabel(f"{source}\npost-exit flash response\n({unit_label})")
        label_panels(axes.ravel(), x=-0.1)
        print(save_figure(figure, OUT / model / name))

        # the mean traces behind the points: the same units and IFI groups
        figure, axes = plt.subplots(
            2, len(PANELS), figsize=(2.05 * len(PANELS), 4.3), sharex=True,
            sharey=True, layout="constrained",
        )  # fmt: skip
        series = (
            ("in-port", PERIOD_COLORS["in port"]),
            ("post-exit", PERIOD_COLORS["after exit"]),
        )
        counts = []
        for col, (panel, keys) in enumerate(PANELS.items()):
            traces, units = [], 0  # mouse, period, source, bin
            for d in data:
                # unit, period, source, bin; minus the baseline of the scatter,
                # the pre-stimulus level of each unit
                mouse = np.array(
                    [
                        [
                            (
                                u["trace", k]
                                - u["trace", "first flash"][..., BASELINE].mean(
                                    -1, keepdims=True
                                )
                            )
                            * (u["mean_rate_hz"] if hz else 1)
                            for k in keys
                        ]
                        for u in d["units"]
                        if u["mean_rate_hz"] >= MIN_RATE_HZ
                    ]
                )
                mouse = mouse[np.isfinite(mouse).all((1, 2, 3))]
                units += len(mouse)
                if len(mouse):
                    traces.append(mouse.mean(0))
            traces = np.array(traces)
            counts.append(f"{units} units,\n{len(traces)} mice")
            for source, axis in enumerate(axes[:, col]):
                for period, (_, color) in enumerate(series):
                    mean = traces[:, period, source].mean(0)
                    sem = traces[:, period, source].std(0, ddof=1) / np.sqrt(
                        len(traces)
                    )
                    axis.fill_between(
                        CENTERS_MS,
                        mean - sem,
                        mean + sem,
                        color=color,
                        alpha=0.25,
                        lw=0,
                    )
                    axis.plot(CENTERS_MS, mean, color=color, lw=1.6)
                axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
                axis.axhline(0, color=REFERENCE_COLOR, lw=0.6)
            axes[0, col].set_title(f"IFI {panel}", fontsize=10)
        same = len(set(counts)) == 1
        for i, (label, color) in enumerate(
            (*series, (f"\n{counts[0]}\n(mean of the\nmice ± SEM)", "0.3"))
            if same
            else series
        ):
            axes[0, -1].text(
                1.08, 0.75 - 0.12 * i, label, color=color,
                transform=axes[0, -1].transAxes, ha="left", va="top", fontsize=9,
            )  # fmt: skip
        if not same:
            for axis, text in zip(axes[0], counts, strict=True):
                axis.text(
                    0.03, 0.97, text, color="0.3", transform=axis.transAxes,
                    ha="left", va="top", fontsize=8.5,
                )  # fmt: skip
        figure.supxlabel("time from flash (ms)", fontsize=10)
        for axis, source in zip(
            axes[:, 0], ("observed", f"{prediction} prediction"), strict=True
        ):
            axis.set_ylabel(source)
        figure.supylabel(f"firing minus pre-stimulus ({unit_label})", fontsize=10)
        label_panels(axes.ravel(), x=-0.1)
        print(save_figure(figure, OUT / model / f"{name}_psth"))


if __name__ == "__main__":
    main()
