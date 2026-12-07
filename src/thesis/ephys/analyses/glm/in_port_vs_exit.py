"""The flash response of each unit in the port against after the center exit.

Question (Anne, 2026-12-06): is the flash response of single units different
after the center exit than in the port? The grouping by flash-excited and
flash-suppressed units can average away units that change in other ways.

Comparison: for each unit, the response to the later flashes in the port
(x) against the flashes at or after the center exit (y), paired by unit.
Columns: the gap from the flash before (the inter-flash interval, IFI in
the figure; 40-ms slots as in
`flash_recovery.py`, but 200 ms or more in one group,
`lean_checks.LONG_GAP_SLOTS`: with longer single groups some mice have too
few flashes after the exit), so that the two periods are compared at the same
adaptation. The flash before a flash after the exit can
be a flash in the port. Rows: observed; the held-out prediction of the model
(`lean_checks`: each trial predicted by the fold that did not fit it),
measured in the window of the observed response.

- Units, trials, alignment and exclusions: those of `lean_checks.py` (the
  fitted units of the four sessions of `SESSIONS`; its flash windows: an
  in-port flash only if its window ends before the exit). Every unit enters;
  the color is its StimulusResponse class (flash-excited, flash-suppressed or
  neither; `peaks.load_excited_units`, `peaks.load_suppressed_units`). The
  units of all mice are pooled; the units of each mouse are in the JSON.
- Measure: rate ÷ the mean rate of the unit (`lean_checks`), 10-ms bins. The
  response is the window peak of `lean_checks` (`peaks.window_peak`: the mean
  within ±20 ms of the largest 10-ms bin from 30 to 120 ms) minus the mean
  from -40 to 0 ms of the in-port flashes of the same gap group, for both
  periods (the rule of `peaks.py`: the baseline of the reference condition is
  taken from both, so a higher rate before the flash after the exit stays in
  the comparison). Each condition finds its own largest bin. For a
  flash-suppressed unit it is the window dip: the same window around the
  smallest bin, so its response is negative when the rate falls. The model
  trace is measured in the window of the observed trace of the same
  condition, minus the in-port baseline of the model.
- Summary: the mean ± SEM over units of each class on both axes; the JSON
  gives, for the observed and the model values, the hierarchical median
  (mice, then units) of the paired difference (after exit minus in port) with
  its bootstrap 95% interval and p.
- A unit needs `MIN_FLASHES` flashes in the gap group in both periods; if not,
  it is not in that panel. The units and mice are given once, under the class
  labels, if all panels have the same; if not, each panel gives its own.
  The display limits are those of the JSON ("display_limits"); points outside
  them are drawn at the edge with an open marker and stay in the statistics.

Writes results/glm_lean/<model>/in_port_vs_exit.json and
figures/glm_lean/<model>/in_port_vs_exit.svg; run `lean_checks` first:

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

from thesis.ephys.analyses.glm.flash_recovery import BASELINE
from thesis.ephys.analyses.glm.lean_checks import (
    CENTERS_MS,
    LONG_GAP,
    LONG_GAP_SLOTS,
    OUT,
)
from thesis.ephys.analyses.glm.peaks import window_peak
from thesis.plotting import (
    FIGURE_STYLE,
    FIXATION_COLORS,
    POINT_ALPHA,
    REFERENCE_COLOR,
    hierarchical_interval,
    label_panels,
    save_figure,
)

CLASSES = {  # name: color (the colors of the fixation classes, same meaning)
    "flash-excited": FIXATION_COLORS["fixation-excited"],
    "flash-suppressed": FIXATION_COLORS["fixation-suppressed"],
    "neither": FIXATION_COLORS["no fixation effect"],
}
CLASS_LABELS = {"neither": "no flash response"}  # in the figure; else the name
PANELS = {  # gap from the flash before: (in port, after exit) of `lean_checks`
    **{f"{40 * k} ms": (k, ("after", k)) for k in range(1, LONG_GAP_SLOTS)},
    f"≥{40 * LONG_GAP_SLOTS} ms": (LONG_GAP["in port"], LONG_GAP["after"]),
}
LIMITS = (-1.5, 3.5)  # display only (rate ÷ mean); see the JSON for points outside
HZ_PERCENTILES = (1, 99)  # with --hz: the display limits hold these (all panels)


def unit_class(unit) -> str:
    if unit["excited"]:
        return "flash-excited"
    return "flash-suppressed" if unit["suppressed"] else "neither"


SOURCES = ("observed", "model")  # index in the traces of `lean_checks`


def response(unit, key, source: int = 0, reference=None) -> float:
    """The window peak (window dip of a suppressed unit) of the flashes of `key`.

    `source` 0 is the observed trace, 1 the model prediction, measured in the
    window of the observed trace. The baseline is that of the flashes of
    `reference` (default: `key`). NaN without `MIN_FLASHES` flashes in either.
    """
    traces = unit["trace", key]
    sign = -1 if unit["suppressed"] else 1  # the dip is the peak of minus the trace
    peak = sign * window_peak(
        sign * traces[source], CENTERS_MS, latency_from=sign * traces[0]
    )
    baseline = unit["trace", key if reference is None else reference][source]
    return float(peak - baseline[BASELINE].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="M5")
    parser.add_argument("--hz", action="store_true", help="responses in spikes/s")
    args = parser.parse_args()
    model, hz = args.model, args.hz
    unit_label = "spikes/s" if hz else "firing rate ÷ mean"
    name = "in_port_vs_exit_hz" if hz else "in_port_vs_exit"
    data = pickle.loads((OUT / model / "lean_checks_units.pkl").read_bytes())
    if "mean_rate_hz" not in data[0]["units"][0]:
        raise SystemExit(f"Rerun lean_checks for {model}: no values of all units.")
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
                                response(u, k, j, keys[0])
                                * (u["mean_rate_hz"] if hz else 1)
                                for k in keys
                            ]
                            for u in d["units"]
                            if unit_class(u) == c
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

    def summary(groups) -> dict:
        both = [g[np.isfinite(g).all(1)] for g in groups]
        out = {
            "units": dict(zip(mice, (len(g) for g in both), strict=True)),
            "units_without_value": int(sum(len(g) for g in groups))
            - sum(len(g) for g in both),
        }
        if sum(len(g) for g in both) < 2:
            return out
        stack = np.concatenate(both)
        difference = hierarchical_interval([g[:, 1] - g[:, 0] for g in both if len(g)])
        return {
            **out,
            "mean_in_port": float(stack[:, 0].mean()),
            "mean_after_exit": float(stack[:, 1].mean()),
            "after_exit_minus_in_port": difference,
            "fraction_after_exit_larger": float(np.mean(stack[:, 1] > stack[:, 0])),
            "outside_display_limits": int(
                np.sum((stack < limits[0]) | (stack > limits[1]))
            ),
        }

    stats = {
        "model": model,
        "measure": ("spikes/s" if hz else "rate ÷ unit mean rate")
        + "; window peak (window dip of the "
        "flash-suppressed units) of each condition minus the -40 to 0 ms "
        "baseline of the in-port flashes of the same gap group",
        "display_limits": limits,
        **{
            panel: {
                **{
                    source: {c: summary(g) for c, g in values[source, panel].items()}
                    for source in SOURCES
                },
            }
            for panel in PANELS
        },
    }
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
            units, with_units = 0, set()
            # The flash-excited units last: on top of the larger classes.
            for z, c in enumerate(reversed(CLASSES)):
                color = CLASSES[c]
                groups = [g[np.isfinite(g).all(1)] for g in values[source, panel][c]]
                with_units |= {m for m, g in zip(mice, groups, strict=True) if len(g)}
                stack = np.concatenate(groups)
                units += len(stack)
                if not len(stack):
                    continue
                inside = ((stack >= limits[0]) & (stack <= limits[1])).all(1)
                clipped = np.clip(stack, *limits)
                axis.scatter(
                    *clipped[inside].T, s=7, color=color, alpha=POINT_ALPHA, lw=0,
                    zorder=2 + z,
                )  # fmt: skip
                axis.scatter(
                    *clipped[~inside].T, s=10, facecolor="none", edgecolor=color,
                    lw=0.6, clip_on=False, zorder=2 + z,
                )  # fmt: skip
                mean = stack.mean(0)
                sem = stack.std(0, ddof=1) / np.sqrt(len(stack))
                axis.errorbar(
                    *mean, xerr=sem[0], yerr=sem[1], fmt="o", ms=7, color=color,
                    mec="white", mew=1.2, capsize=0, lw=1.4, zorder=6 + z,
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
        same = len(set(counts.values())) == 1
        if same:  # once, under the class labels
            axes[0, -1].text(
                1.08, 0.2, counts[0, 0].replace(", ", ",\n"), color="0.3",
                transform=axes[0, -1].transAxes, ha="left", va="center", fontsize=9,
            )  # fmt: skip
        else:
            for (row, col), text in counts.items():
                axes[row, col].text(
                    0.97, 0.03, text, color="0.3", transform=axes[row, col].transAxes,
                    ha="right", va="bottom", fontsize=8.5,
                )  # fmt: skip
        figure.supxlabel(f"flash response in port ({unit_label})", fontsize=10)
        for axis, source in zip(
            axes[:, 0], ("observed", f"{model.lower()} prediction"), strict=True
        ):
            axis.set_ylabel(f"{source}\nflash response after exit\n({unit_label})")
        for i, c in enumerate(CLASSES):  # one legend: next to the last panel
            axes[0, -1].text(
                1.08, 0.8 - 0.12 * i, CLASS_LABELS.get(c, c), color=CLASSES[c],
                transform=axes[0, -1].transAxes, ha="left", va="center",
            )  # fmt: skip
        label_panels(axes.ravel(), x=-0.1)
        print(save_figure(figure, OUT / model / name))


if __name__ == "__main__":
    main()
