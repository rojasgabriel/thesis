"""Draw the learned flash kernels of a lean model, one axis per unit group.

Question: what response to a flash did each lean model (`lean.py`) learn, and
once a model has its own term for each flash category, how does the response
differ between the first flash of a trial, a later flash in the port and a
flash at or after the center exit?

Comparison: the flash kernels of the model (`MODEL_TERMS`): M0 one kernel for
every flash (`dmat.FLASH_COMMON`); M1 the first flash and the other flashes;
M2 the first flash, the later flashes in port and the flashes after the exit;
M3 as M2, with the first flash after the exit apart from the later ones;
M4 and M5 the flash kernels of M2, M6 those of M3; M5_250, M5_350 and
M5_500 those of M2, longer; M5_500_LOG12 and M5_500_LOG16 those of M5_500
with 12 or 16 log-spaced cosines. Each is 8 raised cosines over 0-150 ms (M5_xxx:
13, 18, 26 over 0-xxx ms); the time axis ends at the end of the kernel
(`dmat.FLASH_WINDOW_S` of the model), and a longer kernel has a dashed line at
150 ms, where the M5 kernels end. No new fit. The y axis is the same for all
models (`Y_LIMITS`).

Task kernels (Alex Huk, 2026-12-01: what is the fixation suppression, and
what do a fixation term and the choice terms take up?):

- M4 to M6: the fixation kernel (`dmat.PORT_ENTRY`), one impulse at the
  center entry of each trial; aligned to the center entry. Figure
  fixation_kernel.svg.
- M5, M6: the left-choice and the right-choice kernels (`dmat.CHOICE_LEFT`,
  `dmat.CHOICE_RIGHT`), one impulse at the center exit in the term of the
  response side; aligned to the center exit, on the same axes. Figure
  choice_kernels.svg. M5_CHOICE_FLASH: the impulse is at the first flash, so
  the kernels are aligned to it, with the band of the center exit.
  M5_CHOICE_PRE: aligned to the center exit, from 0.9 s before it.
- The time range of each kernel is that of the saved design manifest
  (`kernel_range_s`). Same unit groups, panels and statistics as the flash
  kernels; the y axis is free (shared by the three panels).
- `--compare M2` (with THESIS_GLM_MODEL=M5): the flash kernels of the two
  models on the same axes, one row per flash term of both models, the same
  three unit groups (m2 gray, m5 in the color of the term). Shows how the
  flash kernels change when the task terms are in. With THESIS_GLM_MODEL=M5_500
  and `--compare M5`: how the kernels change when they are longer (the m5
  kernels end at 150 ms). With THESIS_GLM_MODEL=M5_500_LOG12 and
  `--compare M5_500`: how the kernels change with log-spaced bases. Figure flash_kernels_vs_<model>.svg; no JSON.

- Kernel of a term: its basis times its weights from the final refit of each
  unit, with each weight divided by the scale of its z-scored column
  (`results.fitted_kernels`), in Δ log rate.
- Alignment: the time from the flash (ms). Each flash is in exactly one term.
- Baseline: none. A kernel is the change of log rate that the flash adds to
  the other terms of the model (intercept, spike history, the other flash
  kernels).
- Units, one panel each (`GROUPS`): all fitted units, the flash-excited units
  (`peaks.load_excited_units`) and the flash-suppressed units
  (`peaks.load_suppressed_units`) of the four sessions of `SESSIONS`; unit,
  trial and bin rules are those of `fit.py`. The sampling unit is the unit.
  The units of all mice are pooled: mean ± SEM over units.
- Check: for one unit, the contribution of each term from the design columns
  and the weights (`results.raw_contribution`) must equal its kernel placed at
  each flash of that term (`check_reconstruction`); the JSON gives the error.

Writes figures/glm_lean/<model>/kernels.svg and
results/glm_lean/<model>/kernels.json
(for each unit group and kernel: the largest and smallest value and their
times, the window peak of `peaks.window_peak`, the value at 0 and 150 ms and
at the end of the kernel (`end_ms`); the
units of each mouse; for M4 to M6 also "task_kernels": for each unit group
and task kernel the largest and smallest value and their times (s), the value
at 0 and at the end of the kernel), and for M4 to M6 the task-kernel figures:

    THESIS_GLM_MODEL=M2 uv run python -m thesis.ephys.analyses.glm.lean_kernels
    THESIS_GLM_MODEL=M5 uv run python -m thesis.ephys.analyses.glm.lean_kernels --compare M2

    THESIS_GLM_MODEL=M5_500 uv run python -m thesis.ephys.analyses.glm.lean_kernels --compare M5

(The other models the same way.)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.fit import load_unit_records
from thesis.ephys.analyses.glm.lean import MODELS
from thesis.ephys.analyses.glm.peaks import (
    load_excited_units,
    load_suppressed_units,
    window_peak,
)
from thesis.ephys.analyses.glm.results import fitted_kernels, raw_contribution
from thesis.plotting import (
    CONCEPT_COLORS,
    FIGURE_STYLE,
    OBSERVED_COLOR,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    save_figure,
    unit_curves,
)

OUT = Path("results/glm_lean")
# Unit group: panel title. Each panel holds the three kernels of its units.
GROUPS = {
    "all": "all units",
    "excited": "flash-excited",
    "suppressed": "flash-suppressed",
}
LABEL_GROUP = "suppressed"  # the kernel labels are drawn once, in this panel
EXIT_FIRST_COLOR = "#005A40"  # darker than the after-exit green, legible as text
Y_LIMITS = (-1.25, 1.1)  # the same for every model, set to hold all of them
END = "end"
M5_END_MS = 150  # the end of the M5 flash kernels, marked in the longer ones
# Model: {term: (label, color, label position (ms, Δ log rate, alignment))}.
# The positions are set by eye so that no label touches a line or an SEM band.
# A position at `END` ms is at the end of the flash kernel of the model.
# Blue (visual) is a kernel for flashes of both periods; dark green is the
# first flash after the exit (green: after the exit).
MODEL_TERMS = {
    "M0": {
        dmat.FLASH_COMMON: (
            "every flash",
            CONCEPT_COLORS["visual"],
            (END, 0.12, "right"),
        ),
    },
    "M1": {
        dmat.FLASH_FIRST: ("first flash", OBSERVED_COLOR, (45, -0.95, "right")),
        dmat.FLASH_OTHER: (
            "other flashes",
            CONCEPT_COLORS["visual"],
            (END, 0.12, "right"),
        ),
    },
    "M2": {
        dmat.FLASH_FIRST: ("first flash", OBSERVED_COLOR, (45, -0.95, "right")),
        dmat.FLASH_LATER_IN_PORT: (
            "later flashes in port",
            PERIOD_COLORS["in port"],
            (135, -0.5, "right"),
        ),
        dmat.FLASH_POST_EXIT: (
            "flashes after the exit",
            PERIOD_COLORS["after exit"],
            (END, 0.12, "right"),
        ),
    },
    "M3": {
        dmat.FLASH_FIRST: ("first flash", OBSERVED_COLOR, (45, -0.95, "right")),
        dmat.FLASH_LATER_IN_PORT: (
            "later flashes in port",
            PERIOD_COLORS["in port"],
            (135, -0.5, "right"),
        ),
        dmat.FLASH_EXIT_FIRST: (
            "first flash after the exit",
            EXIT_FIRST_COLOR,
            (END, 0.3, "right"),
        ),
        dmat.FLASH_EXIT_LATER: (
            "later flashes after the exit",
            PERIOD_COLORS["after exit"],
            (END, 0.12, "right"),
        ),
    },
}
MODEL_TERMS |= {
    "M4": MODEL_TERMS["M2"],
    "M5": MODEL_TERMS["M2"],
    "M6": MODEL_TERMS["M3"],
}
# In M6 the first flash after the exit is deeper in the suppressed units:
# the in-port label goes under the first-flash kernel.
MODEL_TERMS["M6"] = {
    **MODEL_TERMS["M6"],
    dmat.FLASH_LATER_IN_PORT: (
        "later flashes in port",
        PERIOD_COLORS["in port"],
        (END, -1.13, "right"),
    ),
}
# M5 with longer flash kernels: the labels of M2, stacked at the right end,
# above the kernels (near 0 there), under the mouse count. Set again by eye
# once the fits exist.
MODEL_TERMS |= dict.fromkeys(("M5_CHOICE_FLASH", "M5_CHOICE_PRE"), MODEL_TERMS["M2"])
for _model in ("M5_250", "M5_350", "M5_500", "M5_500_LOG12", "M5_500_LOG16"):
    MODEL_TERMS[_model] = {
        term: (label, color, (END, y, "right"))
        for (term, (label, color, _)), y in zip(
            MODEL_TERMS["M2"].items(), (0.55, 0.4, 0.25)
        )
    }
# Task kernels of M4 to M6, by the names of `dmat.PORT_ENTRY`,
# `dmat.CHOICE_LEFT` and `dmat.CHOICE_RIGHT` (strings here, so that this module
# imports with a `dmat` that does not have them). The fixation is a task term
# (vermillion). The two sides take the two Okabe-Ito colors that no concept
# here uses (orange, sky blue): not the visual blue, not the model color. They
# are lighter than the concept colors, so their labels are bold.
PORT_ENTRY, CHOICE_LEFT, CHOICE_RIGHT = "port_entry", "choice_left", "choice_right"
TASK_FIGURES = {  # figure: (event, {term: (label, color)})
    "fixation_kernel": (
        "center entry",
        {PORT_ENTRY: ("fixation", CONCEPT_COLORS["task"])},
    ),
    "choice_kernels": (
        "center exit",
        {
            CHOICE_LEFT: ("left choice", "#E69F00"),
            CHOICE_RIGHT: ("right choice", "#56B4E9"),
        },
    ),
}
COMPARE_COLOR = "0.45"  # the flash kernels of the other model in --compare


def check_reconstruction(root: Path, metadata: dict, record: dict, kernels) -> dict:
    """Return the largest |design contribution - kernel at the flashes| of each term."""
    design = np.load(root / "common_design_me.npy", mmap_mode="r")
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    centers = prepared["relative_centers"]
    step = centers[1] - centers[0]
    alignments = prepared["alignments"]
    flashes = dmat.flash_events(trials)
    names = metadata["column_names"]
    errors = {}
    # One common kernel (M0): every flash is in its term.
    classes = dmat.flash_classes(trials) or [
        (dmat.FLASH_COMMON, np.ones(len(flashes), bool), None)
    ]
    events = [(name, flashes[mask]) for name, mask, _ in classes]
    # The task impulses of M4 to M6: center entry; center exit by the side
    # (M5_CHOICE_FLASH: the first flash by the side).
    exits = trials["center_exit_s"].to_numpy(float)
    if dmat.CHOICE_EVENT == "first_flash":
        exits = np.asarray(alignments, float)
    response = trials["response"].to_numpy()
    task_events = {
        PORT_ENTRY: trials["center_entry_s"].to_numpy(float),
        CHOICE_LEFT: exits[response == -1],
        CHOICE_RIGHT: exits[response == 1],
    }
    events += [(name, t) for name, t in task_events.items() if name in kernels]
    for name, times in events:
        columns = [i for i, c in enumerate(names) if c.startswith(f"{name}_basis")]
        got = raw_contribution(design, record["coefficients"], metadata, columns)
        got = got.reshape(len(alignments), len(centers))
        lags_ms, kernel = kernels[name]
        expected = np.zeros_like(got)
        # Every event of the term, also those of the trials before and after.
        # A kernel with a part before its event starts at its first lag.
        times = times + lags_ms[0] / 1000
        start = np.round((times[None] - alignments[:, None] - centers[0]) / step)
        for row, at in zip(
            *np.nonzero((start > -len(kernel)) & (start < len(centers)))
        ):
            s = int(start[row, at])
            lo, hi = max(s, 0), min(s + len(kernel), len(centers))
            expected[row, lo:hi] += kernel[lo - s : hi - s]
        errors[name] = float(np.abs(got - expected).max() / np.abs(kernel).max())
    return errors


def load(model: str, terms) -> dict:
    """Return the kernels of `terms` of one model: curves, unit counts, lags (ms),
    the kernel range of each task term (s, from the manifest) and the check."""
    chosen = {"excited": load_excited_units(), "suppressed": load_suppressed_units()}
    curves = {g: {term: [] for term in terms} for g in GROUPS}
    counts = {g: {} for g in GROUPS}
    units_of = {}
    lags, ranges, check, fixation, travel, to_exit = {}, {}, {}, [], [], []
    with dmat.switched(MODELS[model]):
        for session in SESSIONS:
            root = OUT / model / session
            metadata = json.loads((root / "common_design_me.json").read_text())
            if metadata["model"] != model:
                raise ValueError(f"{root} is not a fit of {model}.")
            ranges |= {
                item["name"]: item.get("kernel_range_s")
                for item in metadata["task_manifest"]
            }
            final = {
                int(r["unit_id"]): r
                for r in load_unit_records(
                    root / "all_fit_me/checkpoints", "unit_*_final.json"
                )
            }
            units_of[session] = sorted(final)
            prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
            trials = dmat._load_selected_trials(prepared)
            to_exit.append(trials["center_exit_s"] - prepared["alignments"])
            fixation.append(trials["center_exit_s"] - trials["center_entry_s"])
            travel.append(trials["response_port_entry_s"] - trials["center_exit_s"])
            ones = np.ones(dmat.HISTORY_COLUMNS)  # the history kernel is not used
            kernels = {u: fitted_kernels(r, metadata, ones) for u, r in final.items()}
            mouse = session.split("_")[0]
            for group in GROUPS:
                units = sorted(final) if group == "all" else chosen[group][session]
                missing = set(units) - set(final)
                if missing:
                    raise ValueError(
                        f"{session}: no final fit of units {sorted(missing)}."
                    )
                for term in terms:
                    curves[group][term].append(
                        np.stack([kernels[u][term][1] for u in units])
                    )
                counts[group][mouse] = len(units)
            if not check:  # one unit of the first session
                unit = min(final)
                check = check_reconstruction(root, metadata, final[unit], kernels[unit])
        sample = next(iter(kernels.values()))
        lags = {term: sample[term][0] for term in terms}
    if max(check.values()) > 1e-4:
        raise ValueError(f"Kernel and design contribution differ: {check}")
    return {
        "curves": curves,
        "counts": counts,
        "units": units_of,
        "lags": lags,
        "ranges": ranges,
        "check": check,
        # the 5th, 50th and 95th percentiles of center exit - center entry
        "center_exit_s": np.percentile(np.concatenate(fixation), [5, 50, 95]).tolist(),
        # the same of side port entry - center exit
        "side_entry_s": np.percentile(np.concatenate(travel), [5, 50, 95]).tolist(),
        # the same of center exit - first flash
        "exit_from_flash_s": np.percentile(
            np.concatenate(to_exit), [5, 50, 95]
        ).tolist(),
    }


def kernel_stats(mean, lags_s) -> dict:
    """Largest and smallest value and their times (s), at 0 and at the end."""
    top, low = int(np.argmax(mean)), int(np.argmin(mean))
    return {
        "peak": float(mean[top]),
        "peak_s": float(lags_s[top]),
        "trough": float(mean[low]),
        "trough_s": float(lags_s[low]),
        "at_0_s": float(mean[0]),
        "at_end": float(mean[-1]),
        "end_s": float(lags_s[-1]),
    }


def plot_task(name, event, terms, loaded, report) -> None:
    """One figure of task kernels: one panel per unit group, the terms on the
    same axes; adds the statistics to `report["task_kernels"]`."""
    counts = loaded["counts"]
    with plt.rc_context({**FIGURE_STYLE, "font.size": 11}):
        fig, axes = plt.subplots(
            1, len(GROUPS), figsize=(13, 3.8), sharey=True, layout="constrained"
        )
        for letter, ax, (group, title) in zip("abc", axes, GROUPS.items()):
            units = sum(counts[group].values())
            entry = report["task_kernels"].setdefault(group, {})
            ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
            # The next event of the trial, over the trials: band from the 5th
            # to the 95th percentile, dashed line at the median.
            key, what = (
                ("center_exit_s", "center exit")
                if PORT_ENTRY in terms
                else ("exit_from_flash_s", "center exit")
                if event == "first flash"
                else ("side_entry_s", "side port entry")
            )
            low, leave, high = loaded[key]
            report[f"{key}_5_50_95"] = [low, leave, high]
            ax.axvspan(low, high, color=REFERENCE_COLOR, alpha=0.15, lw=0)
            ax.axvline(leave, color=REFERENCE_COLOR, ls="--", lw=0.8)
            if group == LABEL_GROUP:
                ax.text(
                    leave + 0.01,
                    0.03,
                    f"{what} in\n90 % of trials\n(dashed: median)",
                    color=REFERENCE_COLOR,
                    fontsize=9,
                    transform=ax.get_xaxis_transform(),
                )
            for i, (term, (label, color)) in enumerate(terms.items()):
                if loaded["ranges"].get(term) is None:
                    raise ValueError(
                        f"The design manifest has no kernel_range_s of {term}."
                    )
                start, stop = loaded["ranges"][term]
                lags_s = loaded["lags"][term] / 1000
                if abs(lags_s[-1] - stop) > 0.002 or abs(lags_s[0] - start) > 0.002:
                    raise ValueError(
                        f"The kernel of {term} ({lags_s[0]:.3f} to {lags_s[-1]:.3f} "
                        f"s) is not the manifest range {start} to {stop} s: "
                        "results.fitted_kernels does not know its basis."
                    )
                mean = unit_curves(ax, lags_s, loaded["curves"][group][term], color)
                entry[label] = {"term": term, **kernel_stats(mean, lags_s)}
                if group == LABEL_GROUP:
                    ax.text(
                        0.98,
                        0.97 - 0.09 * i,
                        label,
                        color=color,
                        weight="bold",
                        ha="right",
                        va="top",
                        transform=ax.transAxes,
                    )
            ax.set_xlim(start, stop)
            ax.set_xlabel(f"time from the {event} (s)")
            mice = f", {len(counts[group])} mice" if group == "all" else ""
            ax.set_title(f"{title}: {units} units{mice}", fontsize=11)
            ax.text(-0.12, 1.06, letter, transform=ax.transAxes, weight="bold")
        what = "fixation kernel" if len(terms) == 1 else "choice kernels"
        axes[0].set_ylabel(f"{what} (Δ log firing rate)")
        print(save_figure(fig, OUT / dmat.MODEL / name))


def plot_compare(other: str) -> None:
    """The flash kernels of this model and of `other` on the same axes."""
    mine = MODEL_TERMS[dmat.MODEL]
    terms = {t: v for t, v in mine.items() if t in MODEL_TERMS[other]}
    if not terms:
        raise ValueError(f"{dmat.MODEL} and {other} have no flash term in common.")
    this, that = load(dmat.MODEL, terms), load(other, terms)
    if this["units"] != that["units"]:
        raise ValueError(f"{dmat.MODEL} and {other} were fit on different units.")
    # The longer flash kernel of the two models (ms).
    end = 1000 * max(MODELS[m]["FLASH_WINDOW_S"] for m in (dmat.MODEL, other))
    with plt.rc_context({**FIGURE_STYLE, "font.size": 11}):
        fig, axes = plt.subplots(
            len(terms),
            len(GROUPS),
            figsize=(13, 3.2 * len(terms)),
            sharex=True,
            sharey=True,
            layout="constrained",
            squeeze=False,
        )
        for row, (term, (label, color, _)) in zip(axes, terms.items()):
            for ax, group in zip(row, GROUPS):
                ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
                if end > M5_END_MS:
                    ax.axvline(M5_END_MS, color=REFERENCE_COLOR, ls="--", lw=0.6)
                for loaded, c in ((that, COMPARE_COLOR), (this, color)):
                    unit_curves(
                        ax, loaded["lags"][term], loaded["curves"][group][term], c
                    )
            row[0].set_ylabel(f"{label}\n(Δ log firing rate)", color=color)
            # The model names in the colors of this row, in the first panel.
            for i, (name, c) in enumerate(
                ((dmat.MODEL.lower(), color), (other.lower(), COMPARE_COLOR))
            ):
                row[0].text(
                    0.98,
                    0.97 - 0.1 * i,
                    name,
                    color=c,
                    ha="right",
                    va="top",
                    transform=row[0].transAxes,
                )
        for letter, ax, (group, title) in zip("abc", axes[0], GROUPS.items()):
            units = sum(this["counts"][group].values())
            ax.set_title(f"{title}: {units} units", fontsize=11)
            ax.text(-0.12, 1.08, letter, transform=ax.transAxes, weight="bold")
        for ax in axes[-1]:
            ax.set_xlabel("time from the flash (ms)")
        axes[0, 0].set_xlim(0, end)
        axes[0, 0].set_ylim(Y_LIMITS)
        print(save_figure(fig, OUT / dmat.MODEL / f"flash_kernels_vs_{other.lower()}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--compare",
        metavar="MODEL",
        help="only draw the flash kernels of this model against those of MODEL",
    )
    args = parser.parse_args()
    if dmat.MODEL not in MODEL_TERMS:
        raise ValueError(f"Set THESIS_GLM_MODEL to one of {sorted(MODEL_TERMS)}.")
    for name in (PORT_ENTRY, CHOICE_LEFT, CHOICE_RIGHT):  # the names of `dmat`
        attribute = name.upper()
        if getattr(dmat, attribute, name) != name:
            raise ValueError(f"dmat.{attribute} is not {name!r}.")
    if args.compare:
        if args.compare not in MODEL_TERMS:
            raise ValueError(f"--compare takes one of {sorted(MODEL_TERMS)}.")
        plot_compare(args.compare)
        return
    terms = MODEL_TERMS[dmat.MODEL]
    first = json.loads(
        (OUT / dmat.MODEL / SESSIONS[0] / "common_design_me.json").read_text()
    )
    present = {item["name"] for item in first["task_manifest"]}
    if dmat.CHOICE_EVENT == "first_flash":
        TASK_FIGURES["choice_kernels"] = (
            "first flash",
            TASK_FIGURES["choice_kernels"][1],
        )
    task = {
        name: (event, {t: v for t, v in task_terms.items() if t in present})
        for name, (event, task_terms) in TASK_FIGURES.items()
        if present & set(task_terms)
    }
    every = {**terms, **{t: v for _, ts in task.values() for t, v in ts.items()}}
    loaded = load(dmat.MODEL, every)
    curves, counts, check = loaded["curves"], loaded["counts"], loaded["check"]
    lags = loaded["lags"][next(iter(terms))]
    if len(lags) < 100:
        raise ValueError("The flash terms were not read as kernels.")

    end = 1000 * dmat.FLASH_WINDOW_S
    report = {
        "model": dmat.MODEL,
        "reconstruction_error_relative_to_kernel_max": check,
        "groups": {},
    }
    with plt.rc_context({**FIGURE_STYLE, "font.size": 11}):
        fig, axes = plt.subplots(
            1, len(GROUPS), figsize=(13, 3.8), sharey=True, layout="constrained"
        )
        for letter, ax, (group, title) in zip("abc", axes, GROUPS.items()):
            units = sum(counts[group].values())
            entry = report["groups"][group] = {
                "units": units,
                "units_of_each_mouse": ", ".join(
                    f"{m} {n}" for m, n in counts[group].items()
                ),
                "kernels": {},
            }
            ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
            if end > M5_END_MS:
                ax.axvline(M5_END_MS, color=REFERENCE_COLOR, ls="--", lw=0.6)
                if group == LABEL_GROUP:
                    ax.text(
                        M5_END_MS + 5,
                        Y_LIMITS[0] + 0.05,
                        "end of the m5 kernels",
                        color=REFERENCE_COLOR,
                        fontsize=9,
                        va="bottom",
                    )
            for term, (label, color, (x, y, ha)) in terms.items():
                mean = unit_curves(ax, lags, curves[group][term], color)
                if group == LABEL_GROUP:
                    x = end if x == END else x
                    ax.text(x, y, label, color=color, ha=ha, va="center")
                top = int(np.argmax(mean))
                low = int(np.argmin(mean))
                entry["kernels"][label] = {
                    "term": term,
                    "peak": float(mean[top]),
                    "peak_ms": float(lags[top]),
                    "trough": float(mean[low]),
                    "trough_ms": float(lags[low]),
                    "window_peak": float(window_peak(mean, lags)),
                    "at_0_ms": float(mean[0]),
                    "at_150_ms": float(np.interp(150, lags, mean)),
                    "end_ms": end,
                    "at_end": float(np.interp(end, lags, mean)),
                }
            ax.set_xlim(0, end)
            ax.set_ylim(Y_LIMITS)
            ax.set_xlabel("time from the flash (ms)")
            ax.set_title(f"{title}: {units} units", fontsize=11)
            ax.text(-0.12, 1.06, letter, transform=ax.transAxes, weight="bold")
        axes[0].set_ylabel("flash kernel (Δ log firing rate)")
        axes[-1].text(
            1,
            1,
            f"{len(counts['all'])} mice",
            transform=axes[-1].transAxes,
            ha="right",
            va="top",
        )
        print(save_figure(fig, OUT / dmat.MODEL / "kernels"))
    if task:
        report["task_kernels"] = {}
        for name, (event, task_terms) in task.items():
            plot_task(name, event, task_terms, loaded, report)
    path = OUT / dmat.MODEL / "kernels.json"
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
