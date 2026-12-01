"""Draw the three learned flash kernels of the lean model M2, one axis per unit group.

Question: once the model has its own term for each flash category (`lean.py`,
M2), how does the response to a flash differ between the first flash of a
trial, a later flash in the port and a flash at or after the center exit?

Comparison: the three flash kernels of M2 (`dmat.FLASH_FIRST`,
`dmat.FLASH_LATER_IN_PORT`, `dmat.FLASH_POST_EXIT`), each 8 raised cosines
over 0-150 ms. No new fit.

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

Writes figures/glm_lean/M2/kernels.svg and results/glm_lean/M2/kernels.json
(for each unit group and kernel: the largest and smallest value and their
times, the window peak of `peaks.window_peak`, the value at 0 and 150 ms; the
units of each mouse):

    THESIS_GLM_MODEL=M2 uv run python -m thesis.ephys.analyses.glm.lean_kernels
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.fit import load_unit_records
from thesis.ephys.analyses.glm.peaks import (
    load_excited_units,
    load_suppressed_units,
    window_peak,
)
from thesis.ephys.analyses.glm.results import fitted_kernels, raw_contribution
from thesis.plotting import (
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
# term: (label, color, label position (ms, Δ log rate, alignment)), set by eye
# so that no label touches a line or an SEM band.
TERMS = {
    dmat.FLASH_FIRST: ("first flash", OBSERVED_COLOR, (45, -0.95, "right")),
    dmat.FLASH_LATER_IN_PORT: (
        "later flashes in port",
        PERIOD_COLORS["in port"],
        (135, -0.5, "right"),
    ),
    dmat.FLASH_POST_EXIT: (
        "flashes after the exit",
        PERIOD_COLORS["after exit"],
        (150, 0.12, "right"),
    ),
}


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
    for name, mask, _ in dmat.flash_classes(trials):
        columns = [i for i, c in enumerate(names) if c.startswith(f"{name}_basis")]
        got = raw_contribution(design, record["coefficients"], metadata, columns)
        got = got.reshape(len(alignments), len(centers))
        kernel = kernels[name][1]
        expected = np.zeros_like(got)
        # Every flash of the term, also those of the trials before and after.
        start = np.round(
            (flashes[mask][None] - alignments[:, None] - centers[0]) / step
        )
        for row, at in zip(
            *np.nonzero((start > -len(kernel)) & (start < len(centers)))
        ):
            s = int(start[row, at])
            lo, hi = max(s, 0), min(s + len(kernel), len(centers))
            expected[row, lo:hi] += kernel[lo - s : hi - s]
        errors[name] = float(np.abs(got - expected).max() / np.abs(kernel).max())
    return errors


def main() -> None:
    if dmat.MODEL != "M2":
        raise ValueError("Set THESIS_GLM_MODEL=M2.")
    chosen = {"excited": load_excited_units(), "suppressed": load_suppressed_units()}
    curves = {g: {term: [] for term in TERMS} for g in GROUPS}
    counts = {g: {} for g in GROUPS}
    check = {}
    for session in SESSIONS:
        root = OUT / dmat.MODEL / session
        metadata = json.loads((root / "common_design_me.json").read_text())
        if metadata["model"] != dmat.MODEL:
            raise ValueError(f"{root} is not a fit of {dmat.MODEL}.")
        final = {
            int(r["unit_id"]): r
            for r in load_unit_records(
                root / "all_fit_me/checkpoints", "unit_*_final.json"
            )
        }
        ones = np.ones(dmat.HISTORY_COLUMNS)  # the history kernel is not used
        kernels = {u: fitted_kernels(r, metadata, ones) for u, r in final.items()}
        mouse = session.split("_")[0]
        for group in GROUPS:
            units = sorted(final) if group == "all" else chosen[group][session]
            missing = set(units) - set(final)
            if missing:
                raise ValueError(f"{session}: no final fit of units {sorted(missing)}.")
            for term in TERMS:
                curves[group][term].append(
                    np.stack([kernels[u][term][1] for u in units])
                )
            counts[group][mouse] = len(units)
        if not check:  # one unit of the first session
            unit = min(final)
            check = check_reconstruction(root, metadata, final[unit], kernels[unit])
    lags = next(iter(kernels.values()))[dmat.FLASH_FIRST][0]
    if len(lags) < 100:
        raise ValueError("The flash terms were not read as kernels.")
    if max(check.values()) > 1e-4:
        raise ValueError(f"Kernel and design contribution differ: {check}")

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
            for term, (label, color, (x, y, ha)) in TERMS.items():
                mean = unit_curves(ax, lags, curves[group][term], color)
                if group == LABEL_GROUP:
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
                }
            ax.set_xlim(0, 150)
            ax.set_xlabel("time from the flash (ms)")
            ax.set_title(f"{title}: {units} units", fontsize=11)
            ax.text(-0.12, 1.06, letter, transform=ax.transAxes, weight="bold")
        axes[0].set_ylabel("flash kernel (Δ log rate)")
        axes[-1].text(
            1,
            1,
            f"{len(counts['all'])} mice",
            transform=axes[-1].transAxes,
            ha="right",
            va="top",
        )
        print(save_figure(fig, OUT / dmat.MODEL / "kernels"))
    path = OUT / dmat.MODEL / "kernels.json"
    path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
