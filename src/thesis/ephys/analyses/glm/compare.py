"""Compare models that differ only in the length of their flash kernels.

Question (Alex Huk, 2026-12-05): with flash kernels longer than 150 ms, does
the model learn a late suppression that gives the smaller response to a flash
after a short gap from the flash before (adaptation)?

Comparison: m5 (flash kernels 0-150 ms) and m5 with longer flash kernels
(default: 250, 350 and 500 ms with linear spacing, 500 ms with log spacing and
12 or 16 bases), each against the recorded activity. No new fits and no new measure: the values
are those of `checks.py` (its saved unit values, `checks_units.pkl`)
and of `kernels.py` (`load`). Observed black; each model in a shade of
the model color, darker for a longer kernel; the log-spaced models dashed (16
bases) or dotted (12 bases). The observed values are the same in all models (checked).

- trial_psth: PSTH (10-ms bins) aligned to the first flash and to the center
  exit, all units and the flash-excited units: panels a and b of
  `checks.py`. Mean over units; no SEM band, so that the models can be
  told apart (the SEM is in the `checks` figure of each model).
- flash_psth: the response to one flash (-40 to 120 ms, 10-ms bins) by the gap
  from the flash before (80, 160, ≥ 280 ms), for the later flashes in the port
  and the flashes at or after the center exit; flash-excited units; mean over
  units. These are the traces behind the peaks of flash_recovery.
- flash_recovery: the flash peak by the gap from the flash before, in the port
  (a) and after the exit (b): panels d and h of `checks.py`, all models
  on one axis. Flash-excited units; mean ± SEM over units. Peak and baseline:
  `checks.flash_peaks`.
- later_flash_kernel: the kernel of the later flashes in the port (Δ log
  firing rate) of the flash-excited units, mean ± SEM over units. The grey
  band is the part that only the longer kernels have (after 150 ms).
- Units, trials, alignment and exclusions: those of `fit.py` for the four
  sessions of `SESSIONS`; a unit needs `MIN_FLASHES` flashes in a gap group.
  The units of all mice are pooled. All models must be fit on the same units
  (checked).

Writes figures/glm/models/compare/<figure>.svg; run `checks` of each model
first:

    uv run python -m thesis.ephys.analyses.glm.compare
    uv run python -m thesis.ephys.analyses.glm.compare M5 M5_500_LOG16
"""

from __future__ import annotations

import argparse
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.checks import (
    EVENTS,
    GAP_KEYS,
    OUT,
    PSTH_MS,
    by_mouse,
    rebase,
)
from thesis.ephys.analyses.glm.flash_recovery import CENTERS_S
from thesis.ephys.analyses.glm.kernels import M5_END_MS, load
from thesis.ephys.analyses.glm.models import MODELS
from thesis.plotting import (
    FIGURE_STYLE,
    MODEL_COLOR,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    label_panels,
    save_figure,
    unit_curves,
)

DEFAULT = ["M5", "M5_250", "M5_350", "M5_500", "M5_500_LOG12", "M5_500_LOG16"]
GAPS = GAP_KEYS[:-1]  # 40 to ≥280 ms; the first flash has no gap
TICKS = ["40", "80", "120", "160", "200", "240", "≥280"]
PSTH_GAPS = {2: "80 ms", 4: "160 ms", 7: "≥280 ms"}  # gap group: label
TERM = dmat.FLASH_LATER_IN_PORT
OUT_DIR = OUT / "compare"
MARKS = {"-": "— ", "--": "-- ", ":": ".. "}  # line style: mark in its label


def name(model: str) -> str:
    """A short label: the length and spacing of the flash kernels of the model."""
    m = MODELS[model]
    length = f"{1000 * m['FLASH_WINDOW_S']:.0f} ms"
    if m.get("FLASH_LOG_STRETCH_S"):
        return f"{length}, log, {m['FLASH_BASES']} bases"
    return f"{length} kernels"


def styles(models) -> list[tuple]:
    """(color, line style) of each model: the model color, lighter for a shorter
    kernel (mixed with white, at most 55 %, still legible as text); log dashed,
    log with fewer than 16 bases dotted."""
    lengths = [MODELS[m]["FLASH_WINDOW_S"] for m in models]
    low, high = min(lengths), max(lengths)
    out = []
    for m, length in zip(models, lengths, strict=True):
        white = 0.55 * (high - length) / (high - low) if high > low else 0.0
        color = tuple((1 - white) * c + white for c in to_rgb(MODEL_COLOR))
        log = MODELS[m].get("FLASH_LOG_STRETCH_S")
        dashed = "--" if MODELS[m]["FLASH_BASES"] >= 16 else ":"
        out.append((color, dashed if log else "-"))
    return out


def mean_sem(values) -> tuple[np.ndarray, np.ndarray]:
    n = np.isfinite(values).sum(0)
    return np.nanmean(values, 0), np.nanstd(values, 0, ddof=1) / np.sqrt(n)


def pooled(data, value, excited) -> np.ndarray:
    """`value(unit)` of the units of all mice, stacked."""
    return np.concatenate(by_mouse(data, value, excited=excited))


def compare(data, value, excited) -> list[np.ndarray]:
    """Observed, then the prediction of each model, of `value(unit)` = (obs, pred)."""
    values = [pooled(d, value, excited) for d in data]
    observed = values[0][:, 0]
    for v in values[1:]:
        if not np.allclose(observed, v[:, 0], equal_nan=True):
            raise ValueError("The observed values differ between the models.")
    return [observed, *(v[:, 1] for v in values)]


def draw(axis, x, curves, lines, sem=False) -> None:
    """Draw the observed curve and the curve of each model (mean over units)."""
    for y, (color, style) in zip(curves, lines, strict=True):
        mean, error = mean_sem(y)
        if sem:
            axis.errorbar(
                x, mean, yerr=error, color=color, ls=style, marker="o", ms=4,
                capsize=2, lw=1.6,
            )  # fmt: skip
        else:
            axis.plot(x, mean, color=color, ls=style, lw=1.6)


def direct_labels(axis, models, lines, x=0.03, y=0.95, ha="left") -> None:
    """The observed and model names in their colors, stacked down from (x, y)."""
    names = ["observed", *(name(m) for m in models)]
    for i, (label, (color, style)) in enumerate(zip(names, lines, strict=True)):
        axis.text(
            x, y - 0.068 * i, MARKS[style] + label, color=color,
            ha=ha, va="top", transform=axis.transAxes, fontsize=9,
        )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", default=DEFAULT)
    args = parser.parse_args()
    models = args.models
    if len(models) < 2:
        raise SystemExit("Give two models or more.")
    data = [pickle.loads((OUT / m / "checks_units.pkl").read_bytes()) for m in models]
    for d in data:
        rebase(d)  # the peaks are not in the saved file
    ids = [[[u["id"] for u in d["units"]] for d in m] for m in data]
    if any(i != ids[0] for i in ids):
        raise ValueError(f"{models} were not fit on the same units.")
    lines = [(OBSERVED_COLOR, "-"), *styles(models)]
    mice = len(data[0])
    count = {
        excited: sum(u["excited"] or not excited for d in data[0] for u in d["units"])
        for excited in (False, True)
    }
    group = {
        False: f"all units ({count[False]} units, {mice} mice)",
        True: f"flash-excited units ({count[True]} units, {mice} mice)",
    }

    with plt.rc_context({**FIGURE_STYLE, "font.size": 11}):
        # trial_psth
        figure, axes = plt.subplots(
            2, 2, figsize=(11, 7), sharex="col", layout="constrained"
        )
        for col, key in enumerate(EVENTS):
            x = data[0][0]["times"][key][PSTH_MS]
            for row, excited in enumerate((False, True)):
                axis = axes[row, col]
                curves = compare(data, lambda u, k=key: u[k, "all"], excited)
                draw(axis, x, curves, lines)
                axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
                axis.set_title(group[excited], fontsize=11)
            axes[1, col].set_xlabel(f"time from the {key} (s)")
        for axis in axes[:, 0]:
            axis.set_ylabel("firing rate (÷ mean)")
        direct_labels(axes[1, 0], models, lines, x=0.97, y=0.97, ha="right")
        label_panels(axes.ravel())
        print(save_figure(figure, OUT_DIR / "trial_psth"))

        # flash_psth
        x = 1000 * CENTERS_S
        figure, axes = plt.subplots(
            2, len(PSTH_GAPS), figsize=(11, 6.5), sharex=True, sharey=True,
            layout="constrained",
        )  # fmt: skip
        for row, (where, key) in enumerate(
            (("in port", lambda k: k), ("after exit", lambda k: ("after", k)))
        ):
            for axis, (gap, label) in zip(axes[row], PSTH_GAPS.items(), strict=True):
                curves = compare(
                    data, lambda u, g=gap: u["trace", key(g)], excited=True
                )
                draw(axis, x, curves, lines)
                axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
                axis.set_title(f"{where}, gap {label}", fontsize=11)
            axes[row, 0].set_ylabel("firing rate (÷ mean)\nflash-excited units")
        for axis in axes[-1]:
            axis.set_xlabel("time from the flash (ms)")
        direct_labels(axes[0, 0], models, lines)
        label_panels(axes.ravel())
        print(save_figure(figure, OUT_DIR / "flash_psth"))

        # flash_recovery
        x = np.arange(len(GAPS))
        figure, axes = plt.subplots(
            1, 2, figsize=(10, 3.8), sharey=True, layout="constrained"
        )
        for axis, key, where in (
            (axes[0], lambda k: k, "in port"),
            (axes[1], lambda k: ("after", k), "after exit"),
        ):
            curves = compare(
                data, lambda u: np.array([u["peak", key(k)] for k in GAPS]).T, True
            )
            draw(axis, x, curves, lines, sem=True)
            for y, label in zip(curves, ["observed", *models], strict=True):
                print(where, label, np.round(mean_sem(y)[0], 2).tolist())
            axis.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
            axis.set_xticks(x, TICKS)
            axis.set_xlabel("gap from the flash before (ms)")
            axis.set_title(where, fontsize=11)
        axes[0].set_ylabel(f"flash peak (firing rate ÷ mean)\n{group[True]}")
        direct_labels(axes[0], models, lines)
        label_panels(axes)
        print(save_figure(figure, OUT_DIR / "flash_recovery"))

        # later_flash_kernel
        figure, axis = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
        end = 1000 * max(MODELS[m]["FLASH_WINDOW_S"] for m in models)
        axis.axvspan(M5_END_MS, end, color="0.93", lw=0)
        axis.text(
            (M5_END_MS + end) / 2, 0.44, "only in the longer kernels",
            color="0.4", ha="center",
        )  # fmt: skip
        axis.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
        for model, (color, style) in zip(models, lines[1:], strict=True):
            kernels = load(model, {TERM: None})
            mean = unit_curves(
                axis,
                kernels["lags"][TERM],
                kernels["curves"]["excited"][TERM],
                color,
            )
            axis.lines[-1].set_linestyle(style)
            axis.lines[-1].set_linewidth(1.8)
            after = kernels["lags"][TERM] > M5_END_MS + 10
            if after.any():
                print(
                    model, "largest |kernel| after 160 ms:", np.abs(mean[after]).max()
                )
        direct_labels(axis, models, lines, x=0.97, y=0.5, ha="right")  # under 0
        axis.texts[-len(lines)].remove()  # no observed curve here
        axis.set_xlim(0, end)
        axis.set_ylim(-0.5, 0.5)
        axis.set_xlabel("time from the flash (ms)")
        axis.set_ylabel("kernel of the later flashes in port\n(Δ log firing rate)")
        axis.set_title(group[True], fontsize=11)
        print(save_figure(figure, OUT_DIR / "later_flash_kernel"))


if __name__ == "__main__":
    main()
