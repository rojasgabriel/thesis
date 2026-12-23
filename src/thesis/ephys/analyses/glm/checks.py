"""Compare the held-out prediction of one GLM model with the recorded activity.

Question: where is a model (`models.MODELS`) systematically off?
Anne and Alex (2026-11-30): judge a model by its predicted activity against
the data, not by D² or bits per spike, and add a term only where the model is
off. Anne's test of spike history: the response to a flash is smaller after a
short gap from the flash before (adaptation). Does the model, with spike
history only, predict a smaller response after a short gap than after a long
one? Alex (2026-12-01): what is the "fixation suppression" (the rate in the
fixation against the rate before the center entry), and do a fixation term
(M4) and two choice terms (M5) remove the too-high prediction from about
0.1 s after the first flash to the center exit, and the change at the exit?

Comparison: the observed counts against the held-out expected counts of the
same bins. Each trial is predicted by the cross-validation fold that did not
fit it, with the recorded spikes of the unit as history (one step ahead)
(`conditional_dispersion.unit_predictions`, which checks each fold against its
saved held-out likelihood). Folds with no test spikes have no model; their
bins are not used. No new fits. Observed and predicted go through the same
measure, and each comparison is paired by unit.

- Sessions, trials, alignment and exclusions: those of `fit.py`, on the 1-ms
  grid of the fit, for the four sessions of `SESSIONS`. Valid bins end at the
  response entry.
- Units: all fitted units for a, b, e, g and the first axis of f; the
  flash-excited units (`peaks.load_excited_units`) with a fit for c, d and the
  second axis of a, b and f. The sampling unit is the unit; the units of all
  mice are pooled.
- Measure: rate ÷ the mean rate of the unit over its scored bins. No baseline
  is subtracted, except in the flash peaks of c, d and h: there the
  pre-stimulus level (Gabriel, 2026-12-17; `rebase`).
- a, b: PSTH (10-ms bins) aligned to the first flash and to the center exit;
  mean ± SEM over units. The third axis splits the trials by flash rate:
  low < 12 Hz < high (12 Hz trials are left out of the split only).
- c: the response to a flash, by category: the first flash of the trial, a
  later flash in the port, a flash at or after the center exit. A flash in
  the port is used only if its window (-40 to 120 ms) ends before the exit,
  and a flash after the exit only if it is in the valid bins
  (`flash_recovery.flash_windows`). Window peak = the mean within ±10 ms of
  the largest 10-ms bin from 0 to 120 ms, found in one half of the trials and
  measured in the other half (`peaks.split_half_peak`), minus the
  pre-stimulus level of the unit: the mean from -40 to 0 ms of its
  first-flash trace (before the first flash of the trial), the observed and
  the predicted trace each minus its own level, so that an error of the
  level stays out of the comparison of the responses. The prediction is
  measured in the window of the observed peak. JSON checks: "40 ms before each
  flash": with the mean from -40 to 0 ms of the same flashes (the measure
  until 2026-12-17); "same trials": the peak found and measured on all trials,
  which noise makes too large; "model peak in its own window": the predicted
  peak at its own time, so that a model that is late does not read as small.
- d: the same peak of the later in-port flashes by the gap from the flash
  before (the groups of `flash_recovery.py`: 40-ms slots, 280 ms or more in
  one group), and the first flash. Adaptation = peak after a short gap minus
  peak after a long gap (≥ 280 ms). The main short gap is 80 ms: at 40 ms the
  response to the flash before falls into the peak window. 40 ms is in the
  JSON too.
- e: residual = observed minus predicted, in 20-ms bins, from the first flash
  (only bins 0.2 s or more before the center exit) and from the center exit;
  a 20-ms bin with less than a quarter of the trials is not shown or used.
  For each fixed window (around the first flash, the fixation, 0.2 s before
  and 0.4 s after the exit; the JSON key of the fixation window is "hold in
  port")
  each unit has one mean residual; the JSON gives the pooled median, the
  fraction of units with its sign, and where the mean curve is largest.
- f: PSTH (10-ms bins) aligned to the center entry, -0.4 to 1.0 s; mean ± SEM
  over units. A 10-ms bin with less than a quarter of the trials is not
  shown. Grey band: the 5th to the 95th percentile of the center exit time
  over the trials of all sessions; dashed line in it: the median. JSON "fixation_suppression": for each unit, the rate ÷ mean rate in
  the 0.3 s before the center entry and from 0.2 s after the entry to the
  center exit (each trial-bin weighted the same), and the paired difference
  (fixation minus before), observed and predicted, for all units and for the
  flash-excited units. This difference is the "fixation suppression".
- g: PSTH aligned to the center exit for the left-choice and the right-choice
  trials (`trials["response"]`: 1 right, -1 left), all units; same rule for
  the bins as f. JSON "choice": for each side, the number of trials of each
  mouse and the per-unit mean residual from 0 to 0.4 s after the exit (the
  statistics of e).
- h: d for the flashes at or after the center exit: the same peak by the gap
  from the flash before (which can be a flash in the port) and the 80 ms minus
  ≥ 280 ms difference; no first flash. JSON "gap_peak_after_exit" and
  "adaptation_after_exit". In d and h a point with a white face has no value
  from one mouse or more (a unit needs `MIN_FLASHES` flashes in the group).
- Statistics: pooled median with the hierarchical-bootstrap 95% interval
  (mice, then units; `plotting.hierarchical_interval`). D² and bits per
  spike are in the JSON as a report only.
- The saved unit values (`checks_units.pkl`) hold the flash traces of
  every unit, with its "excited" and "suppressed" class and its mean rate
  (spikes/s; the divisor of all its values), and also the later
  flashes in the port and after the exit with a gap of `LONG_GAP_SLOTS` × 40 ms
  or more in one group (`in_port_vs_exit.py`). The figure and the JSON use
  the flash-excited units only.

Writes results/glm/models/<model>/checks.json and
figures/glm/models/<model>/checks.svg:

    THESIS_GLM_MODEL=M0 uv run python -m thesis.ephys.analyses.glm.checks
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.conditional_dispersion import unit_predictions
from thesis.ephys.analyses.glm.fit import load_unit_records
from thesis.ephys.analyses.glm.flash_recovery import (
    BASELINE,
    CENTERS_S,
    MIN_FLASHES,
    flash_windows,
)
from thesis.ephys.analyses.glm.models import OUT
from thesis.ephys.analyses.glm.peaks import (
    load_excited_units,
    load_suppressed_units,
    split_half_peak,
    window_peak,
)
from thesis.ephys.analyses.glm.residual_timing import SPAN, realign
from thesis.ephys.trials import CATEGORY_BOUNDARY_HZ
from thesis.plotting import (
    FIGURE_STYLE,
    MODEL_COLOR,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    hierarchical_interval,
    label_panels,
    save_figure,
    unit_curves,
)

EVENTS = ("first flash", "center exit")
PSTH_MS, RESIDUAL_MS = 10, 20
EXIT_MARGIN_S = 0.2  # residual from the first flash: bins this far before the exit
MIN_COVERAGE = 0.25  # a residual bin needs this fraction of the trials
RESIDUAL_WINDOWS = {  # (alignment, start s, stop s)
    "around the first flash": ("first flash", -0.1, 0.2),
    "hold in port": ("first flash", 0.2, 1.2),
    "before the exit": ("center exit", -0.2, 0.0),
    "after the exit": ("center exit", 0.0, 0.4),
}
CATEGORIES = ("first flash", "later flash in port", "flash after exit")
CHECK = "peak, 40 ms before each flash"  # the baseline until 2026-12-17
SAME = "peak, same trials"
OWN = "peak, model peak in its own window"
GAP_KEYS = (1, 2, 3, 4, 5, 6, 7, np.inf)  # 40-ms slots; 7 = 280 ms or more
SHORT, LONG = 2, 7  # 80 ms against 280 ms or more
LONG_GAP_SLOTS = 5  # 200 ms or more: the later flashes in one long-gap group
LONG_GAP = {
    "in port": "later flash in port, long gap",
    "after": "flash after exit, long gap",
}
CENTERS_MS = 1000 * CENTERS_S
SOURCES = (("observed", OBSERVED_COLOR), ("model", MODEL_COLOR))
# The y axis of the all-units panels of a (and of the high/low-rate panel,
# which shares it): the same in every model, so that the models can be put side
# by side; set to hold the curves of M0 to M3 (check M4 to M6 once they are fit).
FIRST_FLASH_ALL_Y_LIMITS = (0.3, 2.8)
ENTRY = "center entry"
ENTRY_SPAN = (-0.4, 1.0)  # s from the center entry, panel f
BEFORE_ENTRY_S = 0.3  # the window before the center entry
FIXATION_FROM_ENTRY_S = 0.2  # the fixation window: from here to the center exit
SIDES = {"left": -1, "right": 1}  # trials["response"]
CHOICE_WINDOW = {"after the exit": ("center exit", 0.0, 0.4)}


def block(values, width):
    """Sum 1-ms bins into `width`-ms bins along the last axis."""
    stop = values.shape[-1] // width * width
    return values[..., :stop].reshape(*values.shape[:-1], -1, width).sum(-1)


def flash_peaks(y, mu, rows, trial):
    """Return the observed and predicted traces (10-ms bins) and split-half peaks.

    Peaks, no baseline subtracted: observed, predicted in the window of the
    observed peak, predicted in its own window.
    """
    if len(rows) < MIN_FLASHES:
        return np.full((2, len(CENTERS_MS)), np.nan), np.full(3, np.nan)
    y, mu = (v[rows].reshape(len(rows), -1, 10).mean(-1) for v in (y, mu))
    peaks = [
        split_half_peak(v, trial, CENTERS_MS, source)
        for v, source in ((y, y), (mu, y), (mu, mu))
    ]
    return np.stack([y.mean(0), mu.mean(0)]), np.array(peaks)


def rebase(data) -> None:
    """Set every flash peak to its split-half peak minus the pre-stimulus level.

    The level is the mean from -40 to 0 ms of the first-flash trace of the
    unit (before the first flash of the trial), observed and model each its
    own. The peak minus the mean from -40 to 0 ms of the same flashes is kept
    as the check "40 ms before each flash". From the saved traces, so that
    `--replot` gives the same values.
    """
    for d in data:
        for u in d["units"]:
            level = u["trace", "first flash"][:, BASELINE].mean(-1)
            for key in [k[1] for k in u if isinstance(k, tuple) and k[0] == "trace"]:
                traces, peak = u["trace", key], u["split-half peak", key]
                u["peak", key] = peak[:2] - level
                u[OWN, key] = peak[[0, 2]] - level
                u[CHECK, key] = peak[:2] - traces[:, BASELINE].mean(-1)
                u[SAME, key] = window_peak(traces, CENTERS_MS, traces[0]) - level


def session(model: str, name: str) -> dict:
    """Return the values of each unit of one session."""
    root = OUT / model / name
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    centers = prepared["relative_centers"]
    step = centers[1] - centers[0]
    n_bins = len(centers)
    exit_s = trials["center_exit_s"].to_numpy(float) - prepared["alignments"]
    offsets = {
        "first flash": np.full(len(trials), int(round(-centers[0] / step))),
        "center exit": np.round((exit_s - centers[0]) / step).astype(int),
    }
    entry_s = trials["center_entry_s"].to_numpy(float) - prepared["alignments"]
    offsets[ENTRY] = np.round((entry_s - centers[0]) / step).astype(int)
    spans = {
        k: (int(round(a / step)), int(round(b / step)))
        for k, (a, b) in {**SPAN, ENTRY: ENTRY_SPAN}.items()
    }
    side = trials["response"].to_numpy()
    side_sets = {name: side == value for name, value in SIDES.items()}
    entry_windows = {  # trials x bins
        "before the entry": (centers[None, :] >= (entry_s - BEFORE_ENTRY_S)[:, None])
        & (centers[None, :] < entry_s[:, None]),
        "fixation": (centers[None, :] >= (entry_s + FIXATION_FROM_ENTRY_S)[:, None])
        & (centers[None, :] < exit_s[:, None]),
    }
    rate = trials["visual_stim_rate_hz"].to_numpy(float)
    trial_sets = {
        "all": np.ones(len(trials), bool),
        "low rate": rate < CATEGORY_BOUNDARY_HZ,
        "high rate": rate > CATEGORY_BOUNDARY_HZ,
    }
    in_port = centers[None, :] < (exit_s - EXIT_MARGIN_S)[:, None]

    def ends_in_port(rows):
        return centers[rows[:, -1] % n_bins] < exit_s[rows[:, 0] // n_bins]

    port, _ = flash_windows(prepared, trials)
    port = {k: np.asarray(v) for k, v in port.items()}
    port = {k: v[ends_in_port(v)] for k, v in port.items()}
    after, _ = flash_windows(prepared, trials, after_exit=True)
    windows = {
        "first flash": port.get(np.inf, np.empty((0, 160), int)),
        "later flash in port": np.concatenate(
            [v for k, v in port.items() if np.isfinite(k)]
        ),
        "flash after exit": np.concatenate(list(after.values())),
        **{k: port.get(k, np.empty((0, 160), int)) for k in GAP_KEYS},
        **{
            ("after", k): np.asarray(after.get(k, np.empty((0, 160), int)))
            for k in GAP_KEYS[:-1]
        },
    }
    empty = np.empty((0, 160), int)
    windows[LONG_GAP["in port"]] = np.concatenate(
        [empty, *(v for k, v in port.items() if LONG_GAP_SLOTS <= k < np.inf)]
    )
    windows[LONG_GAP["after"]] = np.concatenate(
        [empty, *(np.asarray(v) for k, v in after.items() if k >= LONG_GAP_SLOTS)]
    )
    excited = set(load_excited_units()[name])
    suppressed = set(load_suppressed_units().get(name, []))
    final = {
        int(r["unit_id"]): r
        for r in load_unit_records(root / "all_fit_me/checkpoints", "unit_*_final.json")
    }
    units = []
    for unit in unit_predictions(Path("."), name, root):
        y, mu, scored = unit["y"], unit["mu"], unit["scored"]
        scale = y[scored].mean()
        values = {
            "id": unit["unit_id"],
            "excited": unit["unit_id"] in excited,
            "suppressed": unit["unit_id"] in suppressed,
            "mean_rate_hz": scale / dmat.BINWIDTH_S,  # the scale of every value
        }
        record = final.get(unit["unit_id"], {})
        values["d2"] = record.get("cross_validated_deviance_explained", np.nan)
        values["bits"] = record.get("cross_validated_bits_per_spike", np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            for key in EVENTS:
                a, b = spans[key]
                for set_name, chosen in trial_sets.items():
                    weight = scored & chosen[:, None]
                    count = block(realign(weight, offsets[key], a, b), PSTH_MS)
                    values[key, set_name] = np.stack(
                        [
                            block(realign(v * weight, offsets[key], a, b), PSTH_MS)
                            for v in (y, mu)
                        ]
                    ) / (count * scale)
                weight = scored & in_port if key == "first flash" else scored
                count = block(realign(weight, offsets[key], a, b), RESIDUAL_MS)
                residual = block(
                    realign((y - mu) * weight, offsets[key], a, b), RESIDUAL_MS
                ) / (count * scale)
                residual[count < MIN_COVERAGE * RESIDUAL_MS * len(trials)] = np.nan
                values[key, "residual"] = residual
            # f, g: PSTHs with the coverage rule of e.
            for key, set_name, chosen in [
                (ENTRY, "all", trial_sets["all"]),
                *[("center exit", s, side_sets[s]) for s in SIDES],
            ]:
                a, b = spans[key]
                weight = scored & chosen[:, None]
                count = block(realign(weight, offsets[key], a, b), PSTH_MS)
                curve = np.stack(
                    [
                        block(realign(v * weight, offsets[key], a, b), PSTH_MS)
                        for v in (y, mu)
                    ]
                ) / (count * scale)
                curve[:, count < MIN_COVERAGE * PSTH_MS * chosen.sum()] = np.nan
                values[key, set_name] = curve
            a, b = spans["center exit"]
            for s, chosen in side_sets.items():
                weight = scored & chosen[:, None]
                count = block(
                    realign(weight, offsets["center exit"], a, b), RESIDUAL_MS
                )
                residual = block(
                    realign((y - mu) * weight, offsets["center exit"], a, b),
                    RESIDUAL_MS,
                ) / (count * scale)
                residual[count < MIN_COVERAGE * RESIDUAL_MS * chosen.sum()] = np.nan
                values["center exit", f"residual {s}"] = residual
            for window, inside in entry_windows.items():
                weight = scored & inside
                values["entry window", window] = np.asarray(
                    [(v * weight).sum() for v in (y, mu)]
                ) / (weight.sum() * scale)
        flat_y, flat_mu = y.ravel() / scale, mu.ravel() / scale
        flat_scored = scored.ravel()
        for key, rows in windows.items():
            rows = rows[flat_scored[rows].all(1)]
            values["trace", key], values["split-half peak", key] = flash_peaks(
                flat_y, flat_mu, rows, rows[:, 0] // n_bins
            )
        units.append(values)
    return {
        "subject": name.split("_")[0],
        "units": units,
        "trials": len(trials),
        "fixation_s": exit_s - entry_s,  # center entry to center exit, each trial
        "side_trials": {s: int(chosen.sum()) for s, chosen in side_sets.items()},
        "flashes": {
            " ".join(map(str, k)) if isinstance(k, tuple) else str(k): len(v)
            for k, v in windows.items()
        },
        "times": {
            key: {
                width: block(np.arange(*spans[key]) * step, width) / width
                for width in (PSTH_MS, RESIDUAL_MS)
            }
            for key in (*EVENTS, ENTRY)
        },
    }


def by_mouse(data, value, excited=False):
    """Return a list (one array per mouse) of `value(unit)` over the units."""
    return [
        np.asarray(
            [value(u) for u in d["units"] if u["excited"] or not excited], dtype=float
        )
        for d in data
    ]


def pooled(groups) -> dict:
    """The hierarchical median of finite values, with the units of each mouse."""
    groups = [g[np.isfinite(g)] for g in groups]
    groups = [g for g in groups if len(g)]
    return {**hierarchical_interval(groups), "units": [len(g) for g in groups]}


def paired(data, value, excited=True) -> dict:
    """Observed, predicted and observed minus predicted of `value(unit)` = (obs, pred)."""
    both = [g.reshape(len(g), 2) for g in by_mouse(data, value, excited=excited)]
    return {
        "observed": pooled([g[:, 0] for g in both]),
        "predicted": pooled([g[:, 1] for g in both]),
        "observed_minus_predicted": pooled([g[:, 0] - g[:, 1] for g in both]),
    }


def residual_report(data, windows=RESIDUAL_WINDOWS, name="residual") -> dict:
    """One mean residual per unit in each fixed window, pooled over the mice."""
    out = {}
    for window, (key, start, stop) in windows.items():
        time = data[0]["times"][key][RESIDUAL_MS]
        inside = (time >= start) & (time < stop)
        groups = by_mouse(data, lambda u: np.nanmean(u[key, name][inside]))
        stats = pooled(groups)
        values = np.concatenate(groups)
        values = values[np.isfinite(values)]
        curve = np.nanmean(
            np.vstack([u[key, name] for d in data for u in d["units"]]), 0
        )[inside]
        at = int(np.nanargmax(np.abs(curve)))
        out[window] = {
            **stats,
            "fraction_of_units_with_its_sign": float(
                np.mean(np.sign(values) == np.sign(stats["median"]))
            ),
            "largest_mean_residual": float(curve[at]),
            "at_s": float(time[inside][at]),
            "fraction_of_units_with_its_sign_there": float(
                np.mean(
                    [
                        np.sign(u[key, name][inside][at]) == np.sign(curve[at])
                        for d in data
                        for u in d["units"]
                        if np.isfinite(u[key, name][inside][at])
                    ]
                )
            ),
        }
    return out


def report(model: str, data) -> dict:
    def counts(excited=False):
        return ", ".join(
            f"{d['subject']} {sum(u['excited'] or not excited for u in d['units'])}"
            for d in data
        )

    out = {
        "model": model,
        "units": counts(),
        "flash_excited_units": counts(excited=True),
        "sessions": {
            d["subject"]: {
                "trials": d["trials"],
                "flash_windows": d["flashes"],
                "median_held_out_d2": float(
                    np.nanmedian([u["d2"] for u in d["units"]])
                ),
                "median_held_out_bits_per_spike": float(
                    np.nanmedian([u["bits"] for u in d["units"]])
                ),
            }
            for d in data
        },
        "flash_peak": {
            key: paired(data, lambda u, key=key: u["peak", key]) for key in CATEGORIES
        },
        **{
            f"flash_{check}": {
                key: paired(data, lambda u, k=key, c=check: u[c, k])
                for key in CATEGORIES
            }
            for check in (CHECK, SAME, OWN)
        },
        "gap_peak": {
            f"{40 * k:.0f} ms" if np.isfinite(k) else "first flash": paired(
                data, lambda u, k=k: u["peak", k]
            )
            for k in GAP_KEYS
        },
        "adaptation": {
            f"{40 * short} ms minus 280 ms or more": paired(
                data, lambda u, s=short: u["peak", s] - u["peak", LONG]
            )
            for short in (SHORT, 1)
        },
        "gap_peak_after_exit": {
            f"{40 * k:.0f} ms": paired(data, lambda u, k=k: u["peak", ("after", k)])
            for k in GAP_KEYS[:-1]
        },
        "adaptation_after_exit": {
            f"{40 * short} ms minus 280 ms or more": paired(
                data,
                lambda u, s=short: u["peak", ("after", s)] - u["peak", ("after", LONG)],
            )
            for short in (SHORT, 1)
        },
        "residual": residual_report(data),
        "fixation_suppression": {
            "before the entry": f"{BEFORE_ENTRY_S} s before the center entry",
            "fixation": f"{FIXATION_FROM_ENTRY_S} s after the center entry to the "
            "center exit",
            **{
                group: {
                    **{
                        window: paired(
                            data,
                            lambda u, w=window: u["entry window", w],
                            excited=excited,
                        )
                        for window in ("before the entry", "fixation")
                    },
                    "fixation minus before the entry": paired(
                        data,
                        lambda u: (
                            u["entry window", "fixation"]
                            - u["entry window", "before the entry"]
                        ),
                        excited=excited,
                    ),
                }
                for group, excited in (
                    ("all units", False),
                    ("flash-excited units", True),
                )
            },
        },
        "choice": {
            s: {
                "trials": {d["subject"]: d["side_trials"][s] for d in data},
                "residual": residual_report(data, CHOICE_WINDOW, f"residual {s}"),
            }
            for s in SIDES
        },
    }
    return out


def plot(model: str, data, stats: dict) -> plt.Figure:
    n_mice = len(data)

    def label(excited=False):
        n = sum(u["excited"] or not excited for d in data for u in d["units"])
        return f"{n} units, {n_mice} mice"

    def curves(axis, x, key, set_name, excited=False):
        for index, (_, color) in enumerate(SOURCES):
            unit_curves(
                axis,
                x,
                by_mouse(data, lambda u: u[key, set_name][index], excited),
                color,
            )

    def width(axis, name):
        """Return the width of the text `name` in the x units of `axis`."""
        pixels = figure.canvas.get_renderer().get_text_width_height_descent(
            name, FontProperties(), ismath=False
        )[0]
        return pixels * np.ptp(axis.get_xlim()) / axis.bbox.width

    def direct_label(axis, index, left, below):
        """Write the name of `SOURCES[index]` from x `left`, in its color, just
        under (or over) its SEM band across the width of the text."""
        name, color = SOURCES[index]
        x = axis.lines[index].get_xdata()
        band = axis.collections[index].get_paths()[0].vertices
        step = x[1] - x[0]
        y = band[
            (band[:, 0] >= left - step)
            & (band[:, 0] <= left + width(axis, name) + step),
            1,
        ]
        axis.annotate(
            name,
            (left, y.min() if below else y.max()),
            xytext=(0, -3 if below else 3),
            textcoords="offset points",
            va="top" if below else "bottom",
            color=color,
        )

    with plt.rc_context(FIGURE_STYLE):
        figure = plt.figure(figsize=(10, 18.7))
        grid = figure.add_gridspec(
            6, 12, left=0.07, right=0.98, top=0.96, bottom=0.04, hspace=0.45, wspace=1.6
        )
        rows = [
            [figure.add_subplot(grid[r, 4 * i : 4 * i + 4]) for i in range(3)]
            for r in range(2)
        ] + [
            [figure.add_subplot(grid[2, 3 * i : 3 * i + 3]) for i in range(4)],
            [
                figure.add_subplot(grid[3, a:b])
                for a, b in ((0, 4), (4, 6), (6, 9), (9, 12))
            ],
            [figure.add_subplot(grid[4, 3 * i : 3 * i + 3]) for i in range(4)],
            [figure.add_subplot(grid[5, a:b]) for a, b in ((0, 4), (4, 6))],
        ]
        # a, b: PSTHs.
        for axes, key in zip(rows[:2], EVENTS, strict=True):
            x = data[0]["times"][key][PSTH_MS]
            curves(axes[0], x, key, "all")
            axes[0].set_title(f"all units ({label()})", fontsize=8)
            curves(axes[1], x, key, "all", excited=True)
            axes[1].set_title(f"flash-excited units ({label(True)})", fontsize=8)
            for set_name, style in (("high rate", "-"), ("low rate", "--")):
                curves(axes[2], x, key, set_name)
                for line in axes[2].lines[-2:]:
                    line.set_linestyle(style)
                    line.set_linewidth(1.4)
            axes[2].sharey(axes[0])
            if key == EVENTS[0]:
                axes[0].set_ylim(FIRST_FLASH_ALL_Y_LIMITS)
            axes[2].set_title(
                "all units: high flash rate (solid), low flash rate (dashed)",
                fontsize=8,
            )
            for axis in axes:
                axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
                axis.set_xlabel(f"time from {key} (s)")
            axes[0].set_ylabel("firing rate (÷ mean)")
        # Direct labels where the model is farthest above the observed curve
        # in the hold (after the flash response) and before the exit: observed
        # under, model over.
        for axis, start, stop in (
            (rows[0][0], 0.2, np.inf),
            (rows[1][0], -np.inf, -0.02),
        ):
            half = width(axis, "observed") / 2
            x, observed = axis.lines[0].get_data()
            model = axis.lines[1].get_ydata()
            centers = x[(x - half >= max(start, x[0])) & (x + half <= min(stop, x[-1]))]
            gap = [np.nanmean((model - observed)[abs(x - t) <= half]) for t in centers]
            t = centers[np.nanargmax(gap)]
            for index, (name, _) in enumerate(SOURCES):
                direct_label(axis, index, t - width(axis, name) / 2, below=index == 0)
        # c: flash response by category.
        for axis, key in zip(rows[2][:3], CATEGORIES, strict=True):
            curves(axis, CENTERS_MS, "trace", key, excited=True)
            axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
            axis.set_title(key, fontsize=8)
            axis.set_xlabel("time from flash (ms)")
        rows[2][0].set_ylabel("firing rate (÷ mean)\n(flash-excited units)")
        for axis in rows[2][1:3]:
            axis.sharey(rows[2][0])
        # The model is the upper curve before the flash, the observed the lower
        # at the end of the window.
        axis = rows[2][0]
        direct_label(axis, 1, CENTERS_MS[0], below=False)
        direct_label(axis, 0, CENTERS_MS[-1] - width(axis, "observed"), below=True)
        axis = rows[2][3]
        for i, key in enumerate(CATEGORIES):
            entry = stats["flash_peak"][key]
            for j, ((name, color), which) in enumerate(
                zip(SOURCES, ("observed", "predicted"), strict=True)
            ):
                x = 3 * i + j
                values = np.concatenate(
                    by_mouse(data, lambda u: u["peak", key][j], excited=True)
                )
                axis.scatter(
                    x + np.random.default_rng(i).uniform(-0.2, 0.2, len(values)),
                    values,
                    s=7,
                    color=color,
                    alpha=0.4,
                    lw=0,
                )
                median, (low, high) = (
                    entry[which]["median"],
                    entry[which]["interval_95"],
                )
                axis.errorbar(
                    x,
                    median,
                    yerr=[[median - low], [high - median]],
                    fmt="o",
                    ms=5,
                    color=color,
                    mfc="white",
                    capsize=2,
                    zorder=4,
                )
        axis.set_xticks([0.5, 3.5, 6.5], ["first", "later\nin port", "after\nexit"])
        axis.axhline(0, color=REFERENCE_COLOR, lw=0.6)
        axis.set_ylabel("flash peak minus\npre-stimulus (÷ mean)")

        # d, h: Anne's test, the peak by the gap from the flash before.
        def gap_panels(axes, keys, key, ticks, entry, where):
            axis = axes[0]
            gaps = np.arange(len(keys))
            first = ~np.isfinite(np.asarray(keys, float))
            for j, (name, color) in enumerate(SOURCES):
                groups = by_mouse(
                    data, lambda u: [u["peak", key(k)][j] for k in keys], excited=True
                )
                values = np.concatenate(groups)
                mean = np.nanmean(values, 0)
                sem = np.nanstd(values, 0, ddof=1) / np.sqrt(np.isfinite(values).sum(0))
                axis.errorbar(
                    gaps[~first],
                    mean[~first],
                    yerr=sem[~first],
                    color=color,
                    marker="o",
                    ms=4,
                    capsize=2,
                    lw=1.4,
                )
                if first.any():
                    axis.errorbar(
                        gaps[first],
                        mean[first],
                        yerr=sem[first],
                        color=color,
                        marker="s",
                        ms=4,
                        capsize=2,
                        mfc="white",
                    )
                # White face: one mouse or more has no value in this group.
                partial = ~first & ~np.all([np.isfinite(g).any(0) for g in groups], 0)
                axis.plot(
                    gaps[partial],
                    mean[partial],
                    "o",
                    ms=4,
                    color=color,
                    mfc="white",
                    zorder=3,
                )
            axis.set_xticks(gaps, ticks)
            axis.set_xlim(-0.5, len(gaps) - 0.5)
            axis.set_xlabel("gap from the flash before (ms)")
            axis.set_ylabel(f"flash peak {where}\nminus pre-stimulus (÷ mean)")
            axis.set_title(f"flash-excited units ({label(True)})", fontsize=8)
            axis = axes[1]
            for j, ((name, color), which) in enumerate(
                zip(SOURCES, ("observed", "predicted"), strict=True)
            ):
                values = np.concatenate(
                    by_mouse(
                        data,
                        lambda u: u["peak", key(SHORT)][j] - u["peak", key(LONG)][j],
                        excited=True,
                    )
                )
                axis.scatter(
                    j + np.random.default_rng(j).uniform(-0.2, 0.2, len(values)),
                    values,
                    s=7,
                    color=color,
                    alpha=0.4,
                    lw=0,
                )
                median, (low, high) = (
                    entry[which]["median"],
                    entry[which]["interval_95"],
                )
                axis.errorbar(
                    j,
                    median,
                    yerr=[[median - low], [high - median]],
                    fmt="o",
                    ms=5,
                    color=color,
                    mfc="white",
                    capsize=2,
                    zorder=4,
                )
            axis.set_xticks([0, 1], [name for name, _ in SOURCES])
            axis.set_xlim(-0.6, 1.6)
            axis.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
            axis.set_ylabel(f"peak, {40 * SHORT} ms minus ≥280 ms gap")

        ticks = ["40", "80", "120", "160", "200", "240", "≥280", "first\nflash"]
        short_long = f"{40 * SHORT} ms minus 280 ms or more"
        gap_panels(
            rows[3][:2],
            GAP_KEYS,
            lambda k: k,
            ticks,
            stats["adaptation"][short_long],
            "in port",
        )
        gap_panels(
            rows[5],
            GAP_KEYS[:-1],
            lambda k: ("after", k),
            ticks[:-1],
            stats["adaptation_after_exit"][short_long],
            "after the exit",
        )
        # e: residual in time.
        for axis, key in zip(rows[3][2:], EVENTS, strict=True):
            x = data[0]["times"][key][RESIDUAL_MS]
            unit_curves(axis, x, by_mouse(data, lambda u: u[key, "residual"]), "0.3")
            axis.axhline(0, color=REFERENCE_COLOR, lw=0.6)
            axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
            axis.set_xlabel(f"time from {key} (s)")
        rows[3][2].set_ylabel("residual: observed − predicted")
        rows[3][3].sharey(rows[3][2])
        rows[3][2].set_title("all units, in port", fontsize=8)
        rows[3][3].set_title("all units", fontsize=8)
        # f: the center entry; g: the center exit by the choice.
        x = data[0]["times"][ENTRY][PSTH_MS]
        low, leave, high = np.percentile(
            np.concatenate([d["fixation_s"] for d in data]), [5, 50, 95]
        )
        for axis, excited, title in (
            (rows[4][0], False, f"all units ({label()})"),
            (rows[4][1], True, f"flash-excited ({label(True).split(',')[0]})"),
        ):
            curves(axis, x, ENTRY, "all", excited)
            axis.axvspan(low, high, color=REFERENCE_COLOR, alpha=0.15, lw=0, zorder=0)
            axis.axvline(leave, color=REFERENCE_COLOR, ls="--", lw=0.8)
            axis.set_title(title, fontsize=8)
            axis.set_xlabel(f"time from {ENTRY} (s)")
        rows[4][0].set_ylabel("firing rate (÷ mean)")
        rows[4][0].text(
            leave + 0.02,
            0.98,
            "center exit",
            color=REFERENCE_COLOR,
            fontsize=6,
            va="top",
            rotation=90,
            transform=rows[4][0].get_xaxis_transform(),
        )
        x = data[0]["times"]["center exit"][PSTH_MS]
        for axis, side in zip(rows[4][2:], SIDES, strict=True):
            curves(axis, x, "center exit", side)
            trials = sum(d["side_trials"][side] for d in data)
            axis.set_title(f"all units, {side} choices ({trials} trials)", fontsize=8)
            axis.set_xlabel("time from center exit (s)")
        rows[4][2].set_ylabel("firing rate (÷ mean)")
        rows[4][3].sharey(rows[4][2])
        for axis in rows[4]:
            axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
        label_panels(
            [
                rows[0][0],
                rows[1][0],
                rows[2][0],
                rows[3][0],
                rows[3][2],
                rows[4][0],
                rows[4][2],
                rows[5][0],
            ],
            x=-0.3,
            y=1.08,
        )
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sessions", nargs="+", default=SESSIONS)
    parser.add_argument("--png", type=Path, help="also save a PNG here, to look at")
    parser.add_argument(
        "--replot", action="store_true", help="draw from the saved unit values"
    )
    args = parser.parse_args()
    model = dmat.MODEL
    if model is None:
        raise SystemExit("Set THESIS_GLM_MODEL to a model of models.MODELS.")
    cache = OUT / model / "checks_units.pkl"
    if args.replot:
        data = pickle.loads(cache.read_bytes())
    else:
        data = [session(model, name) for name in args.sessions]
        cache.write_bytes(pickle.dumps(data))
    rebase(data)
    stats = report(model, data)
    output = OUT / model / "checks.json"
    output.write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    figure = plot(model, data, stats)
    if args.png:
        args.png.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.png, dpi=150, bbox_inches="tight")
    print(save_figure(figure, OUT / model / "checks"))
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
