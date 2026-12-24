"""Do the timing errors of the model after long gaps come from the flash-kernel spacing?

PLAN, written on 2026-12-23 before any result with 15 bumps. The errors of the
saved fits with 8 bumps were known, for each mouse; they are given below.

Question: after a gap of 280 ms or more, the model with the gap term peaks too
late in-port (observed: the bin at 35 ms, model: the bin at 45 ms) and rises
too early post-exit (10 to 20 ms after the flash: observed 0.27, model 0.67 of
the mean rate). The flash kernels are 8 raised cosines over 150 ms, with their
peaks at 0, 21, 43, 64 ... ms. A sum of evenly spaced raised cosines can have
its peak only at the peak of a cosine, so no kernel can peak at 35 ms, and the
cosine at 21 ms is already at half height at 11 ms. Hypothesis: this spacing
makes both errors.

Comparison: 8 against 15 raised cosines over the same 150 ms (10.7 ms apart),
in every flash kernel. All other things are equal: sessions, units, trials,
folds, penalty grid and its choice for each unit and fold, 1 ms bins, and all
other terms.

- A decides the question: the model with the gap term. The gap term is a second
  flash kernel for each period (in-port, post-exit), and each flash is scaled by
  min(gap, 300 ms) / 300 ms, centered on its mean over the flashes that are not
  the first of a trial (one mean for both periods; a first flash has 0).
- B is descriptive: the model without the gap term (`M5` against `M5_FLASH15`).
  It has no early excess with 8 bumps, and its in-port trace does not rise above
  the baseline, so its peak times mean little. B says if the main model has the
  same limit.
- A free first look: `M5_500_LOG16`, a saved fit with closer bumps early after
  the flash. It has no gap term and a kernel of 500 ms, so it is only a hint.

Units: quality criterion 1 and stability set 0, no filter by response, the
exclusions of `fit.py`; the traces use the units with a mean rate of 2 spikes/s
or more (438 units). Sessions: `SESSIONS`. Trials, alignment to the first flash,
folds and penalties: `fit.py`.

Traces: held-out predictions, each trial from the fold that did not fit it.
Flash groups: gaps of 40, 80, 120, 160 and 280 ms or more, 15 flashes or more in
a group, windows of -40 to 120 ms inside the modeled bins; an in-port window
ends before the center exit. Firing ÷ the mean rate of the unit. Baseline: each
unit's mean from -40 to 0 ms before the first flash of the trial, one baseline
for all conditions; each series (observed, model) minus its own. No smoothing.
Sampling unit: the mouse (mean of the units of each mouse, then mean ± SEM of 4
mice, 95% t interval).

Main measures, for gaps of 280 ms or more, 10 ms bins, on the mean trace of each
mouse (error = model minus observed):

1. in-port: the time of the largest bin from 0 to 120 ms. Errors with 8 bumps:
   GRB006 +30, GRB061 +10, GRB064 -10, GRB068 +10 ms. The signs differ, so
   the size of the error (its absolute value) is compared. The observed peak of
   GRB006 is below the baseline (-0.06), so its time is weak; it stays in.
2. post-exit: the mean from 10 to 20 ms. Errors with 8 bumps: +0.14, +0.58,
   +0.63, +0.27.

Rule, for each error apart: "explained by the spacing" if the mean size of the
error over the mice is at least halved AND the error is smaller in at least 3 of
the 4 mice. "Partly explained" if only one of the two holds. "Not explained" if
none holds. Named check of 1: the same with 5 ms bins, reported in all cases.
The signed errors and the peak of the mean trace of the 4 mice are reported too.

Secondary: growth of the response from gaps of 80 to 280 ms or more in the
shared windows (`peaks.shared_window`); peak height (`peaks.window_peak`, each
series at its own peak); root mean square trace error from 0 to 120 ms; held-out
bits per spike and D² of all fitted units, 15 minus 8 bumps, median with the
hierarchical bootstrap (mice, then units). More bumps can overfit: a lower
held-out score is reported as such.

Control, before the real fits: simulated spikes with a known response, the real
flash times of GRB006 20240821 and the real spike counts of `SIMULATED_UNITS` of
its units (2 spikes/s or more, evenly spaced in the order of the rate). Poisson
spikes in 1 ms bins, no spike history, log rate = constant + the sum over the
flashes of gain × kernel, with gain = min(gap, 300 ms) / 300 ms (1 for a first
flash). In-port kernel: a Gaussian with its peak at 35 ms, SD 6 ms, height 0.5.
Post-exit kernel: 0 until 20 ms, then a step to 0.8 and a half cosine down to 0
at 50 ms. The gain has the form of the gap term, so only the kernel shape is
not in the model. Same folds, penalties and measures (sampling unit there: the
simulated unit). If 8 bumps do not make the errors in the simulation, the
hypothesis is weak. Limit: a real prediction also uses the recorded past spikes,
and this simulation has no history effect.

No other number of bumps, window or penalty is tried.

AMENDMENT, 2026-12-23, after the planned simulation with 8 bumps and before any
result with 15 bumps was seen. In the planned simulation the flashes are the
only signal, so the held-out D² is about 0 and the folds choose a penalty 100 to
1000 times stronger than for the real units. That flattens every kernel (post-exit
peak 0.12, simulated spikes 0.84), so that simulation cannot test the spacing.
It is kept and reported. A second simulation ("other terms") changes one thing:
the simulated unit also has the task and spike-history terms of its saved fit
with 8 bumps (mean over the folds), so that the one penalty of the unit is chosen
under real conditions. Kernels, heights, units and measures are those of the plan.
Its spikes depend on its own past spikes, so it also covers the history limit
above. The figure shows this second simulation.

SECOND AMENDMENT, 2026-12-23, after all results and a review of them. No new fit.

- The plan compares absolute errors, and that gave "explained" in-port. This
  result is weak: the mean absolute error is exactly on the limit (halved), and
  one mouse and one 10 ms bin decide. In a resampling of the flashes by the
  reviewer (not in this module), both parts of the rule held in 31% of 5000
  resamples (post-exit: 93%). The rule is now also applied to the signed mean
  error, and the result is "unclear" if the two differ, as they do in-port.
- Post-exit, the mean from 10 to 20 ms does not show if an error only moves to a
  later time. The bins from 20 to 50 ms are added, with the mean absolute error
  and the net error (signed mean) of the four bins from 10 to 50 ms. The
  post-exit timing error counts as explained only if that mean absolute error is
  halved too. The error at 30 to 40 ms is also given for each gap.
- 15 bumps are closer and also narrower, so the comparison is one of kernel
  resolution; it does not separate spacing and width.

Run (on Hodgkin, in a folder apart from the saved results). DATA is the checkout
with the saved windows, video features and unit cache. SAVED has the saved fits
with 8 bumps and the gap term. `THESIS_GLM_MODEL` sets the number of bumps. Give
each command with a SESSION for each session of `SESSIONS`; `report` reads the
names below OUT as they are here.

    run() { THESIS_GLM_MODEL=$1 python -m \\
        thesis.ephys.analyses.glm.flash_bump_spacing "${@:2}"; }

    run M5 check --session SESSION --data DATA --output OUT/check/gap_8 --gap-term --saved SAVED
    run M5 simulate --data DATA --output OUT/simulation_8 --gap-term
    run M5_FLASH15 simulate --data DATA --output OUT/simulation_15 --gap-term
    run M5 simulate --data DATA --output OUT/simulation_terms_8 --gap-term --saved SAVED
    run M5_FLASH15 simulate --data DATA --output OUT/simulation_terms_15 --gap-term --saved SAVED
    run M5_FLASH15 fit --session SESSION --data DATA --output OUT/gap_15 --gap-term
    run M5_FLASH15 fit --session SESSION --data DATA --output OUT/no_gap_15
    run M5_FLASH15 predict --session SESSION --data DATA --fits OUT/gap_15 --output OUT/traces/gap_15_SESSION.npz
    run M5_FLASH15 predict --session SESSION --data DATA --fits OUT/no_gap_15 --output OUT/traces/no_gap_15_SESSION.npz
    run M5 predict --session SESSION --data DATA --fits SAVED --output OUT/traces/gap_8_SESSION.npz
    run M5 predict --session SESSION --data DATA --fits DATA/results/glm/models/M5 --output OUT/traces/no_gap_8_SESSION.npz
    run M5 predict --session SESSION --data DATA --fits DATA/results/glm/models/M5_500_LOG16 --output OUT/traces/log_16_SESSION.npz
    run M5 report --output OUT
"""

from __future__ import annotations

import argparse
import json
import os
import resource
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat, fit, flash_recovery
from thesis.ephys.analyses.glm.conditional_dispersion import unit_predictions
from thesis.ephys.analyses.glm.peaks import LAGS_MS, shared_window, window_peak
from thesis.plotting import (
    MODEL_COLOR,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    hierarchical_interval,
    mouse_effects,
)

LIMIT_S = 0.3  # the gain of the gap term is full from this gap on
MIN_FLASHES = 15
MIN_RATE_HZ = 2
GAPS = (1, 2, 3, 4, 7)  # 40 ms slots; 7 = 280 ms or more
FIRST = len(GAPS)  # the place of the first flash of a trial in the traces
SIMULATED_SESSION = "GRB006_20240821_121447"
SIMULATED_UNITS = 24
SIMULATION_SEED = 20261223
HISTORY_MS = 110  # the history basis ends at 100 ms
MAX_PER_BIN = 0.5  # a limit against runaway of the simulated history
CALIBRATIONS = 14  # draws of the bisection for the constant; the closest is used
SAVED_TOLERANCE = 1e-6
WINDOWS, VIDEO = "stimulus_windows_me.npz", "video_me_features.npz"
DESIGN = "common_design_me.npy"


# --- design and fit -----------------------------------------------------------


def raw_gain(gaps_s: np.ndarray) -> np.ndarray:
    return np.minimum(gaps_s, LIMIT_S) / LIMIT_S


def write_design(name: str, root: Path, data: Path, gap_term: bool) -> None:
    """Save the design of the model of `THESIS_GLM_MODEL`, with the gap term or not."""
    root.mkdir(parents=True, exist_ok=True)
    for file in (WINDOWS, VIDEO):
        if not (root / file).exists():
            (root / file).symlink_to((data / "results/glm" / name / file).resolve())
    dmat.prepare_common_design(root / WINDOWS, root / VIDEO, root / DESIGN)
    if not gap_term:
        return
    base = np.load(root / DESIGN)
    path = (root / DESIGN).with_suffix(".json")
    old = json.loads(path.read_text())["column_names"]
    prepared = dmat._load_windows(root / WINDOWS)
    trials = dmat._load_selected_trials(prepared)
    flashes, gaps = dmat.flash_events(trials), dmat.flash_gaps(trials)
    later = np.isfinite(gaps)
    value = np.where(later, raw_gain(gaps) - raw_gain(gaps[later]).mean(), 0.0)
    after = dmat.flash_after_exit(trials).astype(bool)
    basis = dmat.task_temporal_bases(defer=True)[dmat.FLASH_POST_EXIT]
    design = dmat.DesignMatrix(
        prepared["alignments"], dmat.PRE_S, dmat.POST_S, dmat.BINWIDTH_S
    )
    terms = {"gap_in_port": ~after, "gap_post_exit": after}
    for term, mask in terms.items():
        design.add_regressor(
            dmat.EventRegressor(
                term,
                flashes,
                event_values=np.where(mask, value, 0.0),
                basis_objects=[basis],
                tags=["sensory"],
            )
        )
    design.build_matrix()
    train, _, _ = dmat._split_masks(prepared["split"], dmat._valid_bin_mask(prepared))
    scaled, _, _ = dmat.training_zscore(np.array(design.X, dtype=float), train)
    names = [f"{t}_basis_{i + 1:02d}" for t in terms for i in range(dmat.FLASH_BASES)]
    if scaled.shape[1] != len(names):
        raise ValueError("Unexpected number of gap-term columns.")
    at = sum(c.startswith("flash_") for c in old)
    values = np.hstack([base[:, :at], scaled.astype(np.float32), base[:, at:]])
    np.save(root / DESIGN, values)
    columns = [*old[:at], *names, *old[at:]]
    metadata = {
        "model": f"{dmat.MODEL} + gap term",
        "base_columns": len(columns),
        "column_names": columns,
    }
    path.write_text(json.dumps(metadata))


def crossvalidate(root: Path, workers: int, units: list[dict] | None = None) -> None:
    """Run the folds of `fit.py`; `units` replaces the units of the session."""
    prepared = dmat._load_windows(root / WINDOWS)
    units = fit.analysis_units(prepared, "all") if units is None else units
    # The workers of `fit.py` set nice 10. A Slurm job on Hodgkin must not.
    with (
        patch.object(fit, "analysis_units", lambda *_: units),
        patch.object(os, "setpriority"),
    ):
        fit.crossvalidate(
            root / WINDOWS, root / DESIGN, "all", root / "all_fit_me", 0, workers
        )


def folds(root: Path) -> dict[int, dict]:
    records = fit.load_unit_records(root / "all_fit_me/checkpoints", "*_folds.json")
    return {int(r["unit_id"]): r for r in records}


def check(name: str, root: Path, data: Path, saved: Path, args) -> None:
    """Repeat the design and the folds of three units of a saved fit."""
    write_design(name, root, data, args.gap_term)
    here, then = (np.load(p / DESIGN, mmap_mode="r") for p in (root, saved))
    error = max(float(np.abs(a - b).max()) for a, b in zip(here.T, then.T, strict=True))
    print(f"{name}: shape {here.shape}, largest design difference {error:.2g}")
    if error > SAVED_TOLERANCE:
        raise ValueError("The design differs from the saved design.")
    old = folds(saved)
    ids = sorted(old)[:: max(1, len(old) // 3)][:3]
    prepared = dmat._load_windows(root / WINDOWS)
    units = [u for u in fit.analysis_units(prepared, "all") if u["unit_id"] in ids]
    crossvalidate(root, args.workers, units)
    for unit, record in folds(root).items():
        pairs = list(zip(record["folds"], old[unit]["folds"], strict=True))
        error = max(
            np.abs(np.subtract(a["coefficients"], b["coefficients"])).max()
            for a, b in pairs
        )
        print(f"{name} unit {unit}: largest coefficient difference {error:.2g}")
        if error > SAVED_TOLERANCE:
            raise ValueError("The repeated fit differs from the saved fit.")


# --- simulation ---------------------------------------------------------------


def true_kernels(lag_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the in-port and the post-exit kernel of the simulation (log rate)."""
    in_port = 0.5 * np.exp(-0.5 * ((lag_ms - 35) / 6) ** 2) * (lag_ms >= 0)
    fall = 0.4 * (1 + np.cos(np.pi * (lag_ms - 20) / 30))
    return in_port, np.where((lag_ms >= 20) & (lag_ms < 50), fall, 0.0)


def other_terms(prepared: dict, unit: dict, saved: Path, valid: np.ndarray):
    """Return the log rate of the terms that are not flashes, and the history filter.

    From the saved folds of the unit (mean over the folds). The filter is the
    change of the log rate at 1, 2, ... ms after a spike. The history columns
    are scaled over all valid bins, not over those of each fold.
    """
    names = json.loads((saved / DESIGN).with_suffix(".json").read_text())[
        "column_names"
    ]
    weights = np.mean(
        [f["coefficients"] for f in folds(saved)[unit["unit_id"]]["folds"]], 0
    )
    # Older saved fits name the columns of the gap term `gain_`.
    flash = ("flash_", "gap_", "gain_")
    keep = [i for i, n in enumerate(names) if not n.startswith(flash)]
    design = np.load(saved / DESIGN, mmap_mode="r")
    drive = design[:, keep] @ weights[keep]
    history = dmat.build_unit_history(prepared["alignments"], unit["spike_times"])
    _, _, scale = dmat.training_zscore(history, valid)
    # The columns of one spike in the first bin of the first trial.
    spike = prepared["alignments"][0] + prepared["relative_centers"][:1]
    one = dmat.build_unit_history(prepared["alignments"], spike)
    bins = len(prepared["relative_centers"])
    return drive, (one[1:bins] @ (weights[len(names) :] / scale))[:HISTORY_MS]


def spikes_with_history(log_rate, history, rng) -> np.ndarray:
    """Draw Poisson counts (trial, bin) with a log-rate filter on past spikes."""
    drive = np.pad(log_rate, ((0, 0), (0, len(history))))
    counts = np.zeros(log_rate.shape, dtype=int)
    for t in range(log_rate.shape[1]):
        counts[:, t] = rng.poisson(np.minimum(np.exp(drive[:, t]), MAX_PER_BIN))
        for row in np.flatnonzero(counts[:, t]):
            drive[row, t + 1 : t + 1 + len(history)] += counts[row, t] * history
    return counts


def simulated_units(prepared: dict, saved: Path | None) -> list[dict]:
    """Return units with real spike counts and a known flash response.

    With `saved`, also with the other terms of the saved fits (the amendment).
    """
    trials = dmat._load_selected_trials(prepared)
    shape = (len(trials), len(prepared["relative_centers"]))
    valid = dmat._valid_bin_mask(prepared)
    times = prepared["alignments"][:, None] + prepared["relative_centers"]
    flashes, after = dmat.flash_events(trials), dmat.flash_after_exit(trials)
    gain = raw_gain(dmat.flash_gaps(trials))
    trial = np.searchsorted(prepared["alignments"], flashes + 1e-6, side="right") - 1
    drive = np.zeros(shape)
    for time, row, exited, g in zip(flashes, np.maximum(trial, 0), after, gain):
        drive[row] += g * true_kernels(1000 * (times[row] - time))[int(exited)]
    shape_of_rate = np.exp(drive).ravel()
    units = fit.analysis_units(prepared, "all")
    spikes = np.array(
        [
            fit.build_unit_counts(prepared["alignments"], u["spike_times"])[valid].sum()
            for u in units
        ]
    )
    fast = np.flatnonzero(spikes / valid.sum() * 1000 >= MIN_RATE_HZ)
    fast = fast[np.argsort(spikes[fast])]
    picked = fast[np.linspace(0, len(fast) - 1, SIMULATED_UNITS).round().astype(int)]
    rng = np.random.default_rng(SIMULATION_SEED)
    out = []
    for i in picked:
        if saved is None:
            rate = shape_of_rate * spikes[i] / shape_of_rate[valid].sum()
            counts = rng.poisson(rate)
        else:
            terms, history = other_terms(prepared, units[i], saved, valid)
            log_rate = (np.log(shape_of_rate) + terms).reshape(shape)
            log_rate += np.log(spikes[i] / np.exp(log_rate.ravel()[valid]).sum())
            # The history changes the spike count, for some units steeply.
            low, high, miss = -6.0, 6.0, np.inf
            for _ in range(CALIBRATIONS):
                middle = (low + high) / 2
                draw = spikes_with_history(log_rate + middle, history, rng).ravel()
                ratio = max(draw[valid].sum(), 1) / spikes[i]
                low, high = (middle, high) if ratio < 1 else (low, middle)
                if abs(np.log(ratio)) < miss:
                    miss, counts = abs(np.log(ratio)), draw
            print(f"unit {units[i]['unit_id']}: {spikes[i]:.0f} real spikes, "
                  f"{counts[valid].sum()} simulated", flush=True)  # fmt: skip
        out.append({**units[i], "spike_times": np.repeat(times.ravel(), counts)})
    return out


def simulate(root: Path, data: Path, args) -> None:
    """Fit the simulated units and save their traces."""
    folder = root / SIMULATED_SESSION
    write_design(SIMULATED_SESSION, folder, data, args.gap_term)
    saved = args.saved and args.saved / SIMULATED_SESSION
    units = simulated_units(dmat._load_windows(folder / WINDOWS), saved)
    # The unit table that `unit_predictions` reads.
    cache = root / "figures/cache"
    cache.mkdir(parents=True, exist_ok=True)
    subject, date = SIMULATED_SESSION.split("_", 1)
    pd.DataFrame(
        [{"unit_id": u["unit_id"], "spike_times_s": u["spike_times"]} for u in units]
    ).to_pickle(
        cache
        / f"fetch_unit_table_subject-{subject}_session-{date}_unit_criteria_id-1_stability_param_id-0_include_metrics-False.pkl"
    )
    crossvalidate(folder, args.workers, units)
    predict(SIMULATED_SESSION, folder, root)


# --- held-out traces ----------------------------------------------------------


def flash_rows(path: Path) -> tuple[dict, np.ndarray]:
    """Return the grid rows of the flash windows by (post-exit, gap), and the valid bins."""
    prepared = dmat._load_windows(path / WINDOWS)
    trials = dmat._load_selected_trials(prepared)
    centers, out = prepared["relative_centers"], {}
    leave = trials["center_exit_s"].to_numpy() - prepared["alignments"]
    for after in (False, True):
        for gap, rows in flash_recovery.flash_windows(prepared, trials, after)[
            0
        ].items():
            rows = np.asarray(rows)
            if not after:
                end = centers[rows[:, -1] % len(centers)]
                rows = rows[end < leave[rows[:, 0] // len(centers)]]
            if len(rows) >= MIN_FLASHES:
                out[after, float(gap)] = rows
    return out, dmat._valid_bin_mask(prepared)


def predict(name: str, fit_root: Path, unit_root: Path, output: Path | None = None):
    """Save the 1 ms traces (observed, model) and the held-out scores of a session.

    `traces`: unit, period, gap group (then the first flash), ms, (observed, model);
    firing ÷ mean rate, no baseline subtracted.
    """
    rows, valid = flash_rows(fit_root)
    used = [[(bool(p), float(g)) for g in (*GAPS, np.inf)] for p in range(2)]
    ids, traces = [], []
    for unit in unit_predictions(unit_root, name, fit_root):
        y = unit["y"].ravel()
        rate = y[valid].mean()
        if rate * 1000 < MIN_RATE_HZ:
            continue
        if not unit["scored"].ravel()[valid].all():
            raise ValueError(f"{name}/{unit['unit_id']}: bins with no prediction")
        x = np.column_stack([y, unit["mu"].ravel()]) / rate
        empty = np.full((LAGS_MS.size, 2), np.nan)  # no first flash post-exit
        traces.append(
            [[x[rows[k]].mean(0) if k in rows else empty for k in p] for p in used]
        )
        ids.append(unit["unit_id"])
    records = folds(fit_root)
    np.savez_compressed(
        output or fit_root / "traces.npz",
        traces=np.asarray(traces),
        unit=ids,
        scored_unit=list(records),
        bits=[r["bits_per_spike_mean"] for r in records.values()],
        d2=[r["deviance_explained_mean"] for r in records.values()],
        alpha=[np.median([f["alpha"] for f in r["folds"]]) for r in records.values()],
        flashes=[[len(rows.get(k, ())) for k in p] for p in used],
    )
    print(name, len(ids), "units with traces,", len(records), "units with scores")


# --- measures and figure ------------------------------------------------------

CENTERS = LAGS_MS.reshape(-1, 10).mean(1) + 0.5
PERIODS = ("in-port", "post-exit")
STARTS = (10, 20, 30, 40)  # ms, the 10 ms bins from 10 to 50 ms


def load(path: Path) -> tuple[np.ndarray, dict]:
    """Return the traces minus the pre-stimulus rate of each unit and series, and the file."""
    with np.load(path) as file:
        saved = dict(file)
    x = saved["traces"]
    base = x[:, 0, FIRST, LAGS_MS < 0].mean(1)
    return x[:, :, :FIRST] - base[:, None, None, None], saved


def binned(x: np.ndarray, width: int) -> np.ndarray:
    """Mean in bins of `width` ms along the last axis."""
    return x.reshape(*x.shape[:-1], -1, width).mean(-1)


def peak_time(x: np.ndarray, width: int) -> np.ndarray:
    """Center (ms) of the largest bin from 0 to 120 ms, along the last axis."""
    late = binned(x[..., LAGS_MS >= 0], width)
    return (late.argmax(-1) + 0.5) * width


def measures(x: np.ndarray) -> dict[str, np.ndarray]:
    """Measures of traces (row, period, gap, ms); each value is (row, period)."""
    ten = binned(x, 10)
    size = np.stack([shared_window(ten[:, p], CENTERS, PERIODS[p]) for p in (0, 1)], 1)
    return {
        "peak time, 10 ms bins": peak_time(x[:, :, -1], 10),
        "peak time, 5 ms bins": peak_time(x[:, :, -1], 5),
        **{
            f"{t} to {t + 10} ms": ten[:, :, -1, CENTERS == t + 5][..., 0]
            for t in STARTS
        },
        "growth 80 to >=280 ms": size[:, :, -1] - size[:, :, 1],
        "peak height": window_peak(ten[:, :, -1], CENTERS),
    }


def trace_error(model: np.ndarray, observed: np.ndarray) -> np.ndarray:
    """Root mean square difference from 0 to 120 ms, 10 ms bins, gaps >= 280 ms."""
    d = binned(model[:, :, -1] - observed[:, :, -1], 10)[..., CENTERS > 0]
    return np.sqrt((d**2).mean(-1))


def summary(x: np.ndarray) -> dict:
    """Mean of the rows, SEM, 95% t interval and the values."""
    x = np.asarray(x, dtype=float)
    sem = x.std(ddof=1) / np.sqrt(len(x))
    half = student_t.ppf(0.975, len(x) - 1) * sem
    return {
        "mean": x.mean(),
        "sem": sem,
        "interval_95": [x.mean() - half, x.mean() + half],
        "values": x.tolist(),
    }


def verdict(eight: np.ndarray, fifteen: np.ndarray) -> str:
    """Apply the rule of the module docstring to the errors of the mice."""
    smaller = (np.abs(fifteen) < np.abs(eight) - 1e-9).sum() >= 3
    results = []
    for size in (lambda e: np.abs(e).mean(), lambda e: abs(e.mean())):
        halved = size(fifteen) <= 0.5 * size(eight) + 1e-9
        results.append(
            ("not explained", "partly explained", "explained")[
                int(halved) + int(smaller)
            ]
        )
    return results[0] if results[0] == results[1] else "unclear"


def self_check() -> None:
    """Check the decision rule and the peak time on known values."""
    errors = np.array([30.0, 10, -10, 10])
    assert verdict(errors, errors / -2) == "explained"
    assert verdict(errors, errors) == "not explained"
    assert verdict(errors, np.array([20.0, 0, 0, 10])) == "unclear"
    assert verdict(errors, errors * 0.9) == "partly explained"
    trace = np.exp(-0.5 * ((LAGS_MS + 0.5 - 33) / 4) ** 2)
    assert peak_time(trace, 10) == 35 and peak_time(trace, 5) == 32.5


def compare(observed: np.ndarray, models: dict[str, np.ndarray]) -> dict:
    """Return all measures of the observed and the model traces, and their errors."""
    seen = measures(observed)
    out = {}
    for j, period in enumerate(PERIODS):
        part = out[period] = {"observed": {}}
        for key, value in seen.items():
            part["observed"][key] = summary(value[:, j])
        part["observed"]["peak time of the mean trace"] = float(
            peak_time(observed.mean(0)[j, -1], 10)
        )
        for name, x in models.items():
            row = part[name] = {}
            for key, value in measures(x).items():
                row[key] = summary(value[:, j])
                row[f"error, {key}"] = summary(value[:, j] - seen[key][:, j])
            late = np.stack(
                [row[f"error, {t} to {t + 10} ms"]["values"] for t in STARTS]
            )
            row["mean absolute error, 10 to 50 ms"] = summary(np.abs(late).mean(0))
            row["net error, 10 to 50 ms"] = summary(late.mean(0))
            row["trace error"] = summary(trace_error(x, observed)[:, j])
            row["peak time of the mean trace"] = float(peak_time(x.mean(0)[j, -1], 10))
    return out


def text(value) -> str:
    if not isinstance(value, dict):
        return f"{value:.2f}"
    low, high = value["interval_95"]
    each = " ".join(f"{v:+.2f}" for v in value["values"][:4])
    return (
        f"{value['mean']:+.3f} ± {value['sem']:.3f} [{low:+.2f}, {high:+.2f}]  {each}"
    )


def show(result: dict) -> None:
    for period, part in result.items():
        for name, row in part.items():
            print(f"\n{period}, {name}")
            for key, value in row.items():
                print(f"  {key:32s} {text(value)}")


def load_mice(output: Path, name: str):
    """Return the unit traces and the saved file of each session, or None."""
    paths = [output / "traces" / f"{name}_{s}.npz" for s in SESSIONS]
    return [load(p) for p in paths] if all(p.exists() for p in paths) else None


def report(output: Path) -> None:
    """Print and save the measures, and draw the figure."""
    self_check()
    subjects = [s.split("_")[0] for s in SESSIONS]
    runs = {}
    for name in ("gap_8", "gap_15", "no_gap_8", "no_gap_15", "log_16"):
        if (run := load_mice(output, name)) is not None:
            runs[name] = run
    first = next(iter(runs.values()))
    for run in runs.values():  # the same units, trials and flashes
        for (x, a), (y, b) in zip(run, first, strict=True):
            np.testing.assert_array_equal(a["unit"], b["unit"])
            np.testing.assert_allclose(x[..., 0], y[..., 0])
    print("mice", subjects, "units", [len(x) for x, _ in first])
    print("flashes, gaps >= 280 ms (in-port, post-exit)")
    print([f["flashes"][:, FIRST - 1].tolist() for _, f in first])
    mice = {n: np.array([x.mean(0) for x, _ in run]) for n, run in runs.items()}
    observed = mice[next(iter(mice))][..., 0]
    result = {"mice": subjects}
    result["data"] = compare(observed, {n: x[..., 1] for n, x in mice.items()})
    show(result["data"])
    print("\npost-exit error, 30 to 40 ms, for each gap (mean of the mice; each mouse)")
    late = result["post-exit error, 30 to 40 ms, for each gap"] = {}
    for name, x in mice.items():
        error = binned(x[..., 1] - x[..., 0], 10)[:, 1][..., CENTERS == 35][..., 0]
        late[name] = {
            f"{40 * g} ms{' or more' * (g == GAPS[-1])}": summary(e)
            for g, e in zip(GAPS, error.T, strict=True)
        }
        for gap, value in late[name].items():
            print(f"  {name:10s} {gap:15s} {text(value)}")
    for form in ("gap", "no_gap"):
        if f"{form}_15" not in runs:
            continue
        for period, key in (
            ("in-port", "error, peak time, 10 ms bins"),
            ("in-port", "error, peak time, 5 ms bins"),
            ("post-exit", "error, 10 to 20 ms"),
        ):
            a, b = (
                np.array(result["data"][period][f"{form}_{n}"][key]["values"])
                for n in (8, 15)
            )
            answer = verdict(a, b)
            if period == "post-exit":
                old, new = (
                    result["data"][period][f"{form}_{n}"][
                        "mean absolute error, 10 to 50 ms"
                    ]["mean"]
                    for n in (8, 15)
                )
                if answer == "explained" and new > 0.5 * old:
                    answer = (
                        "the spacing causes most of the excess at 10 to 20 ms, but "
                        "finer kernels leave a later excess, so the spacing alone "
                        "does not explain the post-exit timing error"
                    )
            check = " (named check, does not decide)" * ("5 ms" in key)
            line = f"{form}: {period}, {key}{check}: {answer}"
            result.setdefault("verdicts", []).append(line)
            print(line)
            for what, x, y in (("size", np.abs(a), np.abs(b)), ("signed", a, b)):
                change = summary(y - x)
                print(
                    f"  {what}: {x.mean():.3f} -> {y.mean():.3f}, change {text(change)}"
                )
                result.setdefault("changes", {})[f"{form}, {period}, {key}, {what}"] = (
                    change
                )
        for score in ("bits", "d2"):
            groups = []
            for (_, a), (_, b) in zip(runs[f"{form}_8"], runs[f"{form}_15"]):
                old = dict(zip(a["scored_unit"], a[score]))
                new = dict(zip(b["scored_unit"], b[score]))
                if old.keys() != new.keys():
                    raise ValueError("The scored units differ.")
                groups.append(np.array([new[u] - old[u] for u in old]))
            stats = hierarchical_interval(groups)
            stats["mean_of_each_mouse"] = [float(g.mean()) for g in groups]
            stats["units_better"] = [int((g > 0).sum()) for g in groups]
            stats["units"] = [len(g) for g in groups]
            stats["median_8"], stats["median_15"] = (
                float(np.median(np.concatenate([f[score] for _, f in runs[r]])))
                for r in (f"{form}_8", f"{form}_15")
            )
            result.setdefault("scores", {})[f"{form}, {score}"] = stats
            print(f"{form}, {score}, 15 minus 8 bumps:", json.dumps(stats))
    for kind in ("simulation", "simulation_terms"):  # the figure: the last one
        paths = {
            n: output / f"{kind}_{n}" / SIMULATED_SESSION / "traces.npz"
            for n in (8, 15)
        }
        loaded = {n: load(p) for n, p in paths.items() if p.exists()}
        simulation = {n: x for n, (x, _) in loaded.items()}
        if 8 not in simulation:
            continue
        print(f"\n{kind.upper()}: first the mean trace, then units (4 shown)")
        for n, (_, f) in loaded.items():
            print(f"{n} bumps: median penalty {np.median(f['alpha']):.1g}, "
                  f"D² {np.median(f['d2']):.4f}, {len(f['unit'])} units with traces")  # fmt: skip
        seen = simulation[8][..., 0]
        for x in simulation.values():  # the same simulated spikes
            np.testing.assert_array_equal(x[..., 0], seen)
        pooled = {f"{n} bumps": x[..., 1] for n, x in simulation.items()}
        result[f"{kind}, mean trace"] = {
            name: {
                "in-port peak time, 10 ms bins": float(peak_time(x.mean(0)[0, -1], 10)),
                "in-port peak time, 5 ms bins": float(peak_time(x.mean(0)[0, -1], 5)),
                "post-exit 10 to 20 ms": float(measures(x.mean(0)[None])["10 to 20 ms"][0, 1]),
            }
            for name, x in {"observed": seen, **pooled}.items()
        }  # fmt: skip
        print(json.dumps(result[f"{kind}, mean trace"], indent=2))
        result[kind] = compare(seen, pooled)
        show(result[kind])
    (output / "flash_bump_spacing.json").write_text(json.dumps(result, indent=2))
    if "gap_15" in mice and 15 in simulation:
        draw(output, subjects, mice, simulation, result)


def draw(output: Path, subjects, mice: dict, simulation: dict, result: dict) -> None:
    """a, d: traces after long gaps; b, e: the error of each mouse; c, f: simulation.

    b shows the absolute errors, as the rule uses them; e shows signed errors.
    """
    looks = {8: dict(ls=(0, (3, 1.6)), lw=2.0), 15: dict(ls="-", lw=2.4)}
    windows = ("10 to 20 ms", "30 to 40 ms", "40 to 50 ms")

    def traces(axis, period, seen, models, count):
        axis.axhline(0, color="0.6", lw=0.8, zorder=0)
        axis.axvline(0, color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
        if period:
            for low, high in ((10, 20), (30, 50)):
                axis.axvspan(low, high, color="0.92", lw=0, zorder=-1)
        y = binned(seen[:, period, -1], 10)
        sem = y.std(0, ddof=1) / np.sqrt(count)
        axis.fill_between(
            CENTERS, y.mean(0) - sem, y.mean(0) + sem, color=OBSERVED_COLOR,
            alpha=0.15, lw=0,
        )  # fmt: skip
        lines = [(y.mean(0), OBSERVED_COLOR, dict(lw=2.4), 0.0)]
        for i, (n, x) in enumerate(models.items(), 1):
            z = binned(x[:, period, -1], 10).mean(0)
            lines.append((z, MODEL_COLOR, looks[n], i * 0.045))
        for z, color, look, drop in lines:
            axis.plot(CENTERS, z, color=color, **look)
            if not period:  # the time of the peak, at the foot of the panel
                at = CENTERS[4:][z[4:].argmax()]
                axis.plot([at, at], [0.02 + drop, 0.055 + drop], color=color, **look,
                          transform=axis.get_xaxis_transform())  # fmt: skip
        axis.set(xlim=(-40, 120), xticks=[0, 50, 100], xlabel="time from flash (ms)")
        axis.set_ylabel("change in firing rate\n(÷ mean firing rate)")

    with plt.rc_context(SLIDE_STYLE):
        fig, grid = plt.subplots(
            2, 3, figsize=(14, 8.2), width_ratios=(1.25, 1.1, 1.25), layout="constrained"
        )  # fmt: skip
        for j, (row, period) in enumerate(zip(grid, PERIODS, strict=True)):
            data = {n: mice[f"gap_{n}"][..., 1] for n in (8, 15)}
            traces(row[0], j, mice["gap_8"][..., 0], data, len(subjects))
            row[0].set_title(f"{period} flashes, gap ≥280 ms")
            row[1].axhline(0, color="0.6", lw=0.8, zorder=0)
            part = [result["data"][period][f"gap_{n}"] for n in (8, 15)]
            if j:
                values = [
                    np.array(r[f"error, {w}"]["values"]) for w in windows for r in part
                ]
                gap = np.full(len(subjects), np.nan)  # no line from window to window
                values = [*values[:2], gap, *values[2:4], gap, *values[4:]]
                row[1].set_ylabel("model − observed\n(÷ mean firing rate)")
                for i, w in enumerate(windows):
                    row[1].text(3 * i + 0.5, 0.99, w.replace(" to ", " to\n"), color="0.4",
                                ha="center", va="top", fontsize=12,
                                transform=row[1].get_xaxis_transform())  # fmt: skip
            else:
                key = "error, peak time, 10 ms bins"
                values = [np.abs(r[key]["values"]) for r in part]
                row[1].set_ylabel(
                    "size of the peak time error,\n|model − observed| (ms)"
                )
            stats = [summary(v) for v in values]
            mouse_effects(
                row[1],
                values,
                subjects,
                color=MODEL_COLOR,
                intervals=[(v["mean"] - v["sem"], v["mean"] + v["sem"]) for v in stats],
            )
            ticks = [i for i in range(len(values)) if i % 3 < 2]
            row[1].set_xticks(ticks, ["8", "15"] * (len(ticks) // 2))
            row[1].set_xlabel("number of flash bumps")
            row[1].set_title("error of each mouse")
            made = {n: simulation[n][..., 1] for n in (8, 15)}
            traces(row[2], j, simulation[8][..., 0], made, len(simulation[8]))
            row[2].set_title(f"simulation, {period}")
            for axis, letter in zip(row, ("abc", "def")[j], strict=True):
                axis.text(-0.2, 1.06, letter, transform=axis.transAxes, weight="bold",
                          fontsize=17)  # fmt: skip
        labels = (
            ("observed", OBSERVED_COLOR, dict(lw=2.4)),
            ("model with gap term,", MODEL_COLOR, None),
            ("8 bumps", MODEL_COLOR, looks[8]),
            ("15 bumps", MODEL_COLOR, looks[15]),
        )
        a, d = grid[0, 0], grid[1, 0]
        for axis, room in (
            (a, 1.45),
            (d, 1.12),
            (grid[1, 1], 1.18),
        ):  # room for the labels over the data
            low, high = axis.get_ylim()
            axis.set_ylim(low, low + room * (high - low))
        for i, (name, color, look) in enumerate(labels):
            y = 0.96 - 0.075 * i
            if look:
                a.plot([0.41, 0.48], [y, y], color=color, transform=a.transAxes, **look)
            a.text(0.5, y, name, color=color, va="center", transform=a.transAxes)
        a.text(50, 0.06, "peak times", color="0.4", va="center",
               transform=a.get_xaxis_transform())  # fmt: skip
        for at, name in ((15, "10 to 20 ms"), (40, "30 to 50 ms")):
            d.text(at, 0.98, name.replace(" to ", " to\n"), color="0.4", va="top",
                   ha="center", fontsize=12, transform=d.get_xaxis_transform())  # fmt: skip
        for end in ("svg", "png"):
            fig.savefig(output / f"flash_bump_spacing.{end}", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "step", choices=("fit", "check", "simulate", "predict", "report")
    )
    parser.add_argument("--session", choices=SESSIONS)
    parser.add_argument(
        "--output", type=Path, required=True, help="a folder; predict: the .npz file"
    )
    parser.add_argument("--data", type=Path, default=Path("."))
    parser.add_argument("--saved", type=Path, help="the folder of saved fits, 8 bumps")
    parser.add_argument("--fits", type=Path, help="predict: the folder of the fits")
    parser.add_argument("--gap-term", action="store_true")
    parser.add_argument("--units", type=int, nargs="*", help="fit: only these units")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    needs = {"fit": ["session"], "check": ["session", "saved"]}
    needs["predict"] = ["session", "fits"]
    for name in needs.get(args.step, []):
        if getattr(args, name) is None:
            parser.error(f"{args.step} needs --{name}")
    print(f"{__file__}, {dmat.MODEL}, {dmat.FLASH_BASES} flash bumps", flush=True)
    if args.step == "report":
        report(args.output)
    elif args.step == "simulate":
        simulate(args.output, args.data, args)
    elif args.step == "predict":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        predict(args.session, args.fits / args.session, args.data, args.output)
    else:
        root = args.output / args.session
        if args.step == "check":
            check(args.session, root, args.data, args.saved / args.session, args)
        else:
            write_design(args.session, root, args.data, args.gap_term)
            units = None
            if args.units:
                every = fit.analysis_units(dmat._load_windows(root / WINDOWS), "all")
                units = [u for u in every if u["unit_id"] in args.units]
            crossvalidate(root, args.workers, units)
    used = [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]  # fmt: skip
    print(f"CPU hours: {sum(u.ru_utime + u.ru_stime for u in used) / 3600:.3f}")


if __name__ == "__main__":
    main()
