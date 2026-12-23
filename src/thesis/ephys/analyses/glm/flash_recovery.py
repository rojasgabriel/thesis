"""Estimate how fast V1 flash responses recover from adaptation.

Question: the response to a flash depends on the gap from the flash before.
How long does it take to recover, and at what level does it end? This is a
check with the pooled flash-excited units, not a main result: the main results
use all units, with no split by response sign, and the mouse as the sampling
unit. The time constant of the recovery term of the GLM
(`dmat.FLASH_RECOVERY_TAU_S`) is chosen by prediction (`tau_grid.py`), not from
this fit.

Comparison: no model. In-port flashes only (from the first flash to the
center exit), so the task period does not change with the gap.

- Flashes: every in-port flash of the completed trials of the GLM whose
  window lies fully inside the valid interval, grouped by the gap from the
  flash before, rounded to the 40-ms flash slot (`dmat.FLASH_SLOT_S`); gaps of
  `LONGEST_GROUP` slots or more are one group, at their median gap. The first
  flash of a trial (no flash before) is its own group, the recovered level.
- Response: the trial mean in 1-ms bins, its mean from 25 to 45 ms after the
  flash (`peaks.shared_window`: one window for all units and gaps, ±10 ms around
  the peak of the mean trace of the mice at gaps >= 280 ms; Gabriel, 2026-12-18;
  before: the split-half peak of each unit and gap) minus the pre-stimulus
  level of the unit (the mean from -40 to 0 ms before the first
  flash of the trial, the same for all groups; Gabriel, 2026-12-17), divided
  by the mean observed rate of the unit over all valid bins. The JSON gives
  the mean peak of each mouse with the check "40 ms before each flash" (the
  mean from -40 to 0 ms of the same group, the measure until 2026-12-17).
- Units: the flash-excited units of `flash_excited_units.json`
  (`peaks.excited_units`), every session of `flash_kernels.SESSIONS`. The
  units of all mice are pooled (Gabriel, 2026-11-27): the mean over units
  with its 95% interval (1.96 SEM over units).
- Fit: response = A (1 - c exp(-gap / tau)) to the mean over the pooled
  units, weighted by the SEM over units, with c free (`C_MAX` only keeps the fit finite).
  With c > 1 the curve is 0 at the delay tau ln c and rises after it. The fit
  is without the 40-ms group (the response to the flash before falls into its
  peak window). The first flash of a trial enters with a gap of
  `FIRST_GAP_S` (fully recovered). The interval of tau is a hierarchical
  bootstrap (mice, then units); a resample with no fit is left out and
  counted. The report also has the fit of each mouse alone (its units, SEM
  over units). Until 2026-11-26 the fit was on GRB006 only, with GRB064 as
  the check.

The script writes `flash_recovery.svg` (figures/glm) and `flash_recovery.json`
(results/glm).

    THESIS_CACHE_DIR=figures/cache nice -n 10 uv run python -m \\
        thesis.ephys.analyses.glm.flash_recovery
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.fit import build_unit_counts
from thesis.ephys.analyses.glm.flash_kernels import SESSIONS
from thesis.ephys.analyses.glm.peaks import LAGS_MS, load_excited_units, shared_window
from thesis.ephys.units import fetch_unit_table
from thesis.plotting import (
    CONCEPT_COLORS,
    FIGURE_STYLE,
    OBSERVED_COLOR,
    save_figure,
)

OUT = Path("results/glm")
LONGEST_GROUP = 7
FIRST_GAP_S = 10.0
C_MAX = 50.0
MIN_FLASHES = 15
BOOTSTRAPS = 1000
CENTERS_S = (LAGS_MS.reshape(-1, 10).mean(-1) + 0.5) / 1000
BASELINE = (CENTERS_S >= -0.04) & (CENTERS_S < 0)


def recovery(gap, A, c, tau):
    """Return the recovered response at each gap (s)."""
    return A * (1 - c * np.exp(-np.asarray(gap, dtype=float) / tau))


def flash_windows(prepared, trials, after_exit: bool = False) -> tuple[dict, dict]:
    """Return the grid rows of the window of each flash and its gap, by gap group.

    The flashes before the center exit, or with `after_exit` the flashes at or
    after it. The rows index the flat 1-ms grid of the GLM (trial, bin).
    """
    n_bins = len(prepared["relative_centers"])
    valid = dmat._valid_bin_mask(prepared)
    rows_valid = valid.reshape(len(trials), -1)
    windows, gaps_of = {}, {}
    for row, (_, trial) in enumerate(trials.iterrows()):
        times = np.asarray(trial["stim_pulse_times_s"], dtype=float)
        gaps = np.diff(times, prepend=-np.inf)
        for time, gap in zip(times, gaps, strict=True):
            if (time >= trial["center_exit_s"]) != after_exit:
                continue
            start = time - prepared["alignments"][row] - prepared["relative_centers"][0]
            columns = int(np.rint(start / dmat.BINWIDTH_S)) + LAGS_MS
            if columns[0] < 0 or columns[-1] >= n_bins:
                continue
            if not rows_valid[row, columns].all():
                continue
            slots = round(gap / dmat.FLASH_SLOT_S) if np.isfinite(gap) else np.inf
            key = min(slots, LONGEST_GROUP) if np.isfinite(slots) else np.inf
            windows.setdefault(key, []).append(row * n_bins + columns)
            gaps_of.setdefault(key, []).append(gap if np.isfinite(gap) else FIRST_GAP_S)
    return windows, gaps_of


def session_peaks(session: str, units: list[int]) -> tuple[np.ndarray, ...]:
    """Return the median gap of each group (s), the peak of each unit (unit, group)
    and the peak with the check baseline "40 ms before each flash"."""
    root = OUT / session
    subject, stamp = session.split("_", 1)
    table = fetch_unit_table(subject, stamp, 1, 0, include_metrics=False).set_index(
        "unit_id"
    )
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    valid = dmat._valid_bin_mask(prepared)
    windows, gaps_of = flash_windows(prepared, trials)
    keys = sorted(k for k in windows if len(windows[k]) >= MIN_FLASHES)
    rows = {k: np.asarray(windows[k]) for k in keys}
    peaks, checks = [], []
    for unit_id in units:
        counts = build_unit_counts(
            prepared["alignments"], table.loc[unit_id, "spike_times_s"]
        )
        scale = (counts * valid).sum() / (valid.sum() * dmat.BINWIDTH_S)
        flashes = [counts[rows[k]] / dmat.BINWIDTH_S / scale for k in keys]
        peak = np.array(
            [shared_window(f.mean(0), LAGS_MS + 0.5, "in-port") for f in flashes]
        )
        traces = np.array([f.mean(0).reshape(-1, 10).mean(-1) for f in flashes])
        # the pre-stimulus level (first flash, -40 to 0 ms); the check: each group
        peaks.append(peak - traces[keys.index(np.inf), BASELINE].mean())
        checks.append(peak - traces[:, BASELINE].mean(-1))
    gaps = np.asarray([np.median(gaps_of[k]) for k in keys])
    return gaps, np.asarray(peaks), np.asarray(checks)


def fit(gaps, peaks, use, tau=None) -> tuple[float, float, float]:
    """Fit A, c (and tau) to the unit means of the used groups, weighted by SEM."""
    mean = peaks.mean(0)[use]
    sem = peaks.std(0, ddof=1)[use] / np.sqrt(len(peaks))
    if tau is None:
        values, _ = curve_fit(
            recovery,
            gaps[use],
            mean,
            p0=(2, 0.9, 0.1),
            sigma=sem,
            bounds=([0, 0, 0.005], [50, C_MAX, 2]),
        )
        return tuple(float(v) for v in values)
    values, _ = curve_fit(
        lambda g, A, c: recovery(g, A, c, tau),
        gaps[use],
        mean,
        p0=(2, 0.9),
        sigma=sem,
        bounds=([0, 0], [50, C_MAX]),
    )
    return float(values[0]), float(values[1]), float(tau)


def delay(c: float, tau: float) -> float:
    """Return the gap (s) where the fitted curve is 0: tau ln c, or 0 for c <= 1."""
    return float(tau * np.log(max(c, 1.0)))


def tau_interval(gaps, groups, use) -> tuple[list[float], int]:
    """Return the 95% hierarchical bootstrap interval of tau and the failed fits.

    `groups` has the peaks of each mouse (unit, group). Each draw resamples the
    mice, then the units of each drawn mouse, and fits the mean of all drawn
    units. A draw with no fit (no convergence, or the same mouse in every
    place, so no SEM) is left out; the count is reported.
    """
    rng = np.random.default_rng(0)
    taus = []
    for _ in range(BOOTSTRAPS):
        drawn = np.vstack(
            [
                groups[m][rng.integers(0, len(groups[m]), len(groups[m]))]
                for m in rng.integers(0, len(groups), len(groups))
            ]
        )
        try:
            taus.append(fit(gaps, drawn, use)[2])
        except (RuntimeError, ValueError):
            continue
    return np.percentile(taus, [2.5, 97.5]).tolist(), BOOTSTRAPS - len(taus)


def main() -> None:
    excited = load_excited_units()
    data = {s.split("_")[0]: session_peaks(s, sorted(excited[s])) for s in SESSIONS}
    check = {m: c.mean(0).tolist() for m, (_, _, c) in data.items()}
    data = {m: (g, p) for m, (g, p, _) in data.items()}
    groups = [p for _, p in data.values()]
    if len({len(g) for g, _ in data.values()}) != 1:
        raise ValueError("The mice do not have the same gap groups.")
    gaps = np.mean([g for g, _ in data.values()], 0)
    units = np.vstack(groups)  # (units of all mice, gap groups)
    use = gaps > dmat.short_gap_s()  # without the 40-ms group
    A, c, tau = fit(gaps, units, use)
    interval, failed = tau_interval(gaps, groups, use)
    report = {
        "pooled": {
            "A": A,
            "c": c,
            "tau_s": tau,
            "tau_interval_95_s": interval,
            "tau_bootstrap_fits_failed": failed,
            "delay_s": delay(c, tau),
            "mean_gap_s": gaps.tolist(),
            "mean_peak": units.mean(0).tolist(),
            "units": len(units),
        },
        "mean_peak, 40 ms before each flash": check,
    }
    for subject, (g, p) in data.items():
        report[subject] = dict(
            units=len(p),
            median_gap_s=g.tolist(),
            mean_peak=p.mean(0).tolist(),
            sem_peak=(p.std(0, ddof=1) / np.sqrt(len(p))).tolist(),
        )
        try:
            own = fit(g, p, g > dmat.short_gap_s())
            report[subject].update(own_tau_s=own[2], own_delay_s=delay(own[1], own[2]))
        except RuntimeError:
            report[subject].update(own_tau_s=None)
    curve_gaps = np.linspace(0.03, 0.6, 300)
    color = CONCEPT_COLORS["visual"]
    first = gaps >= FIRST_GAP_S
    x = np.where(first, 650, 1000 * gaps)
    mean = units.mean(0)
    half = 1.96 * units.std(0, ddof=1) / np.sqrt(len(units))
    with plt.rc_context(FIGURE_STYLE):
        figure, axis = plt.subplots(figsize=(4.2, 3.0), layout="constrained")
        for xi, mi, ei, is_first, used in zip(x, mean, half, first, use, strict=True):
            axis.errorbar(
                [xi],
                [mi],
                yerr=[ei],
                fmt="s" if is_first else "o",
                color=color,
                mfc=color if used and not is_first else "white",
                ms=5,
                capsize=2,
                lw=1.2,
                zorder=4,
            )
        axis.plot(
            1000 * curve_gaps,
            recovery(curve_gaps, A, c, tau),
            color=OBSERVED_COLOR,
            lw=1.4,
            zorder=3,
        )
        axis.plot([600, 700], [A, A], color=OBSERVED_COLOR, lw=1.4, ls=":")
        axis.text(
            0.97,
            0.04,
            f"{sum(len(p) for p in groups)} flash-excited units, {len(groups)} mice\n"
            f"fit without 40 ms: τ = {1000 * tau:.0f} ms\n"
            "open circle (40 ms): not fit",
            transform=axis.transAxes,
            fontsize=7,
            color=OBSERVED_COLOR,
            ha="right",
            va="bottom",
        )
        axis.set_xlabel("gap from the flash before (ms)")
        axis.set_xticks(
            [40, 160, 280, 400, 520, 650],
            ["40", "160", "280", "400", "520", "first\nof trial"],
        )
        axis.set_ylabel("flash response, 25 to 45 ms,\nminus pre-stimulus (÷ mean)")
        axis.set_ylim(bottom=min(0, (mean - half).min() * 1.1))
        print(save_figure(figure, OUT / "flash_recovery"))
    (OUT / "flash_recovery.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["pooled"], indent=1))
    print({s: r.get("own_tau_s") for s, r in report.items() if s in data})


if __name__ == "__main__":
    main()
