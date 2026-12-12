"""Are the held-out trials of the GLM cross-validation like the fit trials?

Question (Mario Dipoppa, thesis committee, 2026-12-11): the GLM is scored on
held-out trials. Are those trials comparable with the trials the model was fit
on, in behavior and in neural activity? The folds are random, so "comparable"
means: no more different than other random splits of the same trials.

The split rule of `fit.py` (exact): `dmat.trial_bins` puts the whole trials in
a random order (`numpy.random.default_rng(dmat.SPLIT_SEED = 20260912)`):
the first int(0.6 n) are training, the next up to int(0.8 n) validation, the
rest test (60/20/20, for the model selection). The held-out score is the mean
over 10 cross-validation folds: `fit.trial_folds` puts the trials in a random
order (seed `fit.CV_SEED` = 20260913) and cuts it into 10 folds with
`numpy.array_split` (sizes differ by 1 at most). In each fold the L2 penalty is
chosen on a random 25% (`fit.CV_INNER_FRACTION`) of the other trials (seed
[20260913, fold]), and the model is refit on all other trials. No split is
stratified (not by flash rate, choice, outcome or time in the session). The
folds and the 60/20/20 split do not depend on the model or on the unit: all
units of a session share them.

Comparison: for each of the four sessions of `RECORDED` (the fits of the model
of THESIS_GLM_MODEL, default M5) and each of the 10 folds, the held-out
(test) trials against the fit trials (all other trials); also the 60/20/20
test trials against training + validation, and validation against training.
For each comparison, the difference held-out minus fit of each measure. The
reference is the same difference for `N_RANDOM` other random splits of the
same trials into sets of the same sizes (seed `SEED`); one set of random
splits per session and set size, shared by every measure and every unit. A
comparison is inside the range if its difference is inside the central 95%
of the random splits (for a distance that is 0 at best, the KS statistic and
the PSTH RMS difference: below the 95th percentile).

Trials, alignment and exclusions: those of `fit.py` (completed left/right
trials without early withdrawal, with measured events, windows aligned to the
first flash, bins up to the response entry). The fold assignment is rebuilt
with `fit.cross_validation_partitions` and checked against every saved fold
record of every unit (the spike count of its held-out bins and the mean count
of its fit bins must be those of the saved fit); the 60/20/20 labels are read
from the saved windows and checked against the seed rule.

Behavior (sampling unit: the fold; one value per trial set):
- psychometric fit: the cumulative Gaussian with lapses of `fit_psychometric`
  (Chipmunk) on the flash rate - 12 Hz, at least `MIN_RATES` flash rates in
  the set (a set with fewer, or a failed fit, has no value; the counts are in
  the JSON); bias and slope on the stimulus-strength axis ((flash rate - 12) / 8);
- fraction correct (rewarded, non-12-Hz trials), fraction of right choices,
  fraction of rewarded trials (all trials);
- flash rate and IFI distributions: KS statistic between the two sets
  (IFI: every gap between two flashes of a trial);
- median times: pre-stimulus delay (center entry to first flash), first flash
  to center exit, center exit to response entry;
- mean trial number (does one set come from later in the session?).

Neural data (sampling unit: the unit; all units of the fit, no excited or
suppressed split, units of the GLM exclusions left out). Every firing rate
measure is divided by the mean firing rate of the unit over all valid bins of
all trials (one divisor per unit, so a difference in mean firing rate between
sets stays visible):
- mean firing rate over the valid bins of the set (in the unit scatter in
  spikes/s: divided by the mean, the held-out and fit values of complementary
  sets are perfectly anticorrelated);
- PSTH (10-ms bins) aligned to the first flash (-0.5 to 1.2 s) and to the
  center exit (-0.8 to 0.4 s), valid bins only; a bin with fewer than 25% of
  the set's trials is left out. Scalar: RMS over time of the population mean
  (over units) of the held-out minus fit PSTH;
- flash responses (`flash_recovery.flash_windows`, the windows of `checks`:
  an in-port flash only if its window ends before the center exit): the
  first flash, the later in-port flashes, the post-exit flashes, and each of
  the last two with IFI >= 200 ms only (`checks.LONG_GAP_SLOTS`). A test fold
  is 10% of the trials (13 to 30 trials), too few flashes per 40-ms IFI slot,
  so the IFIs are pooled; the per-slot flash counts of each fold are in the
  JSON. Response = `peaks.window_peak` (mean within +-20 ms of the largest
  10-ms bin from 30 to 120 ms) minus the mean from -40 to 0 ms of the same
  flashes of the same set; a set with fewer than `MIN_SET_FLASHES` (10)
  flashes has no value (the IFI >= 200 ms groups have 2 to 13 flashes per
  test fold in GRB068, so most of their folds have no value);
- Fano factor of the spike count in the fixed window -0.5 to +0.5 s around the
  first flash (a trial whose window is not all valid is left out; count in the
  JSON).
  Population measure: the median over units of held-out minus fit. Unit
  level: the held-out value against the fit value of each unit and fold, with
  the SD of each over the random splits as its uncertainty (both directions),
  the correlation over units (per fold) and the mean difference; and the
  fraction of (unit, fold) pairs outside the unit's own central 95% range.

Drift (sampling unit: the unit): the firing rate of each unit in the fixed
window (-0.5 to +0.5 s around the first flash, so a change of the reaction
time is not counted as drift), divided by its mean, against the trial number:
Spearman correlation per unit (p < 0.05; the trials are autocorrelated, so
this p is anti-conservative), and the change over the session (slope of a
line on the trial position, 0 at the first and 1 at the last trial, in units
of the mean firing rate). Population: mean +- SEM over units in the 10 blocks
of adjacent trials that `THESIS_GLM_FOLDS=block` (`fit.py`) uses as folds.

Writes results/glm/models/<model>/split_check.json and split_check_table.csv,
and figures/glm/models/<model>/split_check_<mouse>_{behavior,neural}.svg:

    THESIS_GLM_MODEL=M5 uv run python -m thesis.ephys.analyses.glm.split_check
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat, fit
from thesis.ephys.analyses.glm.checks import LONG_GAP_SLOTS
from thesis.ephys.analyses.glm.flash_recovery import (
    BASELINE,
    CENTERS_S,
    flash_windows,
)
from thesis.ephys.analyses.glm.models import OUT
from thesis.ephys.analyses.glm.peaks import window_peak
from thesis.ephys.analyses.glm.residual_timing import SPAN
from thesis.ephys.trials import CATEGORY_BOUNDARY_HZ, stimulus_strength
from thesis.plotting import (
    FIGURE_STYLE,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    label_panels,
    mouse_marker,
    save_figure,
)

N_RANDOM = 1000
SEED = 20261211
# Fewest flashes for a response of a set: lower than `flash_recovery.MIN_FLASHES`
# (15), so that the first flash of a test fold of 13 trials (GRB068) counts.
MIN_SET_FLASHES = 10
MIN_RATES = 4  # flash rates in a set for a psychometric fit (GRB061 has 4)
FANO_S = (-0.5, 0.5)  # fixed window around the first flash
PSTH_MS = 10
MIN_COVERAGE = 0.25
HELD_COLOR = "#AA4499"  # held-out trials; fit trials are black
CENTERS_MS = 1000 * CENTERS_S
FLASHES = (
    "first flash",
    "in-port flash",
    "in-port flash, IFI ≥ 200 ms",
    "post-exit flash",
    "post-exit flash, IFI ≥ 200 ms",
)
BEHAVIOR = (
    "psychometric bias",
    "psychometric slope",
    "fraction correct",
    "fraction right",
    "fraction rewarded",
    "flash rate (KS)",
    "IFI (KS)",
    "pre-stimulus delay",
    "first flash to exit",
    "exit to response",
    "trial number",
)
NEURAL = (
    "mean firing rate",
    *FLASHES,
    "Fano factor",
    "PSTH first flash (RMS)",
    "PSTH center exit (RMS)",
)
ONE_SIDED = {
    "flash rate (KS)",
    "IFI (KS)",
    "PSTH first flash (RMS)",
    "PSTH center exit (RMS)",
}
SCATTERS = (
    "mean firing rate",
    "first flash",
    "in-port flash",
    "post-exit flash",
    "Fano factor",
)


def comparisons(n: int, trial_split: np.ndarray) -> dict:
    """Held-out and fit trial masks of the 10 folds and of the 60/20/20 split."""
    folds = fit.trial_folds(n, fit.CV_FOLDS, fit.CV_SEED)
    out = {f"fold {k + 1}": (folds == k, folds != k) for k in range(fit.CV_FOLDS)}
    out["test vs train+validation"] = (trial_split == 2, trial_split < 2)
    out["validation vs train"] = (trial_split == 1, trial_split == 0)
    return out


def random_splits(held: np.ndarray, fitted: np.ndarray, rng) -> tuple:
    """N_RANDOM random (held, fit) masks of the same sizes from the same trials."""
    pool = np.flatnonzero(held | fitted)
    k = int(held.sum())
    H = np.zeros((N_RANDOM, len(held)), bool)
    for row in range(N_RANDOM):
        H[row, rng.permutation(pool)[:k]] = True
    F = np.zeros_like(H)
    F[:, pool] = True
    return H, F & ~H


def check_folds(prepared, records, units, valid, n, bins) -> None:
    """Assert that the rebuilt folds are those of the saved fit of every unit."""
    parts = fit.cross_validation_partitions(n, bins, valid)
    for record in records:
        spikes = np.asarray(units.loc[int(record["unit_id"]), "spike_times_s"], float)
        y = fit.build_unit_counts(prepared["alignments"], spikes)
        scored = [part for part in parts if y[part["test"]].sum() > 0]
        assert len(scored) == len(record["folds"]), record["unit_id"]
        for part, fold in zip(scored, record["folds"], strict=True):
            assert y[part["test"]].sum() == fold["test"]["observed_spikes"]
            assert np.isclose(y[part["fit"]].mean(), fold["fit_mean_count"], rtol=1e-9)


def psychometric(rate_hz, right):
    """Bias and slope (stimulus-strength units) of the fit_psychometric fit, or NaN."""
    from fit_psychometric import fit_psychometric

    if len(np.unique(rate_hz)) < MIN_RATES:
        return np.nan, np.nan, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = fit_psychometric(
                rate_hz - CATEGORY_BOUNDARY_HZ,
                right,
                min_required_stim_values=MIN_RATES,
            )
        except Exception:  # noqa: BLE001
            return np.nan, np.nan, None
    params = result["fit_params"]
    if params is None:
        return np.nan, np.nan, None
    alpha, beta = float(params[0]), float(params[1])
    return alpha / 8.0, beta * 8.0, [float(p) for p in params]


def behavior_values(b: dict, held: np.ndarray, fitted: np.ndarray) -> dict:
    """Held-out minus fit of each behavior measure for one split."""
    out = {}
    sets = (held, fitted)
    psy = [psychometric(b["rate"][s], b["right"][s]) for s in sets]
    out["psychometric bias"] = psy[0][0] - psy[1][0]
    out["psychometric slope"] = psy[0][1] - psy[1][1]
    clear = b["rate"] != CATEGORY_BOUNDARY_HZ
    out["fraction correct"] = np.subtract(
        *[b["rewarded"][s & clear].mean() for s in sets]
    )
    out["fraction right"] = np.subtract(*[b["right"][s].mean() for s in sets])
    out["fraction rewarded"] = np.subtract(*[b["rewarded"][s].mean() for s in sets])
    out["flash rate (KS)"] = ks_2samp(b["rate"][held], b["rate"][fitted]).statistic
    out["IFI (KS)"] = ks_2samp(
        np.concatenate(b["ifi"][held]), np.concatenate(b["ifi"][fitted])
    ).statistic
    for key in ("pre-stimulus delay", "first flash to exit", "exit to response"):
        out[key] = np.subtract(*[np.median(b[key][s]) for s in sets])
    out["trial number"] = np.subtract(*[b["trial number"][s].mean() for s in sets])
    return out, psy


def unit_pieces(y, valid, prepared, flash_rows, offsets, spans, fano_bins, fano_ok):
    """Per-trial sums of one unit, from which the mean of any trial set follows."""
    n, bins = y.shape
    scale = y[valid].mean()
    pieces = {
        "count": (y * valid).sum(1),
        "fano": y[:, fano_bins].sum(1) * fano_ok,
    }
    flat = y.ravel()
    for key, rows in flash_rows.items():
        traces = (
            flat[rows].reshape(len(rows), -1, 10).mean(-1)
            if len(rows)
            else np.zeros((0, 16))
        )
        sums = np.zeros((n, traces.shape[1]))
        np.add.at(sums, rows[:, 0] // bins, traces)
        pieces[key] = sums
    for key, (a, b) in spans.items():
        width = b - a
        values = np.zeros((n, width))
        for row in range(n):
            lo, hi = max(a + offsets[key][row], 0), min(b + offsets[key][row], bins)
            if hi > lo:
                start = lo - offsets[key][row] - a
                values[row, start : start + hi - lo] = (y[row] * valid[row])[lo:hi]
        pieces["psth " + key] = values.reshape(n, -1, PSTH_MS).sum(-1)
    return scale, pieces


def unit_values(M, scale, pieces, shared) -> dict:
    """Each neural measure of one unit for the trial sets in rows of M (float)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"mean firing rate": (M @ pieces["count"]) / (M @ shared["bins"]) / scale}
        for key in FLASHES:
            count = M @ shared["flashes"][key]
            trace = (M @ pieces[key]) / count[:, None] / scale
            peak = window_peak(trace, CENTERS_MS) - trace[:, BASELINE].mean(-1)
            out[key] = np.where(count >= MIN_SET_FLASHES, peak, np.nan)
        ok = M @ shared["fano_ok"]
        m1 = (M @ pieces["fano"]) / ok
        m2 = (M @ pieces["fano"] ** 2) / ok
        out["Fano factor"] = (m2 - m1**2) * ok / (ok - 1) / m1
        for key in SPAN_KEYS:
            weight = M @ shared["psth weight " + key]
            curve = (M @ pieces["psth " + key]) / weight / scale
            curve[weight < MIN_COVERAGE * PSTH_MS * M.sum(1, keepdims=True)] = np.nan
            out["psth " + key] = curve
    return out


SPAN_KEYS = ("first flash", "center exit")


def percentile(value, reference):
    """Percentile (0 to 100) of a value among the random splits."""
    reference = reference[np.isfinite(reference)]
    if not np.isfinite(value) or not len(reference):
        return np.nan
    return float(100 * (np.mean(reference < value) + 0.5 * np.mean(reference == value)))


def inside(measure, pct):
    if not np.isfinite(pct):
        return None
    return bool(pct <= 95) if measure in ONE_SIDED else bool(2.5 <= pct <= 97.5)


def session(model: str, name: str) -> dict:
    root = OUT / model / name
    subject, stamp = name.split("_", 1)
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    n = len(trials)
    centers = prepared["relative_centers"]
    bins = len(centers)
    valid_flat = dmat._valid_bin_mask(prepared)
    valid = valid_flat.reshape(n, bins)
    with np.load(root / "stimulus_windows_me.npz") as saved:
        trial_split = saved["trial_split"].copy()
    order = np.random.default_rng(dmat.SPLIT_SEED).permutation(n)
    rule = np.full(n, 2)
    rule[order[: int(0.8 * n)]] = 1
    rule[order[: int(0.6 * n)]] = 0
    assert np.array_equal(rule, trial_split), (
        "60/20/20 labels differ from the seed rule"
    )
    units = pd.read_pickle(
        Path("figures/cache")
        / f"fetch_unit_table_subject-{subject}_session-{stamp}_unit_criteria_id-1_stability_param_id-0_include_metrics-False.pkl"
    ).set_index("unit_id")
    records = fit.load_unit_records(
        root / "all_fit_me/checkpoints", "unit_*_folds.json"
    )
    check_folds(prepared, records, units, valid_flat, n, bins)
    print(f"{name}: folds of {len(records)} units match the saved fit", flush=True)

    # Behavior, one value per trial.
    first = prepared["alignments"]
    entry = trials["center_entry_s"].to_numpy(float)
    leave = trials["center_exit_s"].to_numpy(float)
    response = trials["response_port_entry_s"].to_numpy(float)
    b = {
        "rate": trials["visual_stim_rate_hz"].to_numpy(float),
        "right": (trials["response"].to_numpy() == 1).astype(float),
        "rewarded": (trials["rewarded"].to_numpy() == 1).astype(float),
        "ifi": np.array(
            [np.diff(np.asarray(t, float)) for t in trials["stim_pulse_times_s"]],
            dtype=object,
        ),
        "pre-stimulus delay": first - entry,
        "first flash to exit": leave - first,
        "exit to response": response - leave,
        "trial number": trials["trial_num"].to_numpy(float),
    }

    # Flash windows of `checks`.
    port, _ = flash_windows(prepared, trials)
    port = {k: np.asarray(v) for k, v in port.items()}
    exit_rel = leave - first
    port = {
        k: v[centers[v[:, -1] % bins] < exit_rel[v[:, 0] // bins]]
        for k, v in port.items()
    }
    after, _ = flash_windows(prepared, trials, after_exit=True)
    after = {k: np.asarray(v) for k, v in after.items()}
    empty = np.empty((0, 160), int)
    flash_rows = {
        "first flash": port.get(np.inf, empty),
        "in-port flash": np.concatenate(
            [empty, *(v for k, v in port.items() if np.isfinite(k))]
        ),
        "in-port flash, IFI ≥ 200 ms": np.concatenate(
            [empty, *(v for k, v in port.items() if LONG_GAP_SLOTS <= k < np.inf)]
        ),
        "post-exit flash": np.concatenate([empty, *after.values()]),
        "post-exit flash, IFI ≥ 200 ms": np.concatenate(
            [empty, *(v for k, v in after.items() if k >= LONG_GAP_SLOTS)]
        ),
    }
    slot_rows = {
        **{f"in-port {k}": v for k, v in port.items()},
        **{f"post-exit {k}": v for k, v in after.items()},
    }
    step = centers[1] - centers[0]
    offsets = {
        "first flash": np.full(n, int(round(-centers[0] / step))),
        "center exit": np.round((exit_rel - centers[0]) / step).astype(int),
    }
    spans = {
        k: (int(round(SPAN[k][0] / step)), int(round(SPAN[k][1] / step)))
        for k in SPAN_KEYS
    }
    fano_bins = (centers >= FANO_S[0] - 1e-9) & (centers < FANO_S[1] - 1e-9)
    fano_ok = valid[:, fano_bins].all(1).astype(float)
    ones = np.ones((n, bins))
    _, weight_pieces = unit_pieces(
        ones, valid, prepared, {}, offsets, spans, fano_bins, fano_ok
    )
    shared = {
        "bins": valid.sum(1).astype(float),
        "fano_ok": fano_ok,
        "flashes": {
            k: np.bincount(v[:, 0] // bins, minlength=n).astype(float)
            for k, v in flash_rows.items()
        },
        **{"psth weight " + k: weight_pieces["psth " + k] for k in SPAN_KEYS},
    }

    # Comparisons and their random splits (one set per pool and size).
    comps = comparisons(n, trial_split)
    rng = np.random.default_rng([SEED, n])
    references = {}
    for held, fitted in comps.values():
        key = (tuple(np.flatnonzero(held | fitted)), int(held.sum()))
        if key not in references:
            references[key] = random_splits(held, fitted, rng)
    ref_of = {
        c: (tuple(np.flatnonzero(h | f)), int(h.sum())) for c, (h, f) in comps.items()
    }

    # Behavior.
    behavior, psy_params, failed = {}, {}, {}
    ref_behavior = {}
    for key, (H, F) in references.items():
        rows = [behavior_values(b, h, f) for h, f in zip(H, F, strict=True)]
        ref_behavior[key] = {m: np.array([r[0][m] for r in rows]) for m in BEHAVIOR}
        failed[key] = int(sum(r[1][0][2] is None or r[1][1][2] is None for r in rows))
    for c, (h, f) in comps.items():
        behavior[c], psy = behavior_values(b, h, f)
        psy_params[c] = {"held-out": psy[0][2], "fit": psy[1][2]}

    # Neural: per unit, the measures of every comparison and random split.
    comp_names = list(comps)
    Mc = np.vstack([np.stack([h, f]) for h, f in comps.values()]).astype(float)
    unit_ids, scales = [], []
    actual = {m: [] for m in (*NEURAL[:-2], *("psth " + k for k in SPAN_KEYS))}
    actual_sets = {m: [] for m in actual}
    scalars = [m for m in actual if not m.startswith("psth")]
    ref_diff = {key: {m: [] for m in scalars} for key in references}
    ref_sets = {key: {m: [] for m in scalars} for key in references}
    # PSTH differences: sums over units (and counts), for the population mean.
    ref_psth = {key: {k: [0.0, 0.0] for k in SPAN_KEYS} for key in references}
    drift = []
    blocks = np.array_split(np.arange(n), fit.CV_FOLDS)
    trial_num = b["trial number"]
    position = (trial_num - trial_num.min()) / (trial_num.max() - trial_num.min())
    for record in records:
        unit_id = int(record["unit_id"])
        spikes = np.asarray(units.loc[unit_id, "spike_times_s"], float)
        y = fit.build_unit_counts(prepared["alignments"], spikes).reshape(n, bins)
        scale, pieces = unit_pieces(
            y, valid, prepared, flash_rows, offsets, spans, fano_bins, fano_ok
        )
        unit_ids.append(unit_id)
        scales.append(scale / dmat.BINWIDTH_S)
        values = unit_values(Mc, scale, pieces, shared)
        for m in actual:
            pair = values[m].reshape(len(comps), 2, *values[m].shape[1:])
            actual_sets[m].append(pair)
            actual[m].append(pair[:, 0] - pair[:, 1])
        for key, (H, F) in references.items():
            vh = unit_values(H.astype(float), scale, pieces, shared)
            vf = unit_values(F.astype(float), scale, pieces, shared)
            for m in scalars:
                ref_diff[key][m].append(vh[m] - vf[m])
                ref_sets[key][m].append(np.stack([vh[m], vf[m]]))
            for k in SPAN_KEYS:
                diff = vh["psth " + k] - vf["psth " + k]
                ref_psth[key][k][0] += np.nan_to_num(diff)
                ref_psth[key][k][1] += np.isfinite(diff)
        # Drift: fixed-window firing rate ÷ mean against the trial number.
        ok = fano_ok.astype(bool)
        rate = pieces["fano"][ok] / fano_bins.sum() / scale
        rho, p = spearmanr(trial_num[ok], rate)
        slope = np.polyfit(position[ok], rate, 1)[0]
        block_rates = [
            pieces["fano"][rows][ok[rows]].sum()
            / (ok[rows].sum() * fano_bins.sum())
            / scale
            for rows in blocks
        ]
        drift.append(
            {
                "unit_id": unit_id,
                "spearman_rho": float(rho),
                "p": float(p),
                "change_over_session": float(slope),
                "block_rate": block_rates,
            }
        )
    actual = {m: np.array(v) for m, v in actual.items()}  # units x comps (x time)
    actual_sets = {m: np.array(v) for m, v in actual_sets.items()}  # units x comps x 2
    ref_diff = {k: {m: np.array(v) for m, v in d.items()} for k, d in ref_diff.items()}
    ref_sets = {k: {m: np.array(v) for m, v in d.items()} for k, d in ref_sets.items()}

    def rms(curve):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.sqrt(np.nanmean(curve**2, axis=-1))

    def psth_key(m):
        return "first flash" if "first" in m else "center exit"

    results = {}
    for ci, c in enumerate(comp_names):
        key = ref_of[c]
        entry = {}
        for m in BEHAVIOR:
            value, ref = behavior[c][m], ref_behavior[key][m]
            entry[m] = _row(m, value, ref)
        diff_c = {k: v[:, ci] for k, v in actual.items()}
        for m in NEURAL:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                if m.startswith("PSTH"):
                    k = psth_key(m)
                    value = rms(np.nanmean(diff_c["psth " + k], axis=0))
                    total, count = ref_psth[key][k]
                    with np.errstate(invalid="ignore"):
                        reference = rms(total / count)
                else:
                    value = np.nanmedian(diff_c[m])
                    reference = np.nanmedian(ref_diff[key][m], axis=0)
            entry[m] = _row(m, float(value), reference)
        units_out = {}
        for m in SCATTERS:
            held, fitted = actual_sets[m][:, ci, 0], actual_sets[m][:, ci, 1]
            rs = ref_sets[key][m]  # units x 2 x splits
            lo, hi = np.nanpercentile(ref_diff[key][m], [2.5, 97.5], axis=1)
            d = held - fitted
            if m == "mean firing rate":
                # ÷ mean, the two sets are complementary (r = -1): use spikes/s.
                hz = np.asarray(scales)
                held, fitted, rs = held * hz, fitted * hz, rs * hz[:, None, None]
            good = np.isfinite(held) & np.isfinite(fitted)
            r = float(np.corrcoef(held[good], fitted[good])[0, 1])
            ref_r = np.array(
                [
                    np.corrcoef(
                        *rs[np.isfinite(rs[:, 0, j]) & np.isfinite(rs[:, 1, j]), :, j].T
                    )[0, 1]
                    for j in range(N_RANDOM)
                ]
            )
            units_out[m] = {
                "held_out": held.tolist(),
                "fit": fitted.tolist(),
                "held_out_sd": np.nanstd(rs[:, 0], axis=1).tolist(),
                "fit_sd": np.nanstd(rs[:, 1], axis=1).tolist(),
                "correlation": r,
                "correlation_random_95": np.nanpercentile(ref_r, [2.5, 97.5]).tolist(),
                "mean_difference": float(np.nanmean(d)),
                "units_outside_own_95": int(np.sum(good & ((d < lo) | (d > hi)))),
                "units": int(good.sum()),
            }
        held_mask = comps[c][0]
        results[c] = {
            "held_out_trials": int(held_mask.sum()),
            "fit_trials": int(comps[c][1].sum()),
            "measures": entry,
            "units": units_out,
            "psychometric": psy_params[c],
            "held_out_flashes": {
                k: int(np.isin(v[:, 0] // bins, np.flatnonzero(held_mask)).sum())
                for k, v in {**flash_rows, **slot_rows}.items()
            },
            "psth": {k: actual[("psth " + k)][:, ci].tolist() for k in SPAN_KEYS},
            "psth_sets": {
                k: np.nanmean(actual_sets["psth " + k][:, ci], axis=0).tolist()
                for k in SPAN_KEYS
            },
        }
    rho = np.array([d["spearman_rho"] for d in drift])
    p = np.array([d["p"] for d in drift])
    change = np.array([d["change_over_session"] for d in drift])
    return {
        "session": name,
        "subject": subject,
        "trials": n,
        "units": len(unit_ids),
        "unit_ids": unit_ids,
        "mean_firing_rate_hz": scales,
        "fano_trials_left_out": int(n - fano_ok.sum()),
        "random_split_failed_psychometric_fits": {
            f"pool {len(k[0])} trials, held-out {k[1]}": v for k, v in failed.items()
        },
        "comparisons": results,
        "drift": {
            "units": drift,
            "fraction_p_below_0.05": float(np.mean(p < 0.05)),
            "fraction_positive_of_significant": float(np.mean(rho[p < 0.05] > 0))
            if (p < 0.05).any()
            else None,
            "median_rho": float(np.median(rho)),
            "median_abs_change_over_session": float(np.median(np.abs(change))),
            "fraction_abs_change_over_0.2": float(np.mean(np.abs(change) > 0.2)),
            "block_trial_numbers": [
                [int(trial_num[r[0]]), int(trial_num[r[-1]])] for r in blocks
            ],
        },
        "times": {
            k: (
                np.arange(*spans[k]).reshape(-1, PSTH_MS).mean(-1) * step + step / 2
            ).tolist()
            for k in SPAN_KEYS
        },
        "behavior_trials": {
            "rate": b["rate"].tolist(),
            "right": b["right"].tolist(),
            "trial_number": trial_num.tolist(),
            "first_flash_to_exit": b["first flash to exit"].tolist(),
        },
    }


def _row(m, value, reference):
    pct = percentile(value, np.asarray(reference, float))
    lo, hi = (
        np.nanpercentile(reference, [2.5, 97.5])
        if np.isfinite(reference).any()
        else (np.nan, np.nan)
    )
    return {
        "difference": None if not np.isfinite(value) else float(value),
        "random_95": [float(lo), float(hi)],
        "random_95th": float(np.nanpercentile(reference, 95))
        if np.isfinite(reference).any()
        else None,
        "percentile": pct,
        "inside": inside(m, pct),
        "random_failed": int(np.sum(~np.isfinite(reference))),
    }


def table(data) -> list[dict]:
    """Per session and measure: folds inside the random range and the largest deviation."""
    rows = []
    for d in data:
        comps = d["comparisons"]
        folds = [c for c in comps if c.startswith("fold")]
        for m in (*BEHAVIOR, *NEURAL):
            ins = [comps[c]["measures"][m]["inside"] for c in folds]
            worst = max(
                (
                    c
                    for c in folds
                    if np.isfinite(comps[c]["measures"][m]["percentile"])
                ),
                key=lambda c: abs(
                    comps[c]["measures"][m]["percentile"]
                    - (0 if m in ONE_SIDED else 50)
                ),
                default=None,
            )
            rows.append(
                {
                    "session": d["session"],
                    "measure": m,
                    "trials_held_out_per_fold": "/".join(
                        sorted({str(comps[c]["held_out_trials"]) for c in folds})
                    ),
                    "trials_test_validation_train": f"{comps['test vs train+validation']['held_out_trials']}/"
                    f"{comps['validation vs train']['held_out_trials']}/{comps['validation vs train']['fit_trials']}",
                    "folds_inside": sum(bool(i) for i in ins),
                    "folds_with_value": sum(i is not None for i in ins),
                    "folds_inside_fraction": sum(bool(i) for i in ins)
                    / max(1, sum(i is not None for i in ins)),
                    "largest_deviation_fold": worst,
                    "largest_deviation_percentile": None
                    if worst is None
                    else round(comps[worst]["measures"][m]["percentile"], 1),
                    "largest_deviation_difference": None
                    if worst is None
                    else comps[worst]["measures"][m]["difference"],
                    "test_inside": comps["test vs train+validation"]["measures"][m][
                        "inside"
                    ],
                    "validation_inside": comps["validation vs train"]["measures"][m][
                        "inside"
                    ],
                }
            )
    return rows


def percentile_panel(axis, d, measures):
    comps = d["comparisons"]
    folds = [c for c in comps if c.startswith("fold")]
    for row, m in enumerate(measures):
        y = len(measures) - 1 - row
        lo, hi = (0, 95) if m in ONE_SIDED else (2.5, 97.5)
        axis.barh(
            y, hi - lo, left=lo, height=0.7, color=REFERENCE_COLOR, alpha=0.35, lw=0
        )
        pcts = np.array([comps[c]["measures"][m]["percentile"] for c in folds], float)
        jitter = np.linspace(-0.22, 0.22, len(folds))
        axis.plot(pcts, y + jitter, "o", ms=3.5, color=HELD_COLOR, mew=0)
        axis.plot(
            comps["test vs train+validation"]["measures"][m]["percentile"],
            y,
            "D",
            ms=4.5,
            color=OBSERVED_COLOR,
            mfc="white",
            mew=1,
        )
        axis.plot(
            comps["validation vs train"]["measures"][m]["percentile"],
            y,
            "s",
            ms=4.5,
            color=OBSERVED_COLOR,
            mfc=OBSERVED_COLOR,
            mew=0,
        )
    axis.set_yticks(range(len(measures)), list(measures)[::-1])
    axis.set(
        xlim=(0, 100),
        ylim=(-0.7, len(measures) - 0.3),
        xlabel="percentile of held-out − fit among random splits",
    )
    axis.set_xticks([0, 25, 50, 75, 100])
    top = len(measures) - 0.3
    axis.text(101, top - 0.2, "each fold", color=HELD_COLOR, fontsize=7, va="top")
    axis.text(
        101,
        top - 1.0,
        "◇ 60/20/20 test vs\n   train+validation",
        color=OBSERVED_COLOR,
        fontsize=7,
        va="top",
    )
    axis.text(
        101,
        top - 2.6,
        "■ validation vs train",
        color=OBSERVED_COLOR,
        fontsize=7,
        va="top",
    )
    axis.text(
        101,
        top - 3.4,
        "random splits:\ncentral 95%\n(KS, RMS: < 95th)",
        color="0.45",
        fontsize=7,
        va="top",
    )


def plot_behavior(d):
    from fit_psychometric import cumulative_gaussian

    comps = d["comparisons"]
    folds = [c for c in comps if c.startswith("fold")]
    fig = plt.figure(figsize=(9.5, 7.2), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.25))
    a, bx, c = (fig.add_subplot(grid[0, i]) for i in range(3))
    e = fig.add_subplot(grid[1, :2])
    hz = np.linspace(-9, 9, 200)
    for f in folds:
        for which, color in (("fit", OBSERVED_COLOR), ("held-out", HELD_COLOR)):
            params = comps[f]["psychometric"][which]
            if params is not None:
                a.plot(
                    stimulus_strength(hz + CATEGORY_BOUNDARY_HZ),
                    cumulative_gaussian(*params, hz),
                    color=color,
                    lw=0.8,
                    alpha=0.8,
                )
    a.set(
        xlabel="stimulus strength",
        ylabel="fraction of right choices",
        ylim=(0, 1),
        xlim=(-1.15, 1.15),
        xticks=(-1, 0, 1),
    )
    failed = sum(comps[f]["psychometric"]["held-out"] is None for f in folds)
    a.text(
        0.03,
        0.97,
        "fit trials",
        color=OBSERVED_COLOR,
        transform=a.transAxes,
        va="top",
        fontsize=7,
    )
    a.text(
        0.03,
        0.89,
        "held-out trials" + (f"\n({failed} folds: no fit)" if failed else ""),
        color=HELD_COLOR,
        transform=a.transAxes,
        va="top",
        fontsize=7,
    )
    # b: time from the first flash to the exit, c: trial numbers of each held-out set.
    rate = np.array(d["behavior_trials"]["rate"])
    trial_number = np.array(d["behavior_trials"]["trial_number"])
    hold = np.sort(np.array(d["behavior_trials"]["first_flash_to_exit"]))
    n = len(rate)
    folds_of = fit.trial_folds(n, fit.CV_FOLDS, fit.CV_SEED)
    times = np.array(d["behavior_trials"]["first_flash_to_exit"])
    for k in range(fit.CV_FOLDS):
        held = np.sort(times[folds_of == k])
        bx.step(
            held,
            np.arange(1, len(held) + 1) / len(held),
            where="post",
            color=HELD_COLOR,
            lw=0.7,
            alpha=0.8,
        )
    bx.step(hold, np.arange(1, n + 1) / n, where="post", color=OBSERVED_COLOR, lw=1.6)
    bx.text(
        0.97,
        0.30,
        "all trials",
        color=OBSERVED_COLOR,
        transform=bx.transAxes,
        ha="right",
        fontsize=7,
    )
    bx.text(
        0.97,
        0.20,
        "held-out trials,\neach fold",
        color=HELD_COLOR,
        transform=bx.transAxes,
        ha="right",
        va="top",
        fontsize=7,
    )
    bx.set(
        xlabel="first flash to center exit (s)",
        ylabel="fraction of trials",
        ylim=(0, 1.02),
    )
    for k in range(fit.CV_FOLDS):
        c.plot(
            trial_number[folds_of == k],
            np.full((folds_of == k).sum(), k + 1),
            "|",
            color=HELD_COLOR,
            ms=5,
        )
    with np.load(OUT / MODEL / d["session"] / "stimulus_windows_me.npz") as saved:
        split = saved["trial_split"]
    c.plot(
        trial_number[split == 2],
        np.full((split == 2).sum(), 11.5),
        "|",
        color=OBSERVED_COLOR,
        ms=5,
    )
    c.plot(
        trial_number[split == 1],
        np.full((split == 1).sum(), 12.5),
        "|",
        color="0.45",
        ms=5,
    )
    c.set_yticks(
        [*range(1, 11), 11.5, 12.5],
        [*(f"fold {k}" for k in range(1, 11)), "test", "validation"],
        fontsize=6.5,
    )
    c.set(xlabel="trial number in the session", ylim=(0.3, 13.2))
    c.invert_yaxis()
    c.set_ylabel("held-out trials")
    percentile_panel(e, d, BEHAVIOR)
    label_panels([a, bx, c, e], x=-0.12)
    return fig


def scatter(axis, u, m, marker):
    held, fitted = np.array(u["held_out"], float), np.array(u["fit"], float)
    hs, fs = np.array(u["held_out_sd"], float), np.array(u["fit_sd"], float)
    good = np.isfinite(held) & np.isfinite(fitted)
    axis.errorbar(
        fitted[good],
        held[good],
        xerr=fs[good],
        yerr=hs[good],
        fmt="none",
        ecolor=HELD_COLOR,
        alpha=0.12,
        lw=0.6,
    )
    axis.plot(
        fitted[good], held[good], marker, ms=2.5, color=HELD_COLOR, alpha=0.5, mew=0
    )
    if not good.any():
        axis.text(0.5, 0.5, "too few flashes", transform=axis.transAxes, ha="center")
        return
    both = np.concatenate([held[good], fitted[good]])
    lo, hi = np.min(both), np.max(both)
    if m == "mean firing rate":
        lims = (lo / 1.3, hi * 1.3)
        axis.set(xscale="log", yscale="log")
    else:
        pad = 0.05 * (hi - lo)
        lims = (lo - pad, hi + pad)
    axis.plot(lims, lims, color=REFERENCE_COLOR, ls="--", lw=0.8)
    axis.set(xlim=lims, ylim=lims, aspect="equal")
    unit = {"mean firing rate": " (spikes/s)", "Fano factor": ""}.get(m, " (÷ mean)")
    name = m if m in ("mean firing rate", "Fano factor") else f"{m} response"
    axis.set_xlabel(f"{name}, fit trials{unit}", fontsize=7)
    axis.set_ylabel(f"held-out trials{unit}", fontsize=7)


def plot_neural(d):
    comps = d["comparisons"]
    folds = [c for c in comps if c.startswith("fold")]
    marker = mouse_marker(d["subject"])
    fig = plt.figure(figsize=(11, 9.6), layout="constrained")
    grid = fig.add_gridspec(3, 4)
    axes = [fig.add_subplot(grid[0, i]) for i in range(4)]
    axes += [fig.add_subplot(grid[1, i]) for i in range(4)]
    pct_axis = fig.add_subplot(grid[2, :3])
    rho_axis = fig.add_subplot(grid[2, 3])
    # a, b: PSTH of the held-out and the fit trials of each fold.
    for axis, key in zip(axes[:2], SPAN_KEYS, strict=True):
        t = np.array(d["times"][key])
        for f in folds:
            held, fitted = np.array(comps[f]["psth_sets"][key], float)
            axis.plot(t, held, color=HELD_COLOR, lw=0.6, alpha=0.6)
        for f in folds:  # the fit trials on top: they overlap
            fitted = np.array(comps[f]["psth_sets"][key], float)[1]
            axis.plot(t, fitted, color=OBSERVED_COLOR, lw=0.8)
        axis.axvline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
        axis.set(
            xlabel=f"time from {key} (s)", ylabel="firing rate ÷ mean (mean over units)"
        )
        axis.text(
            0.0,
            1.02,
            "fit trials",
            color=OBSERVED_COLOR,
            transform=axis.transAxes,
            va="bottom",
            fontsize=7,
        )
        axis.text(
            0.35,
            1.02,
            "held-out trials (each fold)",
            color=HELD_COLOR,
            transform=axis.transAxes,
            va="bottom",
            fontsize=7,
        )
    # c to g: unit scatters, all folds.
    for axis, m in zip(axes[2:7], SCATTERS, strict=True):
        pooled = {
            k: np.concatenate([comps[f]["units"][m][k] for f in folds])
            for k in ("held_out", "fit", "held_out_sd", "fit_sd")
        }
        scatter(axis, pooled, m, marker)
        rs = [comps[f]["units"][m]["correlation"] for f in folds]
        md = [comps[f]["units"][m]["mean_difference"] for f in folds]
        out = sum(comps[f]["units"][m]["units_outside_own_95"] for f in folds)
        tot = sum(comps[f]["units"][m]["units"] for f in folds)
        axis.text(
            1.0,
            1.02,
            f"r = {np.min(rs):.2f} to {np.max(rs):.2f}\nmean diff. {np.mean(md):+.3f}\n"
            f"{100 * out / tot:.0f}% outside own 95%",
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.5,
        )
    # h: drift.
    drift = d["drift"]
    blocks = np.array([u["block_rate"] for u in drift["units"]])
    x = np.arange(1, blocks.shape[1] + 1)
    mean = np.nanmean(blocks, 0)
    sem = np.nanstd(blocks, 0, ddof=1) / np.sqrt(len(blocks))
    h = axes[7]
    h.fill_between(x, mean - sem, mean + sem, color=OBSERVED_COLOR, alpha=0.2, lw=0)
    h.plot(x, mean, "o-", color=OBSERVED_COLOR, ms=3)
    h.axhline(1, color=REFERENCE_COLOR, ls="--", lw=0.8)
    h.set(
        xlabel="block of adjacent trials (session order)",
        ylabel="firing rate ÷ mean, −0.5 to 0.5 s",
        xticks=x,
    )
    pct_axis_measures = NEURAL
    percentile_panel(pct_axis, d, pct_axis_measures)
    rho = np.array([u["spearman_rho"] for u in drift["units"]])
    p = np.array([u["p"] for u in drift["units"]])
    bins = np.linspace(-1, 1, 21)
    rho_axis.hist(rho[p >= 0.05], bins, color=REFERENCE_COLOR)
    rho_axis.hist(
        rho[p < 0.05],
        bins,
        color=OBSERVED_COLOR,
        bottom=np.histogram(rho[p >= 0.05], bins)[0],
    )
    rho_axis.set(xlabel="Spearman ρ, firing rate vs trial number", ylabel="units")
    rho_axis.text(
        0.03,
        0.97,
        f"p < 0.05: {100 * np.mean(p < 0.05):.0f}% of units",
        color=OBSERVED_COLOR,
        transform=rho_axis.transAxes,
        va="top",
        fontsize=7,
    )
    rho_axis.text(
        0.03,
        0.89,
        "p ≥ 0.05",
        color="0.45",
        transform=rho_axis.transAxes,
        va="top",
        fontsize=7,
    )
    label_panels([*axes, pct_axis, rho_axis], x=-0.18)
    return fig


MODEL = os.environ.get("THESIS_GLM_MODEL", "M5")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--png", type=Path, help="also write PNG copies here")
    parser.add_argument("--sessions", nargs="*", default=list(SESSIONS))
    parser.add_argument("--replot", action="store_true", help="plot the saved JSON")
    args = parser.parse_args()
    if dmat.MODEL != MODEL:
        raise SystemExit(
            "Set THESIS_GLM_MODEL (the folds are those of that model's fit)."
        )
    out = OUT / MODEL / "split_check.json"
    if args.replot:
        data = json.loads(out.read_text())
    else:
        data = [session(MODEL, name) for name in args.sessions]
        out.write_text(json.dumps(data, allow_nan=True, default=float))
    rows = table(data)
    with (OUT / MODEL / "split_check_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with plt.rc_context(FIGURE_STYLE):
        for d in data:
            for kind, make in (("behavior", plot_behavior), ("neural", plot_neural)):
                fig = make(d)
                stem = f"split_check_{d['subject']}_{kind}"
                if args.png:
                    args.png.mkdir(parents=True, exist_ok=True)
                    fig.savefig(args.png / f"{stem}.png", dpi=130, bbox_inches="tight")
                print(save_figure(fig, OUT / MODEL / stem))
    for r in rows:
        print(
            f"{r['session'][:6]} {r['measure']:32s} {r['folds_inside']}/{r['folds_with_value']}"
            f"  worst {r['largest_deviation_fold']} pct {r['largest_deviation_percentile']}"
            f"  test {r['test_inside']} val {r['validation_inside']}"
        )


if __name__ == "__main__":
    main()
