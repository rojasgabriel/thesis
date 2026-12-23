"""How does the flash response depend on the time since the last flash?

Question (adaptation plan, steps 2 and 3, Gabriel 2026-12-19; a test for Anne
and Alex, not part of the model): the response to a flash is larger after a
longer IFI. Without a formula, how does the response scale with the IFI
(step 2)? Does the flash history before the last IFI matter (one weight for
each earlier flash, the form of Williamson et al., 2016)? Does a depression
model explain the curve (step 3)?

Design: the model (M5: its 50 columns, with the three flash kernels) plus one
added flash kernel for each period (later in-port flashes, post-exit flashes;
8 raised-cosine columns each, 0 to 150 ms, the basis of the flash kernels).
The first flash of a trial gets no added kernel. The added kernel of a flash is
multiplied by the scale of that flash. Shapes of the scale:

- `model`: no added kernel.
- `saturating`: 1 - exp(-IFI / 120 ms) (the December fits).
- `linear`: min(IFI, 300 ms) / 300 ms (job 10397).
- `free` (step 2): one free value for each IFI bin of the last IFI: 40, 80,
  120, 160, 200-240 and >= 280 ms (IFI on the 40 ms grid of the task; 200 and
  240 ms are one bin because a session has as few as 6 post-exit flashes at
  200 ms). One curve for each session, period and fold, shared by all units of
  the session: one unit has too few flashes in each bin for a curve of its own.
- `lags`: scale = sum of one weight for each earlier flash of the trial at a
  lag of 40, 80, ..., 280 ms (+-20 ms) before the flash. One set of weights for
  each session, period and fold, shared by the units.
- `depression` (step 3): each flash uses a fraction U of a resource that
  recovers to 1 with time constant tau; the scale of a flash is the resource
  at its onset. The resource is 1 at the first flash of the trial and the whole
  modeled flash train is used: R(n+1) = 1 - (1 - (1 - U) R(n)) exp(-IFI / tau).
  With U = 1, R = 1 - exp(-IFI / tau): the saturating form. One (U, tau) for
  each session and fold, the same for both periods. Grid: U 0.1 to 1, tau 50
  to 1600 ms; each fold selects the grid point with the best penalized
  likelihood on its own training trials, and the held-out likelihood of every
  grid point is saved (the profile). The kernel of the later flashes stays
  free, so the response is K_later + K_added x R, not K x R: U and tau are
  identified only by the shape of R over the flashes, and U is not a literal
  release fraction.

Identifiability: kernel x scale is bilinear. In each period the scale is
normalized over the later flashes of that period in the session: mean 0, SD 1.
The mean goes to the kernel of the period and the size to the added kernel, so
only the shape of the scale is fitted. The sign is set so that the mean scale
at >= 280 ms is above the mean scale at 40 ms. Each added column is divided by
a fixed factor (its SD over the valid bins with the saturating scale), so the
penalty has the same meaning for every shape.

Fit: Poisson GLM with the exponential link and the objective of
`fit.fit_poisson_at_alpha` (mean negative log likelihood + alpha / 2 |w|^2, no
penalty on the intercept). The penalty of each unit and fold is the one that
the December saturating fit (one kernel for each period) chose on the inner
trials of that fold, the same for every shape. The weights of each unit are
solved by Newton's method; a shared scale by a saddle-free Newton method on the likelihood
profiled over the weights of all units, inside the normalization. Folds,
trials, valid bins, units and exclusions are those of `fit.py`; the scale is
fitted on the training trials of each fold, so the held-out trials are clean.
Spike history: the 10 columns of the model, z-scored on the training trials of
the fold.

Output for each unit and shape: the weights and held-out log likelihood of
each fold, and the flash-aligned observed and held-out predicted firing rate
(÷ the unit's mean) in 10 ms bins from -40 to 120 ms, for each period and
group (>= 15 flashes): by last IFI (the windows of
`results/flash_gap_gain/predict.py`, 200 and 240 ms merged; the first flash of
a trial as the pre-stimulus reference), and at a last IFI of 80, 120 or 160 ms
by the IFI before it (short: 40 ms; long: >= 120 ms). Sampling unit: the
unit; figures average the units of each mouse, then the mice.

    THESIS_GLM_MODEL=M5 uv run python -m thesis.ephys.analyses.glm.ifi_scale \\
        {free,lags,depression} --session S --alphas DECEMBER_DIR --output OUT
    ... placement --session S --alphas DECEMBER_DIR  (added columns = December)
    ... check --session S --alphas DECEMBER_DIR      (repeats December fits)
    ... simulate --session S --alphas DECEMBER_DIR --gain G --start SHAPE
"""

from __future__ import annotations

import argparse
import ast
import json
import multiprocessing
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sparse
from scipy.linalg import cho_factor, cho_solve, null_space
from scipy.special import xlogy

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import dmat, fit
from thesis.ephys.analyses.glm.models import OUT

MODEL = "M5"
SLOT_S = 0.04
IFI_BINS = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 4}  # slot: bin; 7 or more: bin 5
IFI_LABELS = ("40", "80", "120", "160", "200-240", ">=280")
LAGS = range(1, 8)  # earlier flashes 40 to 280 ms before
SATURATING_TAU_S = 0.12
LINEAR_S = 0.3
GRID_U = (0.1, 0.25, 0.5, 0.75, 1.0)
GRID_TAU_S = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
MIN_FLASHES = 15
MAX_STEP = 0.5  # largest change of a shared scale in one iteration (SD units)
TRACE_MS = np.arange(-40, 120)
BASE_COLUMNS = 50
PERIODS = ("in-port", "post-exit")
_W: dict = {}  # the session; filled before the workers fork


def trial_flashes(trials) -> tuple[np.ndarray, np.ndarray]:
    """Return the time and trial of each modeled flash (order of `flash_events`)."""
    times, rows = [], []
    for row, (flashes, entry, response) in enumerate(
        zip(
            trials["stim_pulse_times_s"],
            trials["center_entry_s"],
            trials["response_port_entry_s"],
            strict=True,
        )
    ):
        flashes = np.asarray(flashes, dtype=float)
        modeled = flashes[(flashes >= entry) & (flashes <= response)]
        times.append(modeled)
        rows.append(np.full(len(modeled), row))
    times, rows = np.concatenate(times), np.concatenate(rows)
    if not np.array_equal(times, dmat.flash_events(trials)):
        raise ValueError("Flash order differs from dmat.flash_events.")
    return times, rows


def depression(times, rows, u: float, tau: float) -> np.ndarray:
    """Return the resource at the onset of each flash; 1 at the first of a trial."""
    out = np.empty(len(times))
    for row in np.unique(rows):
        index = np.flatnonzero(rows == row)
        resource = 1.0
        for n, i in enumerate(index):
            if n:
                gap = times[i] - times[index[n - 1]]
                resource = 1 - (1 - (1 - u) * resource) * np.exp(-gap / tau)
            out[i] = resource
    return out


def lag_counts(times, rows) -> np.ndarray:
    """Return, for each flash, the number of earlier flashes at each lag of `LAGS`."""
    out = np.zeros((len(times), len(LAGS)))
    for row in np.unique(rows):
        index = np.flatnonzero(rows == row)
        t = times[index]
        lag = np.rint((t[:, None] - t[None]) / SLOT_S)
        for j, k in enumerate(LAGS):
            out[index, j] = ((lag == k) & (t[:, None] > t[None])).sum(1)
    return out


def trace_windows(prepared, trials) -> dict:
    """Return the grid rows of the flash windows of each group (see the docstring)."""
    centers = prepared["relative_centers"]
    n_bins = len(centers)
    valid = dmat._valid_bin_mask(prepared).reshape(len(trials), -1)
    out: dict = {}
    for row, (_, trial) in enumerate(trials.iterrows()):
        times = np.asarray(trial["stim_pulse_times_s"], dtype=float)
        gaps = np.diff(times, prepend=-np.inf)
        before = np.concatenate([[np.inf], gaps[:-1]])
        leave = trial["center_exit_s"] - prepared["alignments"][row]
        for t, gap, prior in zip(times, gaps, before, strict=True):
            after = bool(t >= trial["center_exit_s"])
            start = t - prepared["alignments"][row] - centers[0]
            columns = int(np.rint(start / dmat.BINWIDTH_S)) + TRACE_MS
            if columns[0] < 0 or columns[-1] >= n_bins:
                continue
            if not valid[row, columns].all():
                continue
            if not after and centers[columns[-1]] >= leave:
                continue
            slot = round(gap / SLOT_S) if np.isfinite(gap) else np.inf
            key = float(min(slot, 7)) if np.isfinite(slot) else np.inf
            key = 5.0 if key in (5.0, 6.0) else key
            grid_rows = row * n_bins + columns
            out.setdefault((after, key), []).append(grid_rows)
            if slot in (2, 3, 4) and np.isfinite(prior):
                previous = round(prior / SLOT_S)
                group = "short" if previous == 1 else "long" if previous >= 3 else None
                if group:
                    out.setdefault((after, key, group), []).append(grid_rows)
    return {k: np.asarray(v) for k, v in out.items() if len(v) >= MIN_FLASHES}


def setup(name: str, common_path: Path | None = None) -> dict:
    """Load the session: design, folds, flashes and the sparse flash bases."""
    root = OUT / MODEL / name
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    centers = prepared["relative_centers"]
    n_trials, n_bins = len(trials), len(centers)
    valid = dmat._valid_bin_mask(prepared)
    parts = fit.cross_validation_partitions(n_trials, n_bins, valid)
    common = np.load(common_path or root / "common_design_me.npy", allow_pickle=False)
    times, rows = trial_flashes(trials)
    gaps = dmat.flash_gaps(trials)
    after = dmat.flash_after_exit(trials).astype(bool)
    later = np.isfinite(gaps)
    basis = dmat.task_temporal_bases()[dmat.FLASH_POST_EXIT].basis  # lags x 8
    start = np.rint(
        (times - prepared["alignments"][rows] - centers[0]) / dmat.BINWIDTH_S
    ).astype(int)
    flashes, bases = {}, {}
    for p, period in enumerate(PERIODS):
        index = np.flatnonzero(later & (after == bool(p)))
        flashes[period] = index
        at = start[index, None] + np.arange(len(basis))[None]
        keep = (at >= 0) & (at < n_bins)
        r = (rows[index, None] * n_bins + at)[keep]
        c = np.broadcast_to(np.arange(len(index))[:, None], at.shape)[keep]
        bases[period] = [
            sparse.csr_matrix(
                (np.broadcast_to(basis[:, k], at.shape)[keep], (r, c)),
                shape=(n_trials * n_bins, len(index)),
            )
            for k in range(basis.shape[1])
        ]
    slots = np.rint(np.where(later, gaps, 0) / SLOT_S).astype(int)
    session = dict(
        name=name,
        prepared=prepared,
        trials=trials,
        valid=valid,
        parts=parts,
        common=np.asarray(common, dtype=np.float64),
        times=times,
        rows=rows,
        gaps=gaps,
        flashes=flashes,
        bases=bases,
        ifi_bin=np.where(later, [IFI_BINS.get(s, 5) for s in slots], -1),
        lags=lag_counts(times, rows),
        windows=trace_windows(prepared, trials),
    )
    saturating = normalized(session, "saturating")
    session["factors"] = {
        p: np.array([(b @ saturating[p])[valid].std() for b in bases[p]])
        for p in PERIODS
    }
    session["folds"] = []
    for part in parts:
        fit_rows, test_rows = np.flatnonzero(part["fit"]), np.flatnonzero(part["test"])
        session["folds"].append(
            dict(
                fit=fit_rows,
                test=test_rows,
                bases={p: [b[fit_rows] for b in bases[p]] for p in PERIODS},
                bases_test={p: [b[test_rows] for b in bases[p]] for p in PERIODS},
            )
        )
    return session


def raw_scale(session: dict, shape: str, u=None, tau=None) -> np.ndarray:
    """Return the scale of every flash for a fixed shape (before normalization)."""
    gaps = session["gaps"]
    if shape == "saturating":
        return 1 - np.exp(-gaps / SATURATING_TAU_S)
    if shape == "linear":
        return np.minimum(gaps, LINEAR_S) / LINEAR_S
    if shape == "depression":
        return depression(session["times"], session["rows"], u, tau)
    raise ValueError(shape)


def normalized(session: dict, shape: str, **kwargs) -> dict:
    """Return the scale of the later flashes of each period: mean 0, SD 1."""
    value = raw_scale(session, shape, **kwargs)
    out = {}
    for period, index in session["flashes"].items():
        v = value[index]
        out[period] = (v - v.mean()) / v.std()
    return out


def features(session: dict, kind: str) -> dict:
    """Return the centered features of a shared scale, for each period.

    `free`: one indicator for each IFI bin but the first (40 ms is the
    reference); `lags`: the number of earlier flashes at each lag.
    """
    out = {}
    for period, index in session["flashes"].items():
        if kind == "free":
            f = np.eye(len(IFI_LABELS))[session["ifi_bin"][index]][:, 1:]
        else:
            f = session["lags"][index]
        out[period] = f - f.mean(0)
    return out


def added_columns(bases: dict, scale: dict | None) -> np.ndarray:
    """Return the 16 added columns (or none) for a scale of each period."""
    if scale is None:
        return np.empty((bases[PERIODS[0]][0].shape[0], 0))
    return np.column_stack(
        [
            (b @ scale[p]) / _W["factors"][p][k]
            for p in PERIODS
            for k, b in enumerate(bases[p])
        ]
    )


def objective(x, y, w, alpha):
    eta = x @ w
    mu = np.exp(eta)
    return mu, float(np.mean(mu - y * eta) + alpha / 2 * (w[1:] @ w[1:]))


def newton(x, y, w, alpha, tol=1e-10, max_iter=50):
    """Minimize mean(mu - y eta) + alpha / 2 |w[1:]|^2 (exponential link)."""
    n = len(y)
    penalty = np.full(len(w), alpha)
    penalty[0] = 0.0
    mu, value = objective(x, y, w, alpha)
    for _ in range(max_iter):
        gradient = x.T @ (mu - y) / n + penalty * w
        hessian = (x * mu[:, None]).T @ x / n
        hessian[np.diag_indices_from(hessian)] += penalty
        factor = cho_factor(hessian)
        step = cho_solve(factor, gradient)
        decrement = gradient @ step
        if decrement < tol:
            break
        t = 1.0
        while True:
            trial = w - t * step
            mu_t, value_t = objective(x, y, trial, alpha)
            if value_t <= value - 1e-4 * t * decrement or t < 1e-8:
                break
            t /= 2
        w, mu, value = trial, mu_t, value_t
    return w, mu, value, factor


def unit_task(job: dict) -> dict:
    """Fit one unit in every fold for the given scales; see `Session.run_pass`."""
    unit = _W["units"][job["unit"]]
    alignments = _W["prepared"]["alignments"]
    spikes = np.asarray(unit["spike_times"], dtype=float)
    y_all = job.get("counts")
    if y_all is None:
        y_all = fit.build_unit_counts(alignments, spikes)
    history = dmat.build_unit_history(alignments, spikes)
    columns = job["columns"]
    out = {}
    mu_all = np.full(len(y_all), np.nan)
    for fold, state in job["folds"].items():
        rows = _W["folds"][fold]
        z = dmat.training_zscore(history, _W["parts"][fold]["fit"])[0]
        scale = state["scale"]
        x = np.column_stack(
            [
                np.ones(len(rows["fit"])),
                _W["common"][rows["fit"], :columns],
                z[rows["fit"]],
                added_columns(rows["bases"], scale),
            ]
        )
        y = y_all[rows["fit"]]
        w = state.get("w")
        if w is None:
            w = np.zeros(x.shape[1])
            w[0] = np.log(y.mean())
        w, mu, value, factor = newton(x, y, w, state["alpha"])
        result = {"w": w, "objective": value}
        if state.get("features") is not None:  # pieces of the shared step
            r = mu - y
            n = len(y)
            first = x.shape[1] - 16
            blocks, cross = [], []
            for p, period in enumerate(PERIODS):
                f = state["features"][period]
                g = w[first + 8 * p : first + 8 * (p + 1)]
                c = _W["factors"][period]
                fb = [b @ f for b in rows["bases"][period]]
                blocks.append(sum(gk / ck * m for gk, ck, m in zip(g, c, fb)))
                cross.append(np.stack([m.T @ r / ck / n for m, ck in zip(fb, c)]))
            d = np.column_stack(blocks)
            h_ws = x.T @ (d * mu[:, None]) / n
            q = cross[0].shape[1]
            h_ws[first : first + 8, :q] += cross[0]
            h_ws[first + 8 : first + 16, q:] += cross[1]
            h_ss = d.T @ (d * mu[:, None]) / n
            result["schur"] = h_ss - h_ws.T @ cho_solve(factor, h_ws)
            result["gradient"] = d.T @ r / n  # the gradient in w is 0 after Newton
        if job.get("score"):
            xt = np.column_stack(
                [
                    np.ones(len(rows["test"])),
                    _W["common"][rows["test"], :columns],
                    z[rows["test"]],
                    added_columns(rows["bases_test"], scale),
                ]
            )
            yt = y_all[rows["test"]]
            mu_t = np.exp(xt @ w)
            mu_all[rows["test"]] = mu_t
            null = y.mean()
            result["test"] = {
                "loglik": float(np.sum(xlogy(yt, mu_t) - mu_t)),
                "null": float(np.sum(xlogy(yt, null) - null)),
                "spikes": float(yt.sum()),
                "mean_nll": float(np.mean(mu_t - xlogy(yt, mu_t))),
            }
        out[fold] = result
    record = {"unit": job["unit"], "folds": out}
    if job.get("traces"):
        record |= unit_traces(y_all, mu_all)
    return record


def unit_traces(y_all, mu_all) -> dict:
    """Observed and held-out predicted traces of each window group (÷ mean rate)."""
    valid = _W["valid"]
    if not np.isfinite(mu_all[valid]).all():
        return {}
    rate = y_all[valid].mean()
    both = np.column_stack([y_all, mu_all]) / rate
    return {
        "rate_hz": rate / dmat.BINWIDTH_S,
        "traces": {
            k: both[r].mean(0).reshape(len(TRACE_MS) // 10, 10, 2).mean(1)
            for k, r in _W["windows"].items()
        },
    }


def trace_task(job: dict) -> dict:
    """Held-out traces of one unit from saved weights and scales (no fit)."""
    unit = _W["units"][job["unit"]]
    alignments = _W["prepared"]["alignments"]
    spikes = np.asarray(unit["spike_times"], dtype=float)
    y_all = fit.build_unit_counts(alignments, spikes)
    history = dmat.build_unit_history(alignments, spikes)
    mu_all = np.full(len(y_all), np.nan)
    for fold, (w, scale) in job["folds"].items():
        rows = _W["folds"][fold]
        z = dmat.training_zscore(history, _W["parts"][fold]["fit"])[0]
        xt = np.column_stack(
            [
                np.ones(len(rows["test"])),
                _W["common"][rows["test"], : job["columns"]],
                z[rows["test"]],
                added_columns(rows["bases_test"], scale),
            ]
        )
        mu_all[rows["test"]] = np.exp(xt @ w)
    scored = np.isfinite(mu_all)
    loglik = float(np.sum(xlogy(y_all[scored], mu_all[scored]) - mu_all[scored]))
    return unit_traces(y_all, mu_all) | {"retrace_loglik": loglik}


def retrace(name, alphas, fits: Path, output: Path, workers) -> None:
    """Recompute the traces of every saved shape with the current window groups."""
    s = Session(name, alphas, workers)
    output.mkdir(parents=True, exist_ok=True)
    for path in sorted(fits.glob(f"{name}_*.pkl")):
        out = pickle.loads(path.read_bytes())
        if out["unit_ids"] != [u["unit_id"] for u in s.units]:
            raise ValueError(f"{path.name}: units differ.")
        for shape in ("model", "saturating", "linear", "free", "lags", "depression"):
            if shape not in out:
                continue
            if shape == "model":
                scales = {f: None for f in s.folds}
            elif shape in ("saturating", "linear"):
                scales = {f: normalized(s.session, shape) for f in s.folds}
            elif shape in ("free", "lags"):
                f_ = features(s.session, shape)
                th = out[f"{shape}_theta"]
                scales = {f: {p: f_[p] @ th[f][p] for p in PERIODS} for f in th}
            else:
                scales = {
                    f: normalized(s.session, "depression", u=u, tau=tau)
                    for f, (u, tau) in out["depression_best"].items()
                }
            jobs = [
                {
                    "unit": i,
                    "columns": s.columns,
                    "folds": {f: (w, scales[f]) for f, w in r["w"].items()},
                }
                for i, r in enumerate(out[shape])
            ]
            worst = 0.0
            for r, new in zip(
                out[shape], s.pool.map(trace_task, jobs, chunksize=1), strict=True
            ):
                saved = sum(t["loglik"] for t in r["test"].values())
                worst = max(worst, abs(new.pop("retrace_loglik") / saved - 1))
                r.update(new)
            print(
                f"{path.name} {shape}: held-out loglik vs saved {worst:.1e}", flush=True
            )
        (output / path.name).write_bytes(pickle.dumps(out))


class Session:
    """The units, folds, penalties and a pool of forked workers."""

    def __init__(self, name, alphas: Path, workers: int, units=None, common_path=None):
        self.name = name
        _W.clear()
        _W.update(setup(name, common_path))
        self.session = _W
        prepared = _W["prepared"]
        records = {
            int(r["unit_id"]): r
            for r in fit.load_unit_records(
                alphas / name / "all_fit_me/checkpoints", "unit_*_folds.json"
            )
        }
        all_units = fit.analysis_units(prepared, "all")
        self.units = [u for u in all_units if u["unit_id"] in records][:units]
        self.records = records
        self.columns = _W["common"].shape[1]
        self.alpha = {}
        for i, u in enumerate(self.units):
            y = fit.build_unit_counts(
                prepared["alignments"], np.asarray(u["spike_times"])
            )
            folds = [f for f, p in enumerate(_W["parts"]) if y[p["test"]].sum() > 0]
            saved = records[u["unit_id"]]["folds"]
            if len(folds) != len(saved):
                raise ValueError(
                    f"{name} unit {u['unit_id']}: folds differ from December."
                )
            self.alpha[i] = {f: s["alpha"] for f, s in zip(folds, saved, strict=True)}
        _W["units"] = self.units
        print(f"{name}: {len(self.units)} units", flush=True)
        self.pool = ProcessPoolExecutor(
            workers, mp_context=multiprocessing.get_context("fork")
        )

    @property
    def folds(self) -> list[int]:
        return sorted({k for a in self.alpha.values() for k in a})

    def run_pass(
        self,
        scales,
        weights=None,
        features=None,
        score=False,
        traces=False,
        counts=None,
    ):
        """Fit every unit and fold. `scales[fold]` is the scale of each period."""
        jobs = [
            {
                "unit": i,
                "columns": self.columns,
                "score": score,
                "traces": traces,
                "counts": None if counts is None else counts[i],
                "folds": {
                    f: {
                        "alpha": a,
                        "scale": scales[f],
                        "w": None if weights is None else weights[i].get(f),
                        "features": features,
                    }
                    for f, a in self.alpha[i].items()
                },
            }
            for i in range(len(self.units))
        ]
        return list(self.pool.map(unit_task, jobs, chunksize=1))


def weights_of(result) -> list:
    return [{f: fr["w"] for f, fr in r["folds"].items()} for r in result]


def total(result, fold) -> float:
    return sum(r["folds"][fold]["objective"] for r in result if fold in r["folds"])


def shared_fit(
    s: Session, kind: str, start: dict, weights, max_iter=25, tol=1e-3, counts=None
):
    """Fit a shared scale `features @ theta` of each period, one for each fold."""
    f = features(s.session, kind)
    q = f[PERIODS[0]].shape[1]
    cov = {p: f[p].T @ f[p] / len(f[p]) for p in PERIODS}
    folds = s.folds
    theta = {}
    for fold in folds:  # start: the least-squares fit of the start shape
        theta[fold] = {}
        for p in PERIODS:
            t = np.linalg.lstsq(f[p], start[p], rcond=None)[0]
            theta[fold][p] = t / np.sqrt(t @ cov[p] @ t)

    def scales(th):
        return {fold: {p: f[p] @ th[fold][p] for p in PERIODS} for fold in folds}

    result = s.run_pass(scales(theta), weights, features=f, counts=counts)
    history = []
    for it in range(max_iter):
        value = sum(total(result, fold) for fold in folds)
        step = {}
        for fold in folds:
            a = sum(r["folds"][fold]["schur"] for r in result if fold in r["folds"])
            b = sum(r["folds"][fold]["gradient"] for r in result if fold in r["folds"])
            # Keep each period on its normalization: (cov theta) . delta = 0.
            c = np.zeros((2, 2 * q))
            c[0, :q] = cov[PERIODS[0]] @ theta[fold][PERIODS[0]]
            c[1, q:] = cov[PERIODS[1]] @ theta[fold][PERIODS[1]]
            # The profile is not convex far from the optimum: a saddle-free
            # Newton step (absolute eigenvalues) on the tangent, at most 0.5 SD.
            tangent = null_space(c)
            values, vectors = np.linalg.eigh(tangent.T @ a @ tangent)
            values = np.maximum(np.abs(values), 1e-3 * np.abs(values).max())
            delta = -tangent @ (vectors @ ((vectors.T @ (tangent.T @ b)) / values))
            longest = max(
                np.sqrt(
                    delta[k * q : (k + 1) * q] @ cov[p] @ delta[k * q : (k + 1) * q]
                )
                for k, p in enumerate(PERIODS)
            )
            delta *= min(1.0, MAX_STEP / longest)
            step[fold] = {PERIODS[0]: delta[:q], PERIODS[1]: delta[q:]}
        size = max(
            np.abs(np.concatenate(list(d.values()))).max() for d in step.values()
        )
        history.append({"iteration": it, "objective": value, "step": float(size)})
        print(
            f"{s.name} {kind} iteration {it}: objective {value:.8f}, step {size:.2e}",
            flush=True,
        )
        if size < tol:
            break
        t, accepted = 1.0, False
        while t >= 1e-3:
            new_theta, norms = {}, {}
            for fold in folds:
                new_theta[fold] = {}
                for p in PERIODS:
                    v = theta[fold][p] + t * step[fold][p]
                    norms[fold, p] = np.sqrt(v @ cov[p] @ v)
                    new_theta[fold][p] = v / norms[fold, p]
            new_weights = []  # the same predictions: the norm moves into the kernel
            for r in result:
                ws = {}
                for fold, fr in r["folds"].items():
                    w = fr["w"].copy()
                    for k, p in enumerate(PERIODS):
                        w[len(w) - 16 + 8 * k : len(w) - 8 + 8 * k] *= norms[fold, p]
                    ws[fold] = w
                new_weights.append(ws)
            trial = s.run_pass(
                scales(new_theta), new_weights, features=f, counts=counts
            )
            if sum(total(trial, fold) for fold in folds) <= value + 1e-12:
                accepted = True
                break
            t /= 2
        if not accepted:
            break
        theta, result = new_theta, trial
    weights = weights_of(result)
    for fold in folds:  # the sign: the scale is larger after long IFIs
        sc = scales(theta)[fold]
        for k, p in enumerate(PERIODS):
            bins = s.session["ifi_bin"][s.session["flashes"][p]]
            if sc[p][bins == 5].mean() < sc[p][bins == 0].mean():
                theta[fold][p] = -theta[fold][p]
                for w in weights:
                    if fold in w:
                        w[fold] = w[fold].copy()
                        w[fold][
                            len(w[fold]) - 16 + 8 * k : len(w[fold]) - 8 + 8 * k
                        ] *= -1
    return theta, scales(theta), weights, history


def curve(session, scale) -> dict:
    """Return the mean scale and the flash count of each IFI bin, for each period."""
    out = {}
    for p in PERIODS:
        bins = session["ifi_bin"][session["flashes"][p]]
        out[p] = {
            "scale": [
                float(scale[p][bins == b].mean()) for b in range(len(IFI_LABELS))
            ],
            "flashes": [int((bins == b).sum()) for b in range(len(IFI_LABELS))],
        }
    return out


def scores(result) -> list:
    """Return the weights, held-out values and traces of each unit."""
    return [
        {
            "unit": r["unit"],
            "rate_hz": r.get("rate_hz"),
            "traces": r.get("traces"),
            "w": {f: fr["w"] for f, fr in r["folds"].items()},
            "test": {f: fr.get("test") for f, fr in r["folds"].items()},
            "objective": {f: fr["objective"] for f, fr in r["folds"].items()},
        }
        for r in result
    ]


def run(step, name, alphas, output: Path, workers, units=None) -> None:
    """Fit the shapes of one step and save `<output>/<session>_<step>.pkl`."""
    s = Session(name, alphas, workers, units)
    folds = s.folds
    output.mkdir(parents=True, exist_ok=True)
    out = {
        "session": name,
        "unit_ids": [u["unit_id"] for u in s.units],
        "ifi_labels": IFI_LABELS,
        "flash_counts": curve(s.session, normalized(s.session, "saturating")),
        "seconds": {},
    }
    start = time.time()

    def save(stage):
        out["seconds"][stage] = time.time() - start
        print(f"{name} {stage}: {out['seconds'][stage]:.0f} s", flush=True)
        (output / f"{name}_{step}.pkl").write_bytes(pickle.dumps(out))

    shapes = ("saturating", "linear") if step == "free" else ("saturating",)
    if step == "free":
        model = s.run_pass({f: None for f in folds}, score=True, traces=True)
        out["model"] = scores(model)
        save("model")
        warm = [
            {f: np.concatenate([w, np.zeros(16)]) for f, w in ws.items()}
            for ws in weights_of(model)
        ]
    else:
        warm = None
    fixed = {}
    for shape in shapes:
        scale = normalized(s.session, shape)
        result = s.run_pass({f: scale for f in folds}, warm, score=True, traces=True)
        out[shape] = scores(result)
        out[f"{shape}_curve"] = curve(s.session, scale)
        fixed[shape] = weights_of(result)
        warm = fixed["saturating"]
        save(shape)
    saturating = normalized(s.session, "saturating")
    if step in ("free", "lags"):
        theta, sc, weights, history = shared_fit(
            s, step, saturating, fixed["saturating"]
        )
        result = s.run_pass(sc, weights, score=True, traces=True)
        out[step] = scores(result)
        out[f"{step}_theta"] = theta
        out[f"{step}_curve"] = {f: curve(s.session, sc[f]) for f in folds}
        out[f"{step}_history"] = history
        save(step)
        return
    grid, weights = {}, fixed["saturating"]
    for u in GRID_U[::-1]:
        for tau in GRID_TAU_S:
            scale = normalized(s.session, "depression", u=u, tau=tau)
            result = s.run_pass({f: scale for f in folds}, weights, score=True)
            weights = weights_of(result)
            grid[u, tau] = [
                {
                    f: (fr["objective"], fr["test"]["loglik"])
                    for f, fr in r["folds"].items()
                }
                for r in result
            ]
            out["depression_grid"] = grid
            save(f"depression U {u} tau {tau}")
    best = {
        f: min(grid, key=lambda k: sum(r[f][0] for r in grid[k] if f in r))
        for f in folds
    }
    scales_best = {
        f: normalized(s.session, "depression", u=best[f][0], tau=best[f][1])
        for f in folds
    }
    result = s.run_pass(scales_best, fixed["saturating"], score=True, traces=True)
    out["depression"] = scores(result)
    out["depression_best"] = best
    out["depression_curve"] = {f: curve(s.session, scales_best[f]) for f in folds}
    save("depression")


def simulate(name, alphas, workers, units, gain: float, start_shape: str) -> None:
    """Draw spikes from a known free curve (fold 0) and fit the free scale to them."""
    s = Session(name, alphas, workers, units)
    s.alpha = {i: {0: a[0]} for i, a in s.alpha.items() if 0 in a}
    truth = {
        "in-port": np.array([0.0, 1.0, 0.2, -0.6, 1.5, 0.5]),
        "post-exit": np.array([0.0, -0.8, 0.9, 0.3, 1.2, 2.0]),
    }
    true_scale = {}
    for p in PERIODS:
        v = truth[p][s.session["ifi_bin"][s.session["flashes"][p]]]
        true_scale[p] = (v - v.mean()) / v.std()
    sat = normalized(s.session, "saturating")
    fitted = s.run_pass({0: sat})
    rng = np.random.default_rng(1)
    rows = s.session["folds"][0]
    alignments = s.session["prepared"]["alignments"]
    x_task = np.column_stack(
        [
            np.ones(len(rows["fit"])),
            s.session["common"][rows["fit"], : s.columns],
            np.zeros((len(rows["fit"]), 10)),
            added_columns(rows["bases"], true_scale),
        ]
    )
    history_columns = slice(1 + s.columns, 11 + s.columns)
    counts, weights = [], []
    for i, r in enumerate(fitted):
        w = r["folds"][0]["w"].copy()
        w[-16:] *= gain
        spikes = np.asarray(s.units[i]["spike_times"], dtype=float)
        x_task[:, history_columns] = dmat.training_zscore(
            dmat.build_unit_history(alignments, spikes), s.session["parts"][0]["fit"]
        )[0][rows["fit"]]
        y = np.zeros(len(s.session["valid"]))
        y[rows["fit"]] = rng.poisson(np.exp(x_task @ w))
        counts.append(y)
        weights.append({0: r["folds"][0]["w"]})
    start = normalized(s.session, start_shape)
    _, sc, _, history = shared_fit(s, "free", start, weights, counts=counts)
    got, want = curve(s.session, sc[0]), curve(s.session, true_scale)
    for p in PERIODS:
        print(p, "true  ", np.round(want[p]["scale"], 2), want[p]["flashes"])
        print(p, "fitted", np.round(got[p]["scale"], 2))


def placement(name, alphas) -> None:
    """Compare the added columns with the saturating scale to the December columns."""
    path = alphas / name / "common_design_me.npy"
    meta = json.loads(path.with_suffix(".json").read_text())
    names = meta["column_names"]
    names = ast.literal_eval(names) if isinstance(names, str) else names
    december = np.load(path, mmap_mode="r")
    session = setup(name)
    valid = session["valid"]
    g = 1 - np.exp(-session["gaps"] / SATURATING_TAU_S) - meta["flash_recovery_center"]
    worst = 0.0
    for period, tag in zip(PERIODS, ("in_port", "post_exit"), strict=True):
        index = session["flashes"][period]
        for k, b in enumerate(session["bases"][period]):
            mine = (b @ g[index])[valid]
            theirs = np.asarray(
                december[:, names.index(f"flash_recovery_{tag}_basis_{k + 1:02d}")]
            )[valid]
            fitted = np.polyval(np.polyfit(mine, theirs, 1), mine)
            worst = max(worst, np.abs(theirs - fitted).max() / theirs.std())
    print(f"{name}: largest residual of the added columns {worst:.2e} (÷ column SD)")


def check(name, alphas, workers, units) -> None:
    """Repeat the December saturating fits; compare the model with the saved M5 fits."""
    s = Session(
        name, alphas, workers, units, common_path=alphas / name / "common_design_me.npy"
    )
    folds = s.folds
    result = s.run_pass({f: None for f in folds}, score=True)
    worst = 0.0
    for r in result:
        saved = s.records[s.units[r["unit"]]["unit_id"]]["folds"]
        for (_, fr), old in zip(sorted(r["folds"].items()), saved, strict=True):
            worst = max(
                worst, abs(fr["test"]["mean_nll"] / old["test"]["mean_nll"] - 1)
            )
    print(
        f"{name}: December design, largest relative difference of the held-out nll {worst:.2e}"
    )
    s.pool.shutdown()
    s = Session(name, alphas, workers, units)
    result = s.run_pass({f: None for f in s.folds}, score=True)
    m5 = {
        int(r["unit_id"]): r
        for r in fit.load_unit_records(
            OUT / MODEL / name / "all_fit_me/checkpoints", "unit_*_folds.json"
        )
    }
    here = there = 0.0
    for r in result:
        saved = m5.get(s.units[r["unit"]]["unit_id"])
        if saved is None:
            continue
        for (_, fr), old in zip(
            sorted(r["folds"].items()), saved["folds"], strict=True
        ):
            here += fr["test"]["mean_nll"]
            there += old["test"]["mean_nll"]
    print(
        f"{name}: model with December penalties - saved M5, mean held-out nll {(here - there) / len(result):+.2e} per unit"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=(
            "free",
            "lags",
            "depression",
            "placement",
            "check",
            "simulate",
            "retrace",
        ),
    )
    parser.add_argument("--session", required=True, choices=SESSIONS)
    parser.add_argument(
        "--alphas", required=True, type=Path, help="December fit folder"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fits", type=Path, help="saved fits, for retrace")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--units", type=int)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument(
        "--start", default="saturating", choices=("saturating", "linear")
    )
    args = parser.parse_args()
    if dmat.MODEL != MODEL:
        raise SystemExit(f"Set THESIS_GLM_MODEL={MODEL}.")
    if args.command in ("free", "lags", "depression"):
        run(
            args.command,
            args.session,
            args.alphas,
            args.output,
            args.workers,
            args.units,
        )
    elif args.command == "placement":
        placement(args.session, args.alphas)
    elif args.command == "retrace":
        retrace(args.session, args.alphas, args.fits, args.output, args.workers)
    elif args.command == "check":
        check(args.session, args.alphas, args.workers, args.units)
    else:
        simulate(
            args.session, args.alphas, args.workers, args.units, args.gain, args.start
        )


if __name__ == "__main__":
    main()
