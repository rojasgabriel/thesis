"""Test the exponential link of the model against softplus links that bend.

Question: does the post-exit increase of the flash response in the model come
from the exponential link, which multiplies the flash response by every other
term? Comparison: count = scale * log(1 + exp(linear predictor)) with a scale
of 0.5, 1, 2 and 4 x the mean count of the unit (`fit.py`), against the
exponential, with the same design, penalty grid and folds. Gabriel approved the
grid and the check on 2026-12-18.

- Units: GRB064 20261008 and GRB068 20261123, the units of group "all" of
  `exit_flash_gain.py` (mean firing rate of 2 spikes/s or more and enough
  flashes in both periods). Sampling unit: the unit.
- `check`: simulated spikes with a known link. For three units of each session
  (15th, 50th and 85th percentile of the mean rate) it takes the exponential
  fit and a softplus fit (scale 1 x mean) to the recorded spikes, draws Poisson
  counts from each on the real design (the recorded spike history stays in the
  design; the drawn counts do not feed back), and fits the whole grid to the
  drawn counts in the first `CHECK_FOLDS` folds. Pass: for each of the two
  links that made the spikes, the correct one has the higher held-out
  likelihood of the two in at least 5 of the 6 units. It also fits the
  recorded spikes with a tighter solver tolerance, because a loose solver could
  look like a difference between links.
  Result (2026-12-18): passed, 6 of 6 units for both links. The inner trials
  picked exactly the true link in 11 of 12 cases and the next scale in one. The
  tighter solver changed the difference between the links by at most 0.6 nats
  in one fold and never its sign.
- `fit`: ten-fold cross-validation and the refit on all trials for one scale
  (THESIS_GLM_LINK=softplus, THESIS_GLM_SOFTPLUS_SCALE=k). Without these
  variables it repeats the folds of the exponential in `all_fit_me_exp_inner/`,
  only to save their likelihood on the inner trials, which picks the scale.

    THESIS_GLM_MODEL=M5 uv run python -m thesis.ephys.analyses.glm.softplus_scale \\
        check --session GRB068_20261123_161832
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from thesis.ephys.analyses.glm import dmat, fit
from thesis.ephys.analyses.glm.models import OUT

MODEL = "M5"
SCALES = (0.5, 1.0, 2.0, 4.0, np.inf)  # x unit mean; inf: the exponential
CHECK_FOLDS = 4
CHECK_QUANTILES = (0.15, 0.5, 0.85)
TIGHT_TOL = 1e-6


def unit_rates(name: str) -> dict[int, float]:
    """Return {unit: mean rate} of the units of group "all" of one session."""
    from thesis.ephys.analyses.glm.exit_flash_gain import GROUPS, PERIODS

    data = pickle.loads((OUT / MODEL / "exit_flash_gain_units.pkl").read_bytes())
    (units,) = [d["units"] for d in data if d["subject"] == name.split("_")[0]]
    return {
        u["id"]: u["mean_rate_hz"]
        for u in units
        if GROUPS["all"][1](u)
        and all(np.isfinite(u["trace", p]).all() for p in PERIODS)
    }


def use_scale(scale: float, tol: float = 1e-4) -> None:
    """Set the link of this process (the worker of one simulated unit)."""
    fit.LINK, fit.SCALE = (
        ("exp", None) if np.isinf(scale) else ("softplus", float(scale))
    )
    fit.TOL = tol


def check_task(job: dict) -> dict:
    """Fit the grid to the counts that one known link made for one unit."""
    shared, unit, truth = fit._SHARED, job["unit"], job["truth"]
    common, columns, rows = shared["common"], job["columns"], shared["all_valid"]
    alignments = shared["prepared"]["alignments"]
    spikes = np.asarray(unit["spike_times"], float)
    counts = fit.build_unit_counts(alignments, spikes)
    history = dmat.build_unit_history(alignments, spikes)
    parts = [p for p in shared["partitions"] if counts[p["test"]].sum() > 0]

    def grid(y, scale, folds):
        start = time.process_time()
        results = [
            fit._fold_fit_for_unit(
                common, columns, y, history, p["train"], p["inner"], p["test"]
            )
            for p in folds
        ]
        n = np.array([np.count_nonzero(p["test"]) for p in folds])
        inner = np.array([np.count_nonzero(p["inner"]) for p in folds])
        return {
            "scale": float(scale),
            "test_nll": float(n @ [r["test"]["mean_nll"] for r in results]),
            "inner_nll": float(inner @ [r["inner_mean_nll"] for r in results]),
            "spikes": float(sum(y[p["test"]].sum() for p in folds)),
            "cpu_s": time.process_time() - start,
        }

    out = {"unit_id": unit["unit_id"], "rate_hz": job["rate"], "truth": truth}
    if truth == "recorded":  # the solver tolerance, on the recorded spikes
        out["fits"] = []
        for scale in (1.0, np.inf):
            for tol in (1e-4, TIGHT_TOL):
                use_scale(scale, tol)
                out["fits"].append({"tol": tol, **grid(counts, scale, parts[:1])})
        return out
    use_scale(truth)
    design = dmat._design_with_history(
        common, dmat.training_zscore(history, rows)[0], columns, rows
    )
    mean = float(counts[rows].mean())
    train, inner = parts[0]["train"][rows], parts[0]["inner"][rows]
    _, path = fit.fit_poisson_alpha_path(
        design[train],
        counts[rows][train],
        design[inner],
        counts[rows][inner],
        fit.softplus_scale(mean),
    )
    model = fit.fit_poisson_at_alpha(
        design, counts[rows], path["best_alpha"], scale=fit.softplus_scale(mean)
    )
    drawn = np.zeros(len(counts))
    rng = np.random.default_rng([unit["unit_id"], int(np.isinf(truth))])
    drawn[rows] = rng.poisson(model.predict(design))
    del design
    out["drawn_mean_over_recorded"] = float(drawn[rows].mean() / mean)
    out["fits"] = []
    for scale in SCALES:
        use_scale(scale)
        out["fits"].append(grid(drawn, scale, parts[:CHECK_FOLDS]))
    return out


def check(name: str, workers: int) -> None:
    root = OUT / MODEL / name
    rates = unit_rates(name)
    ids = sorted(rates, key=rates.get)
    ids = [ids[round(q * (len(ids) - 1))] for q in CHECK_QUANTILES]
    windows, design = root / "stimulus_windows_me.npz", root / "common_design_me.npy"
    columns = json.loads(design.with_suffix(".json").read_text())["base_columns"]
    units = {
        u["unit_id"]: u for u in fit.analysis_units(dmat._load_windows(windows), "all")
    }
    jobs = [
        {"unit": units[i], "rate": rates[i], "truth": t, "columns": int(columns)}
        for t in (np.inf, 1.0, "recorded")
        for i in ids
    ]
    output = OUT / MODEL / f"softplus_scale_check_{name.split('_')[0]}.json"
    results = []
    with ProcessPoolExecutor(
        workers, initializer=fit._init_worker, initargs=(windows, design, None, None)
    ) as pool:
        for result in pool.map(check_task, jobs):
            results.append(result)
            print(json.dumps(result), flush=True)
            output.write_text(json.dumps(results, indent=1))
    print(output)


def fit_scale(name: str, workers: int) -> None:
    exponential = fit.LINK == "exp"
    if not exponential and fit.SCALE not in SCALES[:-1]:
        raise SystemExit("Set THESIS_GLM_SOFTPLUS_SCALE to a scale of the grid.")
    root = OUT / MODEL / name
    units = set(unit_rates(name))
    paths = root / "stimulus_windows_me.npz", root / "common_design_me.npy"
    suffix = "_exp_inner" if exponential else fit.LINK_SUFFIX
    directory = root / f"all_fit_me{suffix}"
    for step in (fit.crossvalidate, fit.refit_final)[: 1 if exponential else 2]:
        step(*paths, "all", directory, 0, workers, unit_ids=units)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "fit"))
    parser.add_argument("--session", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if dmat.MODEL != MODEL:
        raise SystemExit(f"Set THESIS_GLM_MODEL={MODEL}.")
    {"check": check, "fit": fit_scale}[args.command](args.session, args.workers)


if __name__ == "__main__":
    main()
