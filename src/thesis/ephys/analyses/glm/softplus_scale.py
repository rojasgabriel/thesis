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
- `predict`: the held-out predictions of one scale, no new fit. It saves the
  flash responses of `exit_flash_gain.session` (also with the in-port flash
  kernel after the exit) and the log likelihood of each fold in sets of bins
  (`bin_sets`). Scale "chosen": each fold uses the scale with the best
  likelihood on its own inner training trials, so the held-out trials do not
  pick the scale.
- `report`: the statistics and the figure. Rules, set before the results:
  - Held-out curve: log likelihood minus that of the exponential, over the ten
    folds, in bits ÷ the spikes of the unit.
  - A unit separates two scales if the 95% t interval of the paired fold
    differences does not include 0. A unit "cannot tell" if its best held-out
    scale is not separate from any other scale. The best scale comes from the
    same folds and the folds share training trials, so this count of units that
    cannot tell is a lower limit.
  - Flash response after the exit minus in the port: measure of
    `exit_flash_gain.py`. The baseline is the 40 ms before the same flash,
    because the shared pre-stimulus baseline cancels in the difference and
    leaves the slow increase of the firing rate in it; the shared baseline is
    next to it in the JSON. Values past the axis of a panel are drawn at its
    edge and stay in the statistics.
  - Spike history: one scale bends the spike-history term and the task terms
    together. More than 100 ms after the last spike the history term is 0, so a
    preference that comes only from the history term must not be present there.
    The split shows where the preference is; it does not prove its cause,
    because the weights come from all bins.
  - Kernels are in units of the linear predictor and are not comparable across
    scales; only the sign of post-exit minus in-port is.

Decision (Gabriel, 2026-12-19): the model keeps the exponential link, and the
methods state this result. Text for the methods:

    The model has an exponential link. We compared it with a softplus link,
    count = s log(1 + exp(x)), with s = 0.5, 1, 2 or 4 times the mean count of
    the unit, in 145 units of two mice (GRB064 90, GRB068 55). The scale, or
    the exponential, was chosen on the inner training trials of each fold. The
    chosen link predicted the held-out spikes slightly better (+0.0069
    bits/spike [+0.0041, +0.0173], about 1.6%; 118 of 145 units). In the 0 to
    120 ms after the flashes the links did not differ (the intervals include
    0). The scale was poorly identified in single units: for the median unit, 3
    of the 5 links were not separate. One result depends on the link: with the
    in-port flash kernel after the exit, the post-exit increase of the flash
    response at the observed peak time was +0.061 [+0.024, +0.143] of the mean
    firing rate with the exponential and +0.037 [+0.001, +0.075] with the
    chosen link (observed: +0.121 [+0.040, +0.158]).

    THESIS_GLM_MODEL=M5 uv run python -m thesis.ephys.analyses.glm.softplus_scale \\
        check --session GRB068_20261123_161832
    ... predict --session GRB068_20261123_161832 --scale chosen
    ... report

Writes softplus_scale/*.pkl and softplus_scale.json under
results/glm/models/M5/ and figures/glm/models/M5/softplus_scale.svg.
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
SESSIONS = ("GRB064_20261008_143359", "GRB068_20261123_161832")
NAMES = ("0.5", "1", "2", "4", "exp")  # of SCALES
CHOSEN = "chosen"
# The exponential as a softplus with a bend far above any count (chosen folds).
FAR_SCALE = 1e6
HISTORY_MS = 100  # the longest lag of the spike-history term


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


def grid_records(name: str) -> dict[str, dict[int, dict]]:
    """Return {scale: {unit: fold record}} of the whole grid of one session."""
    out = {}
    for scale in NAMES:
        suffix = "_exp_inner" if scale == "exp" else f"_softplus_x{scale}"
        out[scale] = {
            int(r["unit_id"]): r
            for r in fit.load_unit_records(
                OUT / MODEL / name / f"all_fit_me{suffix}/checkpoints",
                "unit_*_folds.json",
            )
        }
    if len({tuple(sorted(r)) for r in out.values()}) != 1:
        raise ValueError(f"{name}: the scales do not have the same units.")
    return out


def chosen_scales(records: dict, unit: int) -> np.ndarray:
    """Return the index in `NAMES` that the inner trials of each fold choose."""
    inner = [[f["inner_mean_nll"] for f in records[s][unit]["folds"]] for s in NAMES]
    return np.argmin(inner, axis=0)


def write_chosen(name: str) -> None:
    """Save fold records in which each fold has the scale it chose."""
    root = OUT / MODEL / name
    output = root / f"all_fit_me_softplus_{CHOSEN}/checkpoints"
    output.mkdir(parents=True, exist_ok=True)
    records = grid_records(name)
    for unit, record in records["exp"].items():
        folds = []
        for i, k in enumerate(chosen_scales(records, unit)):
            fold = dict(records[NAMES[k]][unit]["folds"][i])
            if NAMES[k] == "exp":
                fold["softplus_scale"] = FAR_SCALE
                fold["intercept"] -= np.log(FAR_SCALE)
            folds.append(fold)
        (output / f"unit_{unit}_folds.json").write_text(
            json.dumps({**record, "folds": folds})
        )
    # `exit_flash_gain.session` needs a refit; its kernels are not used here.
    for path in (root / "all_fit_me/checkpoints").glob("unit_*_final.json"):
        if json.loads(path.read_text())["unit_id"] in records["exp"]:
            (output / path.name).write_text(path.read_text())


def since_spike(y: np.ndarray) -> np.ndarray:
    """Return the bins since the last earlier spike in the trial (inf: none)."""
    at = np.where(y > 0, np.arange(y.shape[1]), -np.inf)
    last = np.maximum.accumulate(at, axis=1)
    out = np.full(y.shape, np.inf)
    out[:, 1:] = np.arange(1, y.shape[1]) - last[:, :-1]
    return out


def bin_sets(y: np.ndarray, flash_bins: dict[str, np.ndarray]) -> dict:
    """Return the sets of bins in which the likelihood is compared."""
    gap = since_spike(y).ravel()
    quiet = gap > HISTORY_MS
    sets = {
        "all": np.ones(y.size, bool),
        "1-10 ms after a spike": gap <= 10,
        "11-100 ms after a spike": (gap > 10) & ~quiet,
        "no spike in 100 ms": quiet,
    }
    for period, mask in flash_bins.items():
        sets[f"0-120 ms after {period} flashes"] = mask
        sets[f"0-120 ms after {period} flashes, no spike in 100 ms"] = mask & quiet
    return sets


def predict(name: str, scale: str) -> None:
    """Save the flash responses and the likelihood in sets of bins of one scale."""
    from pathlib import Path

    from scipy.special import xlogy

    from thesis.ephys.analyses.glm import exit_flash_gain
    from thesis.ephys.analyses.glm.conditional_dispersion import unit_predictions
    from thesis.ephys.analyses.glm.flash_recovery import CENTERS_S, flash_windows

    root = OUT / MODEL / name
    fit.LINK = "exp" if scale == "exp" else "softplus"
    fit.LINK_SUFFIX = "_exp_inner" if scale == "exp" else f"_softplus_x{scale}"
    if scale == CHOSEN:
        write_chosen(name)
        fit.LINK_SUFFIX = f"_softplus_{CHOSEN}"
    prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
    trials = dmat._load_selected_trials(prepared)
    valid = dmat._valid_bin_mask(prepared)
    n_trials = len(trials)
    parts = fit.cross_validation_partitions(n_trials, len(valid) // n_trials, valid)
    flash_bins = {}
    for period, after in (("in-port", False), ("post-exit", True)):
        rows = np.concatenate(
            [
                np.asarray(v)
                for gap, v in flash_windows(prepared, trials, after_exit=after)[
                    0
                ].items()
                if np.isfinite(gap)
            ]
        )
        lags = np.repeat(CENTERS_S, 10)  # 10-ms bins of the 1-ms window
        flash_bins[period] = np.zeros(len(valid), bool)
        flash_bins[period][rows[:, lags > 0]] = True
    units = {}
    for unit in unit_predictions(Path("."), name, root):
        if unit["omitted_folds"]:
            raise ValueError(f"{name}/{unit['unit_id']}: a fold has no spikes.")
        y, mu = unit["y"].ravel(), unit["mu"].ravel()
        score = xlogy(y, mu) - mu
        sets = bin_sets(unit["y"], flash_bins)
        units[unit["unit_id"]] = {
            key: {
                "loglik": [float(score[p["test"] & m].sum()) for p in parts],
                "spikes": float(y[valid & m].sum()),
                "bins": int((valid & m).sum()),
            }
            for key, m in sets.items()
        }
    if scale == "exp":  # the refits for the kernels are in the main folder
        fit.LINK_SUFFIX = ""
        keep, load = set(units), fit.load_unit_records
        fit.load_unit_records = lambda directory, pattern: [
            r for r in load(directory, pattern) if int(r["unit_id"]) in keep
        ]
    flashes = exit_flash_gain.session(MODEL, name)
    output = OUT / MODEL / "softplus_scale" / f"{name}_{scale}.pkl"
    output.parent.mkdir(exist_ok=True)
    output.write_bytes(pickle.dumps({"likelihood": units, "flashes": flashes}))
    print(output)


def change(m: dict, key: str, source: int) -> list[np.ndarray]:
    """Return post-exit minus in-port of one measure, one array for each mouse."""
    return [v[:, 1, source] - v[:, 0, source] for v in m[key]]


def report() -> None:
    """Write the statistics and the figure of the grid (rules: module doc)."""
    from scipy.stats import t as student

    from thesis.ephys.analyses.glm.exit_flash_gain import PERIODS, measures
    from thesis.plotting import hierarchical_interval

    folder = OUT / MODEL / "softplus_scale"
    data = {
        s: [pickle.loads((folder / f"{n}_{s}.pkl").read_bytes()) for n in SESSIONS]
        for s in (*NAMES, CHOSEN)
    }
    records = [grid_records(n) for n in SESSIONS]
    units = [sorted(d["likelihood"]) for d in data["exp"]]
    for s, ds in data.items():
        for d, ids in zip(ds, units, strict=True):
            if sorted(d["likelihood"]) != ids:
                raise ValueError(f"Scale {s} has other units.")
    ln2, exp = np.log(2), NAMES.index("exp")
    sets = list(next(iter(data["exp"][0]["likelihood"].values())))

    def loglik(scales, key):  # per mouse: units x scale x fold
        return [
            np.array(
                [
                    [data[s][m]["likelihood"][u][key]["loglik"] for s in scales]
                    for u in ids
                ]
            )
            for m, ids in enumerate(units)
        ]

    spikes = {
        key: [
            np.array([data["exp"][m]["likelihood"][u][key]["spikes"] for u in ids])
            for m, ids in enumerate(units)
        ]
        for key in sets
    }
    grid = loglik(NAMES, "all")
    chosen = [
        np.array([chosen_scales(r, u) for u in ids])
        for r, ids in zip(records, units, strict=True)
    ]
    picked = [g[:, 0] for g in loglik((CHOSEN,), "all")]  # units x fold
    for g, c, p in zip(grid, chosen, picked, strict=True):  # the chosen folds
        want = np.take_along_axis(g, c[:, None], axis=1)[:, 0]
        np.testing.assert_allclose(p, want, rtol=1e-4)

    half = student.ppf(0.975, fit.CV_FOLDS - 1) / np.sqrt(fit.CV_FOLDS)

    def separate(difference):  # folds on the last axis
        return np.abs(difference.mean(-1)) > half * difference.std(-1, ddof=1)

    def by_mouse(values):
        return {
            n.split("_")[0]: np.asarray(v).tolist() for n, v in zip(SESSIONS, values)
        }

    best = [g.sum(-1).argmax(1) for g in grid]
    apart = []  # units x scale: separate from the best scale of the unit
    for g, b in zip(grid, best):
        top = np.take_along_axis(g, b[:, None, None], axis=1)
        apart.append(separate(g - top) & (np.arange(len(NAMES)) != b[:, None]))
    gain = [p - g[:, exp] for p, g in zip(picked, grid)]
    stats = {
        "units": {n.split("_")[0]: len(u) for n, u in zip(SESSIONS, units)},
        "scales": NAMES,
        "bits_per_spike_minus_exponential": {
            s: hierarchical_interval(
                [
                    (g[:, i] - g[:, exp]).sum(-1) / ln2 / n
                    for g, n in zip(grid, spikes["all"])
                ]
            )
            for i, s in enumerate(NAMES[:-1])
        },
        "best_scale_held_out_units": by_mouse(
            [np.bincount(b, minlength=len(NAMES)) for b in best]
        ),
        "fold_choices": by_mouse(
            [np.bincount(c.ravel(), minlength=len(NAMES)) for c in chosen]
        ),
        "median_number_of_scales_chosen_over_folds": by_mouse(
            [np.median([len(set(row)) for row in c]) for c in chosen]
        ),
        "units_that_cannot_tell": by_mouse([int((~a.any(1)).sum()) for a in apart]),
        "units_best_separate_from_all_others": by_mouse(
            [int((a.sum(1) == len(NAMES) - 1).sum()) for a in apart]
        ),
        "median_scales_not_separate_from_best": by_mouse(
            [float(np.median(len(NAMES) - a.sum(1))) for a in apart]
        ),
        "units_best_separate_from_each_scale": by_mouse([a.sum(0) for a in apart]),
        "units_chosen_separately_better_than_exp": by_mouse(
            [int((separate(d) & (d.mean(1) > 0)).sum()) for d in gain]
        ),
        "units_chosen_separately_worse_than_exp": by_mouse(
            [int((separate(d) & (d.mean(1) < 0)).sum()) for d in gain]
        ),
        "units_chosen_better_than_exp": by_mouse(
            [int((d.sum(1) > 0).sum()) for d in gain]
        ),
        "held_out": {},
        "bin_sets": {},
        "flash_response_post_exit_minus_in_port": {},
    }
    for metric in ("bits_per_spike", "deviance_explained"):
        values = {}
        for label in ("exp", CHOSEN):
            values[label] = [
                np.array(
                    [
                        np.mean(
                            [
                                r[NAMES[k] if label == CHOSEN else "exp"][u]["folds"][
                                    i
                                ]["test"][metric]
                                for i, k in enumerate(row)
                            ]
                        )
                        for u, row in zip(ids, c)
                    ]
                )
                for r, ids, c in zip(records, units, chosen)
            ]
        stats["held_out"][metric] = {
            "median_exp": float(np.median(np.concatenate(values["exp"]))),
            "median_chosen": float(np.median(np.concatenate(values[CHOSEN]))),
            "chosen_minus_exp": hierarchical_interval(
                [a - b for a, b in zip(values[CHOSEN], values["exp"])]
            ),
        }
    for key in sets:
        ll = loglik((*NAMES, CHOSEN), key)
        total = [g.sum(-1) for g in ll]
        entry = {
            "share_of_bins": float(
                np.mean(
                    [
                        data["exp"][m]["likelihood"][u][key]["bins"]
                        / data["exp"][m]["likelihood"][u]["all"]["bins"]
                        for m, ids in enumerate(units)
                        for u in ids
                    ]
                )
            ),
            "share_of_spikes": float(
                np.mean(np.concatenate(spikes[key]) / np.concatenate(spikes["all"]))
            ),
            "best_scale_units": by_mouse(
                [np.bincount(t[:, :5].argmax(1), minlength=5) for t in total]
            ),
        }
        for i, s in enumerate((*NAMES, CHOSEN)):
            if s == "exp":
                continue
            # ÷ all spikes of the unit, so that the parts add up to the total
            entry[s] = hierarchical_interval(
                [(t[:, i] - t[:, exp]) / ln2 / n for t, n in zip(total, spikes["all"])]
            )
        local = [
            ((t[:, 5] - t[:, exp]) / ln2 / np.where(n > 0, n, np.nan))[n > 0]
            for t, n in zip(total, spikes[key])
        ]
        entry["chosen, per spike in these bins"] = hierarchical_interval(local)
        stats["bin_sets"][key] = entry

    # The rest: the first flash, the movement, the choice (windows overlap little).
    parts = ["all"] + [k for k in sets if k.endswith("flashes")]
    lls = {k: [g.sum(-1) for g in loglik((*NAMES, CHOSEN), k)] for k in parts}
    stats["chosen_minus_exp_mean_over_units"] = {
        k: by_mouse(
            [
                float(np.mean((t[:, 5] - t[:, exp]) / ln2 / n))
                for t, n in zip(v, spikes["all"])
            ]
        )
        for k, v in lls.items()
    }

    m = {s: measures([d["flashes"] for d in ds], "all") for s, ds in data.items()}
    for values in m.values():  # the own peak minus the 40 ms before each flash
        values["response_own_check"] = [
            own - shared + check
            for own, shared, check in zip(
                values["response_own"], values["response"], values["response_check"]
            )
        ]
    flash = stats["flash_response_post_exit_minus_in_port"]
    for base, key in (("40 ms before each flash", "response_check"),
                      ("40 ms before each flash, own peak", "response_own_check"),
        ("shared pre-stimulus", "response"),
                      ("shared pre-stimulus, own peak", "response_own"),
                      ("none: pre-flash firing rate", "pre")):  # fmt: skip
        flash[base] = {"observed": hierarchical_interval(change(m["exp"], key, 0))}
        for s in (*NAMES, CHOSEN):
            for label, source in (("model", 1), ("in-port flash kernel", 2)):
                flash[base][f"{label}, {s}"] = hierarchical_interval(
                    change(m[s], key, source)
                )
            levels = np.concatenate(m[s][key])
            flash[base][f"median in-port | post-exit, model, {s}"] = np.median(
                levels[..., 1], axis=0
            ).tolist()
        flash[base]["median in-port | post-exit, observed"] = np.median(
            np.concatenate(m["exp"][key])[..., 0], axis=0
        ).tolist()
        for label, source in (("model", 1), ("in-port flash kernel", 2)):
            flash[base][f"{label}, chosen minus exp"] = hierarchical_interval(
                [
                    a - b
                    for a, b in zip(
                        change(m[CHOSEN], key, source), change(m["exp"], key, source)
                    )
                ]
            )
    stats["kernel_peak_post_exit_minus_in_port"] = {
        s: hierarchical_interval([k[:, 1] - k[:, 0] for k in m[s]["kernel_peak"]])
        for s in NAMES
    }
    stats["trace_rmse_0_to_120_ms"] = {}
    for s in (*NAMES, CHOSEN):
        late = np.concatenate(m[s]["trace"])[..., 4:]
        miss = np.sqrt(((late[:, :, 1] - late[:, :, 0]) ** 2).mean(-1))
        stats["trace_rmse_0_to_120_ms"][s] = dict(
            zip(PERIODS, np.median(miss, axis=0).tolist())
        )
    output = OUT / MODEL / "softplus_scale.json"
    output.write_text(json.dumps(stats, indent=1))
    print(output)
    plot(stats, m, grid, spikes, chosen)


def plot(stats, m, grid, spikes, chosen) -> None:
    """Draw held-out curve, chosen scales, place of the gain and flash responses."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from thesis.plotting import (
        FIGURE_STYLE,
        MODEL_COLOR,
        OBSERVED_COLOR,
        REFERENCE_COLOR,
        label_panels,
        mouse_marker,
        mouse_points,
        save_figure,
        unit_strip,
    )

    subjects = list(stats["units"])
    total = sum(stats["units"].values())
    x = np.arange(len(NAMES))
    ticks = [*NAMES[:-1], "exp."]
    with plt.rc_context(FIGURE_STYLE):
        figure, axes = plt.subplots(2, 3, figsize=(11, 6.6), layout="constrained")
        curve, choice, place, full, swap, own = axes.ravel()
        # a: the held-out curve of each unit against the exponential
        limit = 0.08
        for g, n in zip(grid, spikes["all"]):
            d = (g - g[:, -1:]).sum(-1) / np.log(2) / n[:, None]
            curve.plot(x, np.clip(d, -limit, limit).T, color="0.75", lw=0.5, alpha=0.6)
        d = np.concatenate(
            [
                (g - g[:, -1:]).sum(-1) / np.log(2) / n[:, None]
                for g, n in zip(grid, spikes["all"])
            ]
        )
        curve.plot(x, np.median(d, 0), "o-", color=MODEL_COLOR, lw=2.4, ms=5)
        edge = int((np.abs(d) > limit).any(1).sum())
        curve.set_ylim(-limit, limit)
        curve.set_ylabel("held-out bits/spike,\nsoftplus − exponential")
        curve.text(0.03, 0.03, f"{total} units, {len(subjects)} mice\n"
                   f"{edge} units past the axis", transform=curve.transAxes,
                   fontsize=7)  # fmt: skip
        curve.text(2, np.median(d, 0)[2] + 0.006, "median", color=MODEL_COLOR,
                   ha="center", fontsize=8)  # fmt: skip
        # b: the scale that the inner trials choose
        share = [np.bincount(c.ravel(), minlength=5) / c.size for c in chosen]
        mouse_points(choice, x, share, subjects, MODEL_COLOR)
        choice.set_ylim(0, None)
        choice.set_ylabel("share of the unit folds\nthat choose this scale")
        # c: where the likelihood gain is
        keys = [
            "1-10 ms after a spike",
            "11-100 ms after a spike",
            "no spike in 100 ms",
        ]
        for i, key in enumerate(keys):
            e = stats["bin_sets"][key]["chosen, per spike in these bins"]
            low, high = e["interval_95"]
            place.errorbar(i, e["median"], [[e["median"] - low], [high - e["median"]]],
                           fmt="o", color=MODEL_COLOR, capsize=3)  # fmt: skip
            for j, (v, s) in enumerate(zip(e["median_of_each_mouse"], subjects)):
                place.plot(
                    i + 0.15 + 0.12 * j, v, mouse_marker(s), ms=4, mfc="white",
                    mec=MODEL_COLOR,
                )  # fmt: skip
        place.set_xticks(range(3), ["1-10", "11-100", ">100"])
        place.set_xlabel("time since the last spike (ms)")
        place.set_ylabel(
            "held-out bits/spike in these bins,\nchosen scale − exponential"
        )
        # d, e, f: the flash response after the exit minus in the port
        limits = (-1.0, 1.5)
        for axis, key, source, title in (
            (full, "response_check", 1, "model"),
            (
                swap,
                "response_check",
                2,
                "in-port flash kernel after the exit,\nat the observed peak time",
            ),
            (
                own,
                "response_own_check",
                2,
                "in-port flash kernel after the exit,\nat the peak of the model",
            ),
        ):
            unit_strip(axis, 0, change(m["exp"], key, 0), OBSERVED_COLOR, limits)
            for i, s in enumerate((*NAMES, CHOSEN)):
                unit_strip(axis, i + 1, change(m[s], key, source), MODEL_COLOR, limits)
            axis.set_xticks(range(7), ["observed", *ticks, "chosen"], rotation=45)
            axis.set_ylim(*limits)
            axis.set_title(title, fontsize=8)
            axis.set_ylabel("flash response (÷ mean),\npost-exit − in-port")
        for axis in (curve, choice):
            axis.set_xticks(x, ticks)
            axis.set_xlabel("softplus scale (× unit mean)")
        for axis in (curve, place, full, swap, own):
            axis.axhline(0, color=REFERENCE_COLOR, lw=0.8, ls="--", zorder=0)
        label_panels(list(axes.ravel()), x=-0.22)
    print(save_figure(figure, OUT / MODEL / "softplus_scale"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "fit", "predict", "report"))
    parser.add_argument("--session", choices=SESSIONS)
    parser.add_argument("--scale", choices=(*NAMES, CHOSEN))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if dmat.MODEL != MODEL:
        raise SystemExit(f"Set THESIS_GLM_MODEL={MODEL}.")
    if args.command == "report":
        return report()
    if args.session is None or (args.command == "predict" and not args.scale):
        parser.error("--session is required, and --scale for predict")
    if args.command == "predict":
        return predict(args.session, args.scale)
    {"check": check, "fit": fit_scale}[args.command](args.session, args.workers)


if __name__ == "__main__":
    main()
