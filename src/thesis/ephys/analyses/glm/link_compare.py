"""Compare the exponential and softplus links of the model.

Question: is the exponential link of the model supported by the data, or does
a softplus link predict the spikes as well? With the exponential link every
term multiplies the firing rate, so a term that raises the firing rate after
the center exit also scales the flash response; with softplus the terms add
when the drive is high. Does the larger flash response after the exit in the
model depend on this choice?

Limit (2026-12-18): this comparison cannot answer the question. The softplus
gives the expected spikes in a 1-ms bin, and it is almost linear only at about
1 spike per bin (1000 spikes/s) or more. At the firing rates of these units
(largest value of the mean model trace: median 9, at most 129 spikes/s) it
differs from the exponential by 0.5 % (median) to 6 % (largest) in its local
gain. A test of additive terms needs a softplus scaled to the firing rate of
each unit.

Comparison: the model (`models.MODELS`, default M5) fit twice to the same
units with the same design, penalty grid, splits and folds (`fit.py`): once
with the exponential link (`all_fit_me/`), once with softplus
(`THESIS_GLM_LINK=softplus`, `all_fit_me_softplus/`).

- Panel a: held-out bits/spike of each unit, exponential against softplus
  (mean over the ten cross-validation folds; error bars: SEM over the folds,
  on both axes). Dashed line: the diagonal. Every unit with a fit of both links.
- Panel b: the flash response after the exit minus the response in the port,
  for each unit: observed, the held-out prediction of the exponential model and
  of the softplus model. Measure, flashes and periods: those of
  `exit_flash_gain.py` (firing rate ÷ unit mean; response = split-half window
  peak, searched from 0 to 120 ms, minus the baseline; the first flash of a
  trial is not used). Each model has two values: in the window of the observed
  peak, and at its own peak ("own peak" in the JSON). Baseline: the shared
  pre-stimulus baseline (Gabriel, 2026-12-17), the -40 to 0 ms before the
  first flash of the trial, the same value for both periods (for a model, the
  same window of its prediction). It cancels in the post-exit minus in-port
  difference, which is then the difference of the window peaks. The 40 ms
  before each flash is in the JSON as a check.
- Panel c: the same difference for each link's counterfactual prediction in
  which every flash after the exit gets the in-port flash kernel of its fold
  (`exit_flash_gain.py`). What stays comes from the other terms through the
  link.

Units: all units with a fit and a mean firing rate of
`exit_flash_gain.MIN_RATE_HZ` or more (no excited/suppressed split), the four
sessions of `SESSIONS`, all mice pooled; the sampling unit is the unit. Pairs
are by unit. Statistics: pooled median of the paired unit differences with the
hierarchical-bootstrap 95% interval (mice, then units;
`plotting.hierarchical_interval`).

Inputs: the fold checkpoints of both fits and the unit values of
`exit_flash_gain.py` run once with each link:

    THESIS_GLM_MODEL=M5 uv run python -m thesis.ephys.analyses.glm.exit_flash_gain
    THESIS_GLM_MODEL=M5 THESIS_GLM_LINK=softplus \\
        uv run python -m thesis.ephys.analyses.glm.exit_flash_gain
    uv run python -m thesis.ephys.analyses.glm.link_compare

Writes results/glm/models/<model>/link_compare.json and
figures/glm/models/<model>/link_compare.svg.
"""

from __future__ import annotations

import argparse
import json
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses.glm import fit
from thesis.ephys.analyses.glm.exit_flash_gain import GROUPS, PERIODS, measures
from thesis.ephys.analyses.glm.models import OUT
from thesis.plotting import (
    FIGURE_STYLE,
    MODEL_COLOR,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    hierarchical_interval,
    label_panels,
    mouse_marker,
    save_figure,
    unit_strip,
)

LINKS = {"exp": "", "softplus": "_softplus"}  # link: suffix of its outputs
GROUP = "all"


def fold_scores(model: str) -> dict:
    """Return {link: {(session, unit): record}} of the cross-validated fits."""
    out = {}
    for link, suffix in LINKS.items():
        out[link] = {
            (name, int(r["unit_id"])): r
            for name in SESSIONS
            for r in fit.load_unit_records(
                OUT / model / name / f"all_fit_me{suffix}/checkpoints",
                "unit_*_folds.json",
            )
        }
    return out


def group_ids(data) -> list[list[int]]:
    """The unit ids of each session that `measures(data, GROUP)` keeps, in order."""
    rule = GROUPS[GROUP][1]
    return [
        [
            u["id"]
            for u in d["units"]
            if rule(u) and all(np.isfinite(u["trace", p]).all() for p in PERIODS)
        ]
        for d in data
    ]


def responses(model: str) -> tuple[list[str], dict]:
    """Return the subjects and, per series, the post-exit minus in-port response."""
    data, ids = {}, {}
    for link, suffix in LINKS.items():
        path = OUT / model / f"exit_flash_gain{suffix}_units.pkl"
        data[link] = pickle.loads(path.read_bytes())
        ids[link] = group_ids(data[link])
    if ids["exp"] != ids["softplus"]:
        raise ValueError("The two links keep different units; pair them by id.")
    m = {link: measures(d, GROUP) for link, d in data.items()}

    def change(link, source, key="response"):
        return [v[:, 1, source] - v[:, 0, source] for v in m[link][key]]

    sources = {
        "observed": ("exp", 0),
        "model, exp": ("exp", 1),
        "model, softplus": ("softplus", 1),
        "in-port flash kernel, exp": ("exp", 2),
        "in-port flash kernel, softplus": ("softplus", 2),
    }
    series = {name: change(*at) for name, at in sources.items()}
    for label, key in (
        ("own peak", "response_own"),
        ("check: 40 ms before each flash", "response_check"),
    ):
        for name, at in sources.items():
            series[f"{name} ({label})"] = change(*at, key)
    observed_softplus = change("softplus", 0)
    if not all(
        np.allclose(a, b) for a, b in zip(series["observed"], observed_softplus)
    ):
        raise ValueError("The observed responses of the two runs differ.")
    return m["exp"]["subjects"], series


def report(model: str, scores: dict, subjects, series) -> dict:
    keys = sorted(set(scores["exp"]) & set(scores["softplus"]))
    by_mouse = {}
    for key in keys:
        by_mouse.setdefault(key[0], []).append(key)
    stats = {
        "model": model,
        "units_of_each_mouse_fit": ", ".join(
            f"{name.split('_')[0]} {len(v)}" for name, v in by_mouse.items()
        ),
    }
    for metric in ("bits_per_spike_mean", "deviance_explained_mean"):
        values = {
            link: [
                np.array([scores[link][k][metric] for k in v])
                for v in by_mouse.values()
            ]
            for link in LINKS
        }
        diff = [s - e for s, e in zip(values["softplus"], values["exp"])]
        stats[metric.removesuffix("_mean")] = {
            "median_exp": float(np.median(np.concatenate(values["exp"]))),
            "median_softplus": float(np.median(np.concatenate(values["softplus"]))),
            "softplus_minus_exp": hierarchical_interval(diff),
            "units_softplus_better": int((np.concatenate(diff) > 0).sum()),
            "units": int(sum(len(d) for d in diff)),
        }
    stats["post_exit_minus_in_port_response"] = {
        "units_of_each_mouse": ", ".join(
            f"{s} {len(v)}" for s, v in zip(subjects, series["observed"], strict=True)
        ),
        **{name: hierarchical_interval(v) for name, v in series.items()},
        "model softplus minus model exp": hierarchical_interval(
            [s - e for s, e in zip(series["model, softplus"], series["model, exp"])]
        ),
    }
    return stats


def plot(scores: dict, subjects, series):
    with plt.rc_context(FIGURE_STYLE):
        figure, (scatter, strip, counter) = plt.subplots(
            1, 3, figsize=(11.5, 3.6), width_ratios=(1, 1.5, 0.7), layout="constrained"
        )
        # a: held-out bits/spike of each unit, both links.
        keys = sorted(set(scores["exp"]) & set(scores["softplus"]))
        names = list(dict.fromkeys(k[0] for k in keys))
        for index, name in enumerate(names):
            ks = [k for k in keys if k[0] == name]
            x, y = (
                np.array(
                    [
                        [scores[link][k][f"bits_per_spike_{s}"] for k in ks]
                        for s in ("mean", "sem")
                    ]
                )
                for link in LINKS
            )
            scatter.errorbar(
                x[0],
                y[0],
                xerr=x[1],
                yerr=y[1],
                fmt=mouse_marker(name.split("_")[0], index),
                ms=3,
                color=MODEL_COLOR,
                mfc="none",
                alpha=0.5,
                elinewidth=0.5,
                lw=0,
            )
        low, high = scatter.get_xlim()
        scatter.plot(
            [low, high], [low, high], ls="--", color=REFERENCE_COLOR, lw=0.8, zorder=0
        )
        scatter.set_xlabel("held-out bits/spike, exponential link")
        scatter.set_ylabel("held-out bits/spike, softplus link")
        scatter.text(
            0.03,
            0.97,
            f"{len(keys)} units, {len(names)} mice",
            transform=scatter.transAxes,
            va="top",
            fontsize=7,
        )
        # b: the post-exit increase of the flash response, observed and both models.
        columns = (
            "observed",
            "model, exp",
            "model, exp (own peak)",
            "model, softplus",
            "model, softplus (own peak)",
        )
        for i, name in enumerate(columns):
            unit_strip(
                strip, i, series[name], OBSERVED_COLOR if i == 0 else MODEL_COLOR
            )
        strip.set_xticks(
            range(5),
            ["observed", "exp,\nobserved\npeak time", "exp,\nown\npeak"]
            + ["softplus,\nobserved\npeak time", "softplus,\nown\npeak"],
        )
        strip.set_ylabel("flash response, post-exit − in-port\n(firing rate ÷ mean)")
        # c: the same with the in-port flash kernel after the exit.
        counter.sharey(strip)  # before the points, so the limits hold both panels
        for i, link in enumerate(LINKS):
            unit_strip(counter, i, series[f"in-port flash kernel, {link}"], MODEL_COLOR)
        counter.set_xticks(range(2), ["exponential", "softplus"])
        counter.set_title("model, in-port flash kernel\nafter the exit", fontsize=8)
        for axis in (strip, counter):
            axis.axhline(0, color=REFERENCE_COLOR, lw=0.8, ls="--", zorder=0)
        label_panels([scatter, strip, counter], x=-0.2)
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="M5")
    args = parser.parse_args()
    scores = fold_scores(args.model)
    subjects, series = responses(args.model)
    stats = report(args.model, scores, subjects, series)
    output = OUT / args.model / "link_compare.json"
    output.write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(output)
    print(
        save_figure(plot(scores, subjects, series), OUT / args.model / "link_compare")
    )


if __name__ == "__main__":
    main()
