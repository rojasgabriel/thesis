"""Compare the collinearity of the GLM designs with the previous design.

Question: do the designs (`models.py`: M0, M1, M2) remove the collinearity
of the previous design (the defaults of `dmat.py`), where several flash terms sit on the same
flashes and long task terms overlap? In these designs each flash is in
exactly one flash term, and there are no task terms and no video.

Comparison: the previous design against M0, M1 and M2, in the same units and
on the same rows. The statistics are those of `collinearity.py` (see there
for the definitions); this script makes no new computation.

- Panel a: the generalized variance inflation factor of each term,
  GVIF^(1/p) for a term of p columns, for each design. One point per unit
  (the spike-history columns differ between units), units of all mice
  pooled, mouse = marker; black line: the pooled median. Dashed lines: the
  usual limits 5 and 10.
- Panels b, c: the first canonical correlation of each pair of terms (the
  largest correlation between a weighted sum of the columns of one term and
  a weighted sum of the columns of the other), the median over the pooled
  units, for the previous design and for M2. The flash terms of M2 are on
  separate flashes, but a kernel lasts 150 ms and the flashes of a train are
  some 40 ms apart, so these pairs are above 0.

Units: the units of the all-units fit of the previous design (`fit.py`), which
the fits of `models.py` also select. Rows: the valid bins of all trials of that fit
(the windows of these designs are links to those of the previous design).
There is no baseline, event alignment, or exclusion beyond those of the fit.
The sampling unit is the unit.

Inputs: `results/glm/models/<design>/<subject>_<session>/collinearity.npz`, from
`collinearity.py` with `--out results/glm/models/<design>` (for the previous
design `--root results/glm --out results/glm/models/current`). Writes
`figures/glm/models/collinearity.svg` and `results/glm/models/collinearity.json`.

    uv run python -m thesis.ephys.analyses.glm.design_collinearity

`--committee` (2026-12-11): the terms of the models of the committee meeting
(`models.py`: choice kernels before the response entry, with and without
the cut at the first flash, the center-exit kernel, the left-turn and
right-turn kernels, the recovery counter), with M5, M5_CHOICE_PRE and
M5_CHOICE_FLASH on the same scale. For each of those terms: GVIF^(1/p) and its first
canonical correlation with each other term of `PARTNERS`, the median over
units, per mouse and pooled. Inputs: `collinearity.py --out
results/glm/models/collinearity_committee/<model>`. Writes
`results/glm/models/collinearity_committee.json`; no figure.
"""

from __future__ import annotations

import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from thesis.ephys.analyses.glm.collinearity import VIF_LIMITS
from thesis.ephys.analyses.glm.collinearity_figure import TERMS
from thesis.ephys.analyses.glm.flash_kernels import SESSIONS
from thesis.ephys.analyses.glm.models import OUT
from thesis.plotting import (
    CONCEPT_COLORS,
    FIGURE_STYLE,
    label_panels,
    mouse_marker,
    save_figure,
)

VISUAL, HISTORY = CONCEPT_COLORS["visual"], CONCEPT_COLORS["history"]
# Design: (name in the figure, {key in the npz: (label, color)}), in the order of the terms.
DESIGNS = {
    # "current" is the results key of 2026-11-30 for the previous design.
    "current": ("previous design", TERMS),
    "M0": (
        "M0: one flash kernel",
        {"visual_flash": ("every flash", VISUAL), "history": TERMS["history"]},
    ),
    "M1": (
        "M1: two flash kernels",
        {
            "flash_first": ("first flash", VISUAL),
            "flash_other": ("all other flashes", VISUAL),
            "history": TERMS["history"],
        },
    ),
    "M2": (
        "M2: three flash kernels",
        {
            "flash_first": ("first flash", VISUAL),
            "flash_later_in_port": ("later flashes in port", VISUAL),
            "flash_post_exit": ("flashes after the exit", VISUAL),
            "history": TERMS["history"],
        },
    ),
}


def load(design: str) -> dict:
    """Return the GVIF and pair values of one design, units of all mice pooled."""
    terms = DESIGNS[design][1]
    subjects, gvif, pairs = [], [], []
    for session in SESSIONS:
        z = np.load(OUT / design / session / "collinearity.npz")
        order = [list(z["regressors"]).index(key) for key in terms]
        subjects += [session.split("_")[0]] * len(z["gvif"])
        gvif.append(z["gvif"][:, order])
        pairs.append(z["unit_shared_directions"][:, order][:, :, order])
    return dict(
        subjects=np.asarray(subjects), gvif=np.vstack(gvif), pairs=np.vstack(pairs)
    )


def summary(design: str, data: dict) -> dict:
    """Return the medians of each term and the pooled pair values of one design."""
    labels = [label for label, _ in DESIGNS[design][1].values()]
    mice = list(dict.fromkeys(data["subjects"]))
    pairs = np.median(data["pairs"], axis=0)
    rows, cols = np.tril_indices(len(labels), -1)
    order = np.argsort(pairs[rows, cols])[::-1]
    return {
        "units": {m: int(np.sum(data["subjects"] == m)) for m in mice},
        "non_finite_values": int(np.sum(~np.isfinite(data["gvif"]))),
        "gvif_per_column": {
            label: {
                "pooled_median": float(np.median(data["gvif"][:, j])),
                "mouse_medians": {
                    m: float(np.median(data["gvif"][data["subjects"] == m, j]))
                    for m in mice
                },
                "max": float(data["gvif"][:, j].max()),
            }
            for j, label in enumerate(labels)
        },
        "first_canonical_correlation_pooled_median": [
            {
                "between": [labels[rows[i]], labels[cols[i]]],
                "value": float(pairs[rows[i], cols[i]]),
            }
            for i in order
        ],
    }


COMMITTEE = (
    "M5",
    "M5_CHOICE_PRE",
    "M5_CHOICE_FLASH",
    *(
        f"M5_CHOICE_ENTRY_{ms}{variant}"
        for ms in ("050", "100", "150", "200")
        for variant in ("", "_EXIT", "_TURN", "_CUT", "_CUT_TURN")
        if not (ms == "200" and variant.startswith("_CUT"))
    ),
    "M5_COUNTER_150",
    "M5_COUNTER_250",
)
NEW_TERMS = (
    "choice_left",
    "choice_right",
    "center_exit",
    "turn_left",
    "turn_right",
    "recovery_counter",
)
PARTNERS = (
    "flash_first",
    "port_entry",
    "flash_later_in_port",
    "flash_post_exit",
    *NEW_TERMS,
)


def committee() -> None:
    """Write the GVIF and canonical correlations of the terms of the committee models."""
    root = OUT / "collinearity_committee"

    def medians(values, subjects):
        return {
            "pooled": round(float(np.median(values)), 3),
            **{
                m: round(float(np.median(values[subjects == m])), 3)
                for m in dict.fromkeys(subjects)
            },
        }

    stats = {}
    for model in COMMITTEE:
        files = [np.load(root / model / s / "collinearity.npz") for s in SESSIONS]
        names = list(files[0]["regressors"])
        if any(list(z["regressors"]) != names for z in files):
            raise ValueError(f"{model}: the terms differ between sessions.")
        subjects = np.concatenate(
            [[s.split("_")[0]] * len(z["gvif"]) for s, z in zip(SESSIONS, files)]
        )
        gvif = np.vstack([z["gvif"] for z in files])
        pairs = np.vstack([z["unit_shared_directions"] for z in files])
        if not np.isfinite(gvif).all():
            raise ValueError(f"{model}: non-finite GVIF.")
        stats[model] = {
            term: {
                "gvif_per_column": medians(gvif[:, names.index(term)], subjects),
                "canonical_r": {
                    other: medians(
                        pairs[:, names.index(term), names.index(other)], subjects
                    )
                    for other in PARTNERS
                    if other in names and other != term
                },
            }
            for term in NEW_TERMS
            if term in names
        }
    (OUT / "collinearity_committee.json").write_text(json.dumps(stats, indent=1))
    for model, terms in stats.items():
        for term, entry in terms.items():
            r = "  ".join(
                f"{o}={v['pooled']:.2f}" for o, v in entry["canonical_r"].items()
            )
            gvif = entry["gvif_per_column"]["pooled"]
            print(f"{model:24s} {term:17s} gvif={gvif:.2f}  {r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--committee", action="store_true")
    if parser.parse_args().committee:
        committee()
        return
    data = {design: load(design) for design in DESIGNS}
    stats = {design: summary(design, data[design]) for design in DESIGNS}
    (OUT / "collinearity.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({d: s["non_finite_values"] for d, s in stats.items()}))
    mice = list(stats["current"]["units"])
    high = max(d["gvif"].max() for d in data.values())
    with plt.rc_context(FIGURE_STYLE):
        fig = plt.figure(figsize=(13, 6), layout="constrained")
        grid = fig.add_gridspec(1, 3, width_ratios=(1, 1.1, 0.5))
        stack = grid[0].subgridspec(
            len(DESIGNS), 1, height_ratios=[len(t) + 1 for _, t in DESIGNS.values()]
        )
        strips = []
        rng = np.random.default_rng(0)
        for row, (design, (name, terms)) in enumerate(DESIGNS.items()):
            a = fig.add_subplot(stack[row], sharex=strips[0] if strips else None)
            d = data[design]
            for j, (label, color) in enumerate(terms.values()):
                for index, mouse in enumerate(mice):
                    v = d["gvif"][d["subjects"] == mouse, j]
                    a.scatter(
                        v,
                        j + rng.uniform(-0.28, 0.28, len(v)),
                        s=6,
                        marker=mouse_marker(mouse, index),
                        color=color,
                        alpha=0.3,
                        lw=0,
                    )
                median = np.median(d["gvif"][:, j])
                a.plot([median] * 2, [j - 0.4, j + 0.4], color="black", lw=1.5)
            for lim in VIF_LIMITS:
                a.axvline(lim, color="0.5", ls="--", lw=0.8)
            a.set_yticks(range(len(terms)), [label for label, _ in terms.values()])
            for tick, (_, color) in zip(
                a.get_yticklabels(), terms.values(), strict=True
            ):
                tick.set_color(color)
            a.set_ylim(len(terms) - 0.5, -0.5)
            a.set_title(name, loc="left", fontsize=8)
            strips.append(a)
        a.set_xscale("log")
        a.set_xlim(0.9, max(12, high * 1.2))
        a.set_xticks([1, 2, 5, 10], ["1", "2", "5", "10"])
        a.set_xlabel("variance inflation, GVIF^(1/p)")
        for s in strips[:-1]:
            s.tick_params(labelbottom=False)
        units = stats["current"]["units"]
        a.legend(
            handles=[
                Line2D([], [], ls="", marker=mouse_marker(m, i), color="0.4", label=m)
                for i, m in enumerate(mice)
            ]
            + [Line2D([], [], color="black", lw=1.5, label="pooled median")],
            title=f"{sum(units.values())} units, {len(mice)} mice",
            fontsize=7,
            title_fontsize=7,
            ncol=2,
            # Over the dashed limits, not over the units.
            framealpha=1,
            edgecolor="none",
            loc="lower right",
        )
        heatmaps = []
        for column, design in ((1, "current"), (2, "M2")):
            h = fig.add_subplot(grid[column])
            terms = DESIGNS[design][1]
            labels = [label for label, _ in terms.values()]
            colors = [color for _, color in terms.values()]
            # Lower triangle without the empty first row and last column.
            s = np.median(data[design]["pairs"], axis=0)
            s[np.triu_indices_from(s)] = np.nan
            s = s[1:, :-1]
            image = h.imshow(s, vmin=0, vmax=1, cmap="Greys")
            for i, j in zip(*np.tril_indices_from(s), strict=True):
                h.text(
                    j,
                    i,
                    f"{s[i, j]:.2f}".lstrip("0"),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if s[i, j] > 0.6 else "black",
                )
            ticks = np.arange(len(labels) - 1)
            h.set_xticks(ticks, labels[:-1], rotation=60, ha="right", fontsize=7)
            h.set_yticks(ticks, labels[1:], fontsize=7)
            for tick, color in zip(h.get_xticklabels(), colors[:-1], strict=True):
                tick.set_color(color)
            for tick, color in zip(h.get_yticklabels(), colors[1:], strict=True):
                tick.set_color(color)
            h.set_title(DESIGNS[design][0], loc="left", fontsize=8)
            for side in ("top", "right"):
                h.spines[side].set_visible(False)
            heatmaps.append(h)
        fig.colorbar(
            image,
            ax=heatmaps,
            shrink=0.6,
            label="largest correlation between the two terms (median over units)",
        )
        # Left of the term names.
        label_panels([strips[0]], x=-0.42, y=1.08)
        label_panels([None, *heatmaps], x=-0.3, y=1.02)
        print(save_figure(fig, OUT / "collinearity"))


if __name__ == "__main__":
    main()
