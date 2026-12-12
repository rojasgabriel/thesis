"""Draw the design matrix of a GLM model for one example trial.

Question: which columns does a model have, and on which events of a trial is
each term on? Every model iteration comes with this picture. The trial and the
spikes of the unit are made up, so there is no data, no fit, no comparison,
baseline, exclusion, or sampling unit. The columns are not made up: they come
from `dmat.build_task_design` and `dmat.build_unit_history`, the functions that
the fit uses, with the settings of the model, so the picture cannot differ
from the fitted design. The values are before the z-score of the fit.

- a: the events of each event term (the times and values that
  `build_task_design` gives to each regressor), and the spikes of the unit. A
  tick has the sign and size of the value of its event; events with value 0
  are left out. Terms with no point events (a column that is 1 over a period,
  the session drift, the exit cosines) are in b only. The recovery counter
  (0 at each flash, up to 1) is drawn on its own 0 to 1 scale under the
  events, with the flash times as light lines.
- b: the columns of each term over the time of the trial, in the order of the
  design, each scaled to its largest absolute value. The fit uses bins up to
  the response entry only. Motion-energy PCs are not built here and are not
  drawn.
- c, d, ...: each distinct basis of the model.

The example trial: flashes in 40-ms slots 0, 2, 3, 6, 8, 11, 13, 14, 17, 19,
22, 24; center entry 60 ms before the first flash; center exit 600 ms and
response entry 1300 ms after it; response left (-1), so the right-choice
columns are 0 in it; previous side right (+1).
It is copied five times, 10 s apart, so the session drift has a range; only
the first copy is drawn.

`--model current` is the design of `dmat.py` as it is; another name is a model
of `models.MODELS`. Writes `figures/glm/models/<model>/design_schematic.svg`.

    uv run python -m thesis.ephys.analyses.glm.design_schematic --model M2
"""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.ephys.analyses.glm import dmat
from thesis.ephys.analyses.glm.main_figure import REGRESSORS
from thesis.ephys.analyses.glm.models import OUT
from thesis.plotting import CONCEPT_COLORS, FIGURE_STYLE, label_panels, save_figure

SLOTS = np.array([0, 2, 3, 6, 8, 11, 13, 14, 17, 19, 22, 24])
ENTRY_S, EXIT_S, RESPONSE_S = -0.06, 0.6, 1.3
COLORS = {"sensory": CONCEPT_COLORS["visual"], "task": CONCEPT_COLORS["task"]}
HISTORY, MOTION = CONCEPT_COLORS["history"], CONCEPT_COLORS["motion energy"]
# What each basis is aligned to, for its time axis; every other basis is a flash's.
BASIS_EVENT = {
    dmat.HOLD: "first flash",
    "withdrawal": "center exit",
    dmat.PORT_ENTRY: "center entry",
    dmat.CHOICE_LEFT: "center exit",
    dmat.EXIT: "center exit",
    dmat.TURN_LEFT: "center exit",
    dmat.COUNTER: "counter",
}


# Names of the terms of `models.py` , not in `REGRESSORS` yet.
LEAN_LABELS = {
    "flash_first": "first flash",
    "flash_other": "all other flashes",
    "flash_later_in_port": "later in-port flashes",
    "flash_post_exit": "post-exit flashes",
    "flash_exit_first": "first post-exit flash",
    "flash_exit_later": "later post-exit flashes",
    dmat.PORT_ENTRY: "port entry",
    dmat.CHOICE_LEFT: "left choice",
    dmat.CHOICE_RIGHT: "right choice",
    dmat.EXIT: "center exit",
    dmat.TURN_LEFT: "left turn",
    dmat.TURN_RIGHT: "right turn",
    dmat.COUNTER: "recovery counter",
}


def label(name: str) -> str:
    # A side kernel at the center exit is a turn, one at the response entry a choice.
    if name in (dmat.CHOICE_LEFT, dmat.CHOICE_RIGHT) and dmat.CHOICE_EVENT == "exit":
        return LEAN_LABELS[name].replace("choice", "turn")
    if name in LEAN_LABELS:
        return LEAN_LABELS[name]
    return REGRESSORS.get(name, (name.replace("_", " "),))[0]


def example_trials() -> tuple[np.ndarray, pd.DataFrame]:
    """Return five copies of the example trial, 10 s apart, as a trial table."""
    alignments = 1.0 + 10.0 * np.arange(5)
    trials = pd.DataFrame(
        {
            "stim_pulse_times_s": [a + dmat.FLASH_SLOT_S * SLOTS for a in alignments],
            "center_entry_s": alignments + ENTRY_S,
            "center_exit_s": alignments + EXIT_S,
            "response_port_entry_s": alignments + RESPONSE_S,
            "response": -1,
            "last_side": 1.0,
            "last_outcome": 1.0,
        }
    )
    return alignments, trials


def video_count() -> int:
    counts = dmat.VIDEO_COMPONENT_COUNTS
    return (
        max(counts, default=0) if isinstance(counts, tuple | list) else int(counts or 0)
    )


def build(settings: dict) -> dict:
    """Build the design of the example trial with the settings of a model."""
    alignments, trials = example_trials()
    events = {}

    def record(name, times, *args, event_values=None, **kwargs):
        events[name] = (np.asarray(times) - alignments[0], event_values)
        return regressor(name, times, *args, event_values=event_values, **kwargs)

    regressor = dmat.EventRegressor
    # Made-up spikes of one unit in the first trial: more after a flash.
    rng = np.random.default_rng(1)
    t = np.arange(-500, 2100) / 1000
    rate = np.full(t.size, 0.012)
    for flash in dmat.FLASH_SLOT_S * SLOTS:
        rate += 0.05 * np.exp(-0.5 * ((t - flash - 0.055) / 0.012) ** 2)
    spikes = t[rng.random(t.size) < rate]
    with dmat.switched(settings):
        with patch.object(dmat, "EventRegressor", record):
            values, manifest = dmat.build_task_design(alignments, trials)
        history = dmat.build_unit_history(alignments, spikes + alignments[0])
        bases = dmat.task_temporal_bases()
        names = [item["name"] for item in manifest]
        shared = {}  # one entry per distinct basis object
        for name in names:
            if name in bases:
                shared.setdefault(id(bases[name]), (bases[name], []))[1].append(name)
        panels = [
            (
                basis,
                terms,
                COLORS[manifest[names.index(terms[0])]["group"]],
                "response entry"
                if terms[0] == dmat.CHOICE_LEFT
                and dmat.CHOICE_EVENT == "response_entry"
                else BASIS_EVENT.get(terms[0], "flash"),
            )
            for basis, terms in shared.values()
        ]
        exit_terms = [
            n for n in names if n in (dmat.RESPONSE_PERIOD, dmat.TURN_DIRECTION)
        ]
        if exit_terms:
            panels.append(
                (dmat.exit_basis(), exit_terms, COLORS["task"], "center exit")
            )
        panels.append((dmat.spike_history_basis(), ["history"], HISTORY, "spike"))
        video = video_count()
        # The counter at each bin of the first trial, for the sawtooth in a.
        counter = (
            dmat.recovery_counter(alignments[:1, None] + t, trials.iloc[:1])[0]
            if dmat.COUNTER in names
            else None
        )
    rows = len(dmat.construct_timebins(dmat.PRE_S, dmat.POST_S, dmat.BINWIDTH_S)[0])
    return dict(
        time_ms=np.arange(rows) * 1000 * dmat.BINWIDTH_S - 1000 * dmat.PRE_S,
        values=values[:rows],
        history=history[:rows],
        manifest=manifest,
        events=events,
        spikes_ms=1000 * spikes,
        panels=panels,
        video=video,
        counter=None if counter is None else counter[:rows],
    )


def basis_title(terms: list[str], count: int) -> str:
    if len(terms) > 2:
        return f"{len(terms)} flash terms: {count} functions each"
    each = " each" if len(terms) > 1 else ""
    return f"{' and '.join(label(t) for t in terms)}: {count} functions{each}"


def draw(model: str, settings: dict) -> Path:
    design = build(settings)
    t, manifest = design["time_ms"], design["manifest"]
    event_rows = [item for item in manifest if item["name"] in design["events"]]
    blocks = [  # (label, color, columns as rows)
        ("intercept", "0.3", np.ones((1, t.size))),
    ]
    cursor = 0
    for item in manifest:
        block = design["values"][:, cursor : cursor + item["columns"]].T
        blocks.append((label(item["name"]), COLORS[item["group"]], block))
        cursor += item["columns"]
    blocks.append(("spike history", HISTORY, design["history"].T))
    gap = 2
    total = sum(len(block) + gap for *_, block in blocks) + gap * bool(design["video"])
    a_rows = len(event_rows) + 1
    counter_height = 1.0 * (design["counter"] is not None)

    with plt.rc_context(FIGURE_STYLE):
        fig = plt.figure(
            figsize=(10, 1.6 + 0.3 * a_rows + counter_height + 0.07 * total)
        )
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=(3.4, 1),
            height_ratios=(0.3 * a_rows + counter_height, 0.07 * total),
            hspace=0.12,
            wspace=0.35,
        )
        if counter_height:  # its own axes under the events, with a 0 to 1 scale
            top = gs[0, 0].subgridspec(
                2, 1, height_ratios=(0.3 * a_rows, counter_height), hspace=0.25
            )
            a = fig.add_subplot(top[0])
            c = fig.add_subplot(top[1], sharex=a)
            for x in 1000 * dmat.FLASH_SLOT_S * SLOTS:
                c.axvline(x, color="0.85", lw=0.6, zorder=0)
            for level in (0, 1):
                c.axhline(level, color="0.6", lw=0.6, ls=":", zorder=0)
            c.plot(t, design["counter"], color=COLORS["sensory"], lw=1.2)
            c.set_ylim(-0.1, 1.15)
            c.set_yticks([0, 1], ["0", "1"])
            c.set_ylabel("recovery\ncounter", color=COLORS["sensory"])
            c.tick_params(labelbottom=False)
            for side in ("top", "right"):
                c.spines[side].set_visible(False)
        else:
            a = fig.add_subplot(gs[0, 0])
        rows = [
            (
                label(item["name"]),
                COLORS[item["group"]],
                *design["events"][item["name"]],
            )
            for item in event_rows
        ]
        rows.append(("spikes of the unit", HISTORY, design["spikes_ms"] / 1000, None))
        for row, (_, color, times, values) in enumerate(rows):
            times = 1000 * np.asarray(times)
            if values is None:
                a.vlines(times, -row - 0.38, -row + 0.38, color=color, lw=1.3)
                continue
            values = np.asarray(values, dtype=float)
            keep = values != 0
            height = 0.42 * values[keep] / np.abs(values[keep]).max()
            a.axhline(-row, color=color, lw=0.4, alpha=0.5)
            a.vlines(times[keep], -row, -row + height, color=color, lw=1.6)
        a.set_yticks(-np.arange(len(rows)), [r[0] for r in rows])
        for tick, row in zip(a.get_yticklabels(), rows, strict=True):
            tick.set_color(row[1])
        a.tick_params(labelbottom=False, left=False)
        a.set_ylim(-len(rows) + 0.4, 0.6)

        b = fig.add_subplot(gs[1, 0], sharex=a)
        offset, ticks = 0, []
        for name, color, block in blocks:
            peak = np.abs(block).max() or 1
            scale = 0.9 if block.min() >= 0 else 0.45
            for i, column in enumerate(block):
                b.plot(t, -(offset + i) + scale * column / peak, color=color, lw=0.7)
            n = len(block)
            text = (
                f"{name}\n{n} columns"
                if n > 1
                else name
                if name == "intercept"
                else f"{name}, 1 column"
            )
            ticks.append((-(offset + (n - 1) / 2), text, color))
            offset += n + gap
        if design["video"]:
            ticks.append(
                (-offset, f"motion energy: {design['video']} PCs, not drawn", MOTION)
            )
            offset += gap
        b.set_yticks([y for y, _, _ in ticks], [text for _, text, _ in ticks])
        for tick, (_, _, color) in zip(b.get_yticklabels(), ticks, strict=True):
            tick.set_color(color)
        b.tick_params(left=False)
        b.set_ylim(-offset + gap - 0.5, 1.2)
        b.set_xlabel("time from the first flash (ms)")
        b.set_xlim(t[0], 1000 * RESPONSE_S + 60)
        for axis in (a, b):
            for x in (ENTRY_S, EXIT_S, RESPONSE_S):
                axis.axvline(1000 * x, color="0.55", lw=0.7, ls="--", zorder=0)
        for x, text in (
            (ENTRY_S, "center\nentry"),
            (EXIT_S, "center\nexit"),
            (RESPONSE_S, "response\nentry"),
        ):
            a.text(
                1000 * x, 0.7, text, ha="center", va="bottom", fontsize=7, color="0.35"
            )

        right = gs[:, 1].subgridspec(len(design["panels"]), 1, hspace=1.0)
        basis_axes = []
        for i, (basis, terms, color, event) in enumerate(design["panels"]):
            axis = fig.add_subplot(right[i])
            axis.plot(1000 * basis.basis_time, basis.basis, color=color, lw=1)
            axis.set_xlabel(
                "lag (ms)" if event == "counter" else f"time from {event} (ms)"
            )
            axis.set_ylabel("basis function")
            axis.text(
                0,
                1.06,
                basis_title(terms, basis.basis.shape[1]),
                transform=axis.transAxes,
                color=color,
                fontsize=7,
            )
            basis_axes.append(axis)
        label_panels([a, b], x=-0.3, y=1.02)
        label_panels([None, None, *basis_axes], x=-0.32, y=1.06)
        return save_figure(fig, OUT / model / "design_schematic")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="current")
    model = parser.parse_args().model
    if model == "current":
        settings = {}
    else:
        from thesis.ephys.analyses.glm import models

        settings = models.MODELS[model]
    with dmat.switched(settings):  # the labels read the model's settings too
        print(draw(model, settings))


if __name__ == "__main__":
    main()
