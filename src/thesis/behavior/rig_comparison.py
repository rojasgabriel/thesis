"""Do the mice learn and perform differently on the three behavior rigs?

Question: is there a rig effect on performance, on the required wait the mice
reach, and on the number of trials they complete?

Confound: each mouse trains on one rig, so a rig difference is also a mouse
difference. The cohorts are not grouped by rig: the cohorts of 2026-02-17 and
2026-05-26 started on all three rigs on the same day. The first and last
session dates of each rig are printed.

- Sessions: all Chipmunk sessions of the GRB mice with `setting_task_mode`
  discrimination. The rig is `Dataset.setup_name` (three misspelled mercury
  names were fixed in the database on 2026-12-07); sessions with no rig name
  are out. Each mouse gets the rig
  of most of its sessions; its sessions on another rig are out (GRB050 has 24
  of 150 on venus; other mice have at most 2).
- Training day: the order of a mouse's discrimination sessions (1 = first).
- Performance: the fraction rewarded of the easy completed trials, with
  |flash rate − boundary| ≥ `EASY_HZ` (so the difficulty schedule does not set
  it), one value per session. Visual, auditory and multisensory trials pooled.
- Wait reached: the median `required_wait_time` of the session's trials. Not
  the largest: three sessions have a typed setting far off (3, 40 and 210 s in
  GRB053, GRB068 and GRB036), and the median is robust to it.
- Trials completed: trials with no early withdrawal and a left or right choice.
- Curves (top): each mouse is a thin line, the rig median over mice a thick
  line, at days with at least `MIN_MICE` mice of the rig.
- Points (bottom): one point per mouse, the median of its sessions on the
  matched training days `WINDOW` (gray in the curves; mice without a session
  on each of those days are out), and the rig median. Not the last sessions of
  each mouse: training length differs by rig (the newest earth mice have 12-16
  days), so the last sessions would compare learning stages.
  The sampling unit is the mouse. Kruskal–Wallis test over the mice of the
  three rigs.

Writes `figures/behavior/rig_comparison.svg` and
`results/behavior/rig_comparison.csv` (one row per session).

    THESIS_CACHE_DIR=figures/cache uv run python -m thesis.behavior.rig_comparison
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import kruskal

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.ephys.cache import cached
from thesis.plotting import FIGURE_STYLE, label_panels, save_figure

RIG_COLORS = {"earth": "#E69F00", "mercury": "#0072B2", "venus": "#CC79A7"}
EASY_HZ = 6.0
WINDOW = (11, 25)
MIN_MICE = 3
MEASURES = {
    "performance": "fraction correct (easy trials)",
    "wait_s": "required wait (s)",
    "completed": "trials completed",
}
OUTPUT = Path("results/behavior/rig_comparison")


@cached
def _trials() -> pd.DataFrame:
    import labdata  # noqa: F401
    from labdata.schema import Dataset
    from chipmunk import Chipmunk

    sessions = (
        Chipmunk & "subject_name like 'GRB%'" & "setting_task_mode = 'discrimination'"
    )
    rigs = pd.DataFrame(
        (Dataset & sessions.proj()).fetch(
            "subject_name", "session_name", "setup_name", as_dict=True
        )
    )
    tables = []
    for subject in sorted(rigs["subject_name"].unique()):
        query = (
            Chipmunk.trial_query(subject_name=subject)
            & "setting_task_mode = 'discrimination'"
        )
        table = (
            query.proj(
                "early_withdrawal",
                "response",
                "rewarded",
                "stim_rate_vision",
                "stim_rate_audio",
                "category_boundary",
            )
            .fetch(format="frame")
            .reset_index()
        )
        # A left join: old sessions have no required wait.
        waits = query.proj("required_wait_time").fetch(format="frame").reset_index()
        keys = ["subject_name", "session_name", "trial_num"]
        tables.append(
            table.merge(waits[[*keys, "required_wait_time"]], on=keys, how="left")
        )
    trials = pd.concat(tables, ignore_index=True)
    return trials.merge(
        rigs.drop_duplicates(["subject_name", "session_name"]), how="left"
    )


def session_table(trials: pd.DataFrame) -> pd.DataFrame:
    """Return one row per session: rig, training day and the three measures."""
    trials = trials.copy()
    trials["rig"] = trials["setup_name"]
    trials = trials[trials["rig"].isin(RIG_COLORS)]
    rate = (
        trials["stim_rate_vision"]
        .astype(float)
        .fillna(trials["stim_rate_audio"].astype(float))
    )
    completed = (trials["early_withdrawal"] == 0) & trials["response"].isin((-1, 1))
    easy = completed & (
        (rate - trials["category_boundary"].astype(float)).abs() >= EASY_HZ
    )
    trials = trials.assign(completed=completed, easy=easy)
    by = trials.groupby(["subject_name", "session_name"])
    sessions = pd.DataFrame(
        {
            "rig": by["rig"].first(),
            "completed": by["completed"].sum(),
            "easy_trials": by["easy"].sum(),
            "performance": trials[easy]
            .groupby(["subject_name", "session_name"])["rewarded"]
            .mean(),
            "wait_s": by["required_wait_time"].median(),
        }
    ).reset_index()
    main = sessions.groupby("subject_name")["rig"].agg(
        lambda r: r.value_counts().index[0]
    )
    sessions = sessions[sessions["rig"] == sessions["subject_name"].map(main)]
    sessions = sessions[sessions["completed"] > 0].sort_values(
        ["subject_name", "session_name"]
    )
    sessions["day"] = sessions.groupby("subject_name").cumcount() + 1
    return sessions.reset_index(drop=True)


def mouse_table(sessions: pd.DataFrame) -> pd.DataFrame:
    """Return the median of each mouse over the `WINDOW` training days."""
    window = sessions[sessions["day"].between(*WINDOW)]
    days = window.groupby("subject_name")["day"].transform("nunique")
    window = window[days == WINDOW[1] - WINDOW[0] + 1]
    return (
        window.groupby(["rig", "subject_name"])[list(MEASURES)].median().reset_index()
    )


def plot(sessions: pd.DataFrame, mice: pd.DataFrame) -> plt.Figure:
    rigs = list(RIG_COLORS)
    with plt.rc_context(FIGURE_STYLE):
        figure, axes = plt.subplots(2, 3, figsize=(9, 5.4), layout="constrained")
        for column, (measure, label) in enumerate(MEASURES.items()):
            curves, strip = axes[0, column], axes[1, column]
            for rig, color in RIG_COLORS.items():
                own = sessions[sessions["rig"] == rig].dropna(subset=[measure])
                for _, mouse in own.groupby("subject_name"):
                    curves.plot(
                        mouse["day"], mouse[measure], color=color, lw=0.5, alpha=0.3
                    )
                by_day = own.groupby("day")[measure]
                median = by_day.median()[by_day.count() >= MIN_MICE]
                curves.plot(median.index, median.to_numpy(), color=color, lw=2)
            curves.set(xlabel="training day", ylabel=label)
            curves.axvspan(*WINDOW, color="0.92", zorder=-1, lw=0)

            groups = []
            rng = np.random.default_rng(0)
            for position, rig in enumerate(rigs):
                values = mice.loc[mice["rig"] == rig, measure].dropna().to_numpy()
                groups.append(values)
                jitter = rng.uniform(-0.15, 0.15, len(values))
                strip.scatter(
                    position + jitter,
                    values,
                    s=14,
                    color=RIG_COLORS[rig],
                    alpha=0.7,
                    lw=0,
                )
                if len(values):
                    strip.plot(
                        [position - 0.3, position + 0.3],
                        [np.median(values)] * 2,
                        color="black",
                        lw=1.5,
                    )
            p = kruskal(*[g for g in groups if len(g)]).pvalue
            strip.set_xticks(
                range(len(rigs)), [f"{r}\n{len(g)} mice" for r, g in zip(rigs, groups)]
            )
            strip.set(ylabel=f"{label}\n(median, days {WINDOW[0]}-{WINDOW[1]})")
            strip.text(
                0.98,
                1.02,
                f"Kruskal–Wallis p = {p:.2g}",
                transform=strip.transAxes,
                ha="right",
                va="bottom",
            )
            for tick, rig in zip(strip.get_xticklabels(), rigs):
                tick.set_color(RIG_COLORS[rig])
        axes[0, 0].set_ylim(0.4, 1.0)
        axes[0, 0].axhline(0.5, color="0.65", ls="--", lw=0.8)
        # Rig labels at the ends of the median curves of panel b.
        for rig, color in RIG_COLORS.items():
            own = sessions[sessions["rig"] == rig].groupby("day")["wait_s"]
            median = own.median()[own.count() >= MIN_MICE]
            axes[0, 1].text(
                median.index[-1] + 2, median.iloc[-1] + 0.03, rig, color=color
            )
        label_panels(axes.flat)
    return figure


def main() -> None:
    sessions = session_table(_trials())
    mice = mouse_table(sessions)
    csv = OUTPUT.with_suffix(".csv")
    csv.parent.mkdir(parents=True, exist_ok=True)
    sessions.to_csv(csv, index=False)
    dates = (
        sessions.assign(date=sessions["session_name"].str[:8])
        .groupby("rig")
        .agg(
            mice=("subject_name", "nunique"),
            sessions=("session_name", "size"),
            first=("date", "min"),
            last=("date", "max"),
        )
    )
    print(dates.to_string())
    print(mice.groupby("rig")[list(MEASURES)].median().round(3).to_string())
    print(save_figure(plot(sessions, mice), OUTPUT))


if __name__ == "__main__":
    main()
