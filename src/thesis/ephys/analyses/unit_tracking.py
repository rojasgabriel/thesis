"""What following one V1 unit over weeks shows about its flash response.

Question: UnitMatch (`preprocessing/unit_match.py`) links units of sessions
that were sorted one by one, from their waveforms only. Is a linked unit the
same unit? And does a unit keep its flash response and its post-exit change
(post-exit − in-port) over days?

Sessions: all sessions in the UnitMatch tables, not only the main session of
each mouse (`thesis.behavior.trials.SESSIONS`): GRB064 (15 sessions over 68
days) and GRB061 (6 over 8 days). GRB064 0826 has no task pulses, so no flash
response.

Units: quality criterion 1 (UnitCount), the UnitMatch input. A track is one
UnitMatch "intermediate" ID; a track with two units in one session (a split
or a merge) is left out of the response analyses. Every response measure uses
all units with a mean rate of `MIN_RATE` spikes/s or more, with no split by
the sign of the flash response. The split (StimulusResponse rule) is only a
printed check in the report. Pairs:
- same unit: two sessions of one track;
- neighbor: units of two different tracks in two sessions, with centroids
  less than `NEIGHBOR_UM` apart (UnitMatch centroids, before drift
  correction): the closest units that are not the same unit;
- other unit: the later session has another unit of the same session in place
  of the same unit, never the unit itself (`other_unit`, `N_BOOT` random draws
  in each pair of sessions). A pair of sessions with one unit has no such value;
  the report gives the number of these pairs.

Events and trials: first flash = the first flash of each saved task trial
(`task_events.fetch_task_stimulus_pulses`). Post-exit change: completed trials
(no early withdrawal, a left or right response); in each, the last flash whose
window (-40 to 120 ms) is in the port, and the first flash whose window starts
at or after the center exit and ends before the response entry. Both come 160 ms
or more after the flash before (`GAP_MIN_MS`; the first flash of a train has no
flash before and is not used): after a shorter gap the response to the flash
before is still in the window or in the 40 ms before the flash (Gabriel,
2026-12-17). Only trials with both (paired), and sessions with `MIN_TRIALS` of
them. The two gaps of a pair can differ. Check, "all gaps": every flash, also
the first of a train. It has its own figures (`exit_change_all_gaps.svg`,
`responses_all_gaps.svg`), because with 160 ms only 2 of the 6 GRB061 sessions
have enough trials: one pair of sessions, and no unit in 3 sessions.

Measures:
- first-flash similarity: Pearson r of two traces (trial-mean rate, 10-ms
  bins, -40 to 150 ms), each from one half of the trials (first or second half
  in time), so every comparison uses the same amount of data: same session =
  half 1 against half 2; other session = half 1 of A against half 2 of B and
  the reverse, averaged.
- ACG similarity: the same with spike counts at lags of 1 to 50 ms.
- post-exit change: mean rate in the shared window (`peaks.shared_window`: 25
  to 45 ms in-port, 15 to 35 ms post-exit, the same for each unit), post-exit
  − in-port, divided by the mean rate of the unit (0.5 s before to 1.5 s after
  each first flash).
- next-session ρ: Spearman correlation over units of this change in one
  session and in the next session of the unit.

Baseline: the pre-stimulus rate of the unit, -40 to 0 ms before the first flash
of the trial. It is the same for the two flashes, so it cancels in the change,
and the change holds the change of the firing level too. Check, "40 ms before
each flash": each flash has its own baseline, so only the response to the flash
is left.

Sampling unit: the track. Mean of mice: the value of each mouse, then the mean
± SEM of the two mice. Intervals of one mouse resample its tracks (`N_BOOT`);
intervals of one unit resample its trials.

Figures (`figures/unit_tracking/`):
- `tracking.svg`, is a linked unit the same unit? a, every GRB064 unit found in
  two or more sessions; b, c, two example units (waveforms of all sessions
  overlaid, first-flash response in each session); d, share of the units of a
  session found again against days between sessions; e, ACG similarity (not
  used by UnitMatch).
- `exit_change.svg`, do the same units keep their post-exit change? a, the
  change in one session and in the next, same unit; b, the same with another
  unit of the next session (one shuffle); c, next-session ρ of the same unit
  and of other units, with each baseline.
- `responses.svg`: a, first-flash similarity against days between sessions;
  b, the post-exit change of single units with all their sessions pooled,
  against the one session with the most trials.

The examples are GRB064 units with all sessions after the 27 aug → 16 sep
tracking break (a link across it is likely a false match). Pairs across the
break stay in the pair statistics.

Needs `results/unit_match/<mouse>_ids.csv`, `_pairs.csv` and the waveform
files. Writes `results/unit_tracking/report.json`.

    THESIS_CACHE_DIR=figures/cache uv run python -m \\
        thesis.ephys.analyses.unit_tracking
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.ephys.analyses.glm.peaks import shared_window, window_peak
from thesis.ephys.cache import cached
from thesis.ephys.task_events import fetch_task_stimulus_pulses
from thesis.ephys.trials import build_trial_table
from thesis.ephys.units import fetch_unit_table
from thesis.plotting import (
    FIGURE_STYLE,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    hierarchical_interval,
    label_panels,
    median_marker,
    mouse_marker,
    save_figure,
)

MATCH = Path("results/unit_match")
OUT = Path("results/unit_tracking")
MICE = ("GRB064", "GRB061")
# Same markers as the three-mouse figures (GRB006, GRB064, GRB061).
MARKERS = {"GRB064": mouse_marker("GRB064", 1), "GRB061": mouse_marker("GRB061", 2)}
BIN_S = 0.01
FF_EDGES = np.round(np.arange(-0.10, 0.15 + 1e-9, BIN_S), 3)
FF_CENTERS = (FF_EDGES[:-1] + FF_EDGES[1:]) / 2
FF_BASE = (FF_CENTERS >= -0.04) & (FF_CENTERS < 0)
FF_SIM = (FF_CENTERS >= -0.04) & (FF_CENTERS < 0.15)
MOV_EDGES = np.round(np.arange(-0.04, 0.12 + 1e-9, BIN_S), 3)
MOV_CENTERS_MS = 1000 * (MOV_EDGES[:-1] + MOV_EDGES[1:]) / 2
MOV_BASE = MOV_CENTERS_MS < 0
ACG_EDGES = np.arange(1, 52) / 1000
MEAN_RATE_S = np.array([-0.5, 1.5])
NEIGHBOR_UM = 50
MIN_TRIALS = 20
MIN_RATE = 2  # spikes/s
GAP_MIN_MS = 155  # gaps are 40-ms steps with less than 1 ms of jitter: >= 160 ms
# Column prefix of the paired flashes in each version: the main one and the check.
GAP_RULES = {"gaps >= 160 ms": "", "check, all gaps": "all_"}
N_BOOT = 1000
DAY_BINS = np.array([1, 4, 8, 15, 29, 71])
CLASSES = ("excited", "suppressed", "none")
BASELINES = {"pre-stimulus": False, "40 ms before each flash": True}
SAME = "black"
GAIN_UV = 3.02734  # ProbeConfiguration.probe_gain of both probes, µV per count
SHANK_PITCH_UM = 250


def objects(items) -> np.ndarray:
    """A 1-D object array of `items` (arrays stay whole in one table cell)."""
    out = np.empty(len(items), dtype=object)
    for k, item in enumerate(items):
        out[k] = item
    return out


def counts(spikes: np.ndarray, events, edges: np.ndarray) -> np.ndarray:
    """Spike counts, (event, bin)."""
    events = np.asarray(events, float)
    return np.diff(np.searchsorted(spikes, events[:, None] + edges[None, :]), axis=1)


def acg(spikes: np.ndarray) -> np.ndarray:
    """Spike counts at lags `ACG_EDGES` after each spike."""
    total = np.array([np.searchsorted(spikes, spikes + e).sum() for e in ACG_EDGES])
    return np.diff(total)


def paired_flash_times(trials: pd.DataFrame, all_gaps: bool = False):
    """In-port flash, post-exit flash and first flash of each completed trial with both.

    Both have a gap of `GAP_MIN_MS` or more, so the first flash of a train is
    out; `all_gaps`: every flash.
    """
    done = trials[(trials["early_withdrawal"] == 0) & trials["response"].isin((-1, 1))]
    port, move, first = [], [], []
    for flashes, entry, leave, response in zip(
        done["stim_pulse_times_s"],
        done["center_entry_s"].to_numpy(float),
        done["center_exit_s"].to_numpy(float),
        done["response_port_entry_s"].to_numpy(float),
        strict=True,
    ):
        f = np.asarray(flashes, float)
        if not len(f) or not np.isfinite([entry, leave, response]).all():
            continue
        first_flash = f[0]
        if not all_gaps:
            f = f[np.diff(f, prepend=np.nan) * 1000 >= GAP_MIN_MS]
        inside = f[(f + MOV_EDGES[0] >= entry) & (f + MOV_EDGES[-1] <= leave)]
        outside = f[(f + MOV_EDGES[0] >= leave) & (f + MOV_EDGES[-1] <= response)]
        if len(inside) and len(outside):
            port.append(inside[-1])
            move.append(outside[0])
            first.append(first_flash)
    return np.array(port), np.array(move), np.array(first)


@cached(version="v2")
def session_units(subject: str, session: str) -> pd.DataFrame:
    """Per unit: class, first-flash counts, ACG halves and paired flash counts."""
    from labdata_plugin.schema import StimulusResponse

    table = fetch_unit_table(subject, session, 1, include_metrics=False)
    spikes = [np.sort(np.asarray(s, float)) for s in table["spike_times_s"]]
    ids = table["unit_id"].astype(int).to_list()
    n = len(ids)
    rows = pd.DataFrame({"unit_id": ids, "n_spikes": [len(s) for s in spikes]})
    try:
        pulses = fetch_task_stimulus_pulses(subject, session)
        first = np.sort(
            pulses.loc[pulses["first_in_train"], "timestamp"].to_numpy(float)
        )
    except ValueError as err:
        print(f"{subject} {session}: no first flashes ({err})")
        first = np.empty(0)
    if len(first):
        ff = np.stack([counts(s, first, FF_EDGES) for s in spikes])
        _, masks = StimulusResponse.compute(
            ff / BIN_S, FF_EDGES, ids, (-0.04, 0.0), (0.03, 0.12), 0.05
        )
        rows["cls"] = np.where(
            masks["excited"],
            "excited",
            np.where(masks["suppressed"], "suppressed", "none"),
        )
        rows["ff"] = objects(list(ff.astype(np.int32)))
        rows["ff_mean_rate"] = [
            counts(s, first, MEAN_RATE_S).mean() / np.ptp(MEAN_RATE_S) for s in spikes
        ]
        middle = np.median(first)
    else:
        rows["cls"] = "unknown"
        rows["ff"] = objects([None] * n)
        rows["ff_mean_rate"] = np.nan
        middle = np.median(np.concatenate(spikes))
    rows["acg"] = objects(
        [
            np.stack([acg(s[s < middle]), acg(s[s >= middle])]).astype(np.int32)
            for s in spikes
        ]
    )
    try:
        trials = build_trial_table(subject, session, include_frames=False)
    except ValueError as err:
        print(f"{subject} {session}: no trial table ({err})")
        trials = None
    for prefix in GAP_RULES.values():
        times = [np.empty(0)] * 3
        if trials is not None:
            times = paired_flash_times(trials, all_gaps=prefix == "all_")
        port_t, move_t, first_t = times
        rows[prefix + "n_paired"] = len(port_t)
        if len(port_t):
            port = [counts(s, port_t, MOV_EDGES).astype(np.int32) for s in spikes]
            move = [counts(s, move_t, MOV_EDGES).astype(np.int32) for s in spikes]
            mean = [counts(s, first_t, MEAN_RATE_S)[:, 0] for s in spikes]
        else:
            port = move = mean = [None] * n
        rows[prefix + "port"] = objects(port)
        rows[prefix + "move"] = objects(move)
        rows[prefix + "mov_mean"] = objects(mean)
    return rows


def load_mouse(mouse: str):
    """Units of all sessions with their track, day, shank and features."""
    ids = pd.read_csv(MATCH / f"{mouse}_ids.csv", dtype={"session": str})
    pairs = pd.read_csv(
        MATCH / f"{mouse}_pairs.csv", dtype={"session_a": str, "session_b": str}
    )
    sessions = sorted(ids["session"].unique())
    features = pd.concat(
        [session_units(mouse, s).assign(session=s) for s in sessions],
        ignore_index=True,
    )
    units = ids.merge(
        features, on=["session", "unit_id"], how="left", validate="one_to_one"
    )
    if units["cls"].isna().any():
        raise ValueError(f"{mouse}: UnitMatch units missing from the unit table")
    dates = pd.to_datetime(units["session"].str[:8])
    units["day"] = (dates - dates.min()).dt.days
    units["date"] = dates
    units["shank"] = np.floor((units["x_um"] + 100) / SHANK_PITCH_UM).astype(int)
    units["mouse"] = mouse
    units["duplicate"] = units.groupby("track")["session"].transform(
        lambda s: s.duplicated().any()
    )
    return units, pairs


def r(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def halves(ff: np.ndarray) -> np.ndarray:
    """First-flash rate of the first and the second half of the trials (2, bins)."""
    n = len(ff) // 2
    return np.stack([ff[:n][:, FF_SIM].mean(0), ff[n:][:, FF_SIM].mean(0)])


def cross(h_a: np.ndarray, h_b: np.ndarray) -> float:
    """Similarity of two units or sessions with half the data on each side."""
    values = [v for v in (r(h_a[0], h_b[1]), r(h_a[1], h_b[0])) if np.isfinite(v)]
    return float(np.mean(values)) if values else np.nan


def track_boot(values, tracks, rng, stat=np.nanmedian) -> list[float]:
    """95% interval of a statistic of pairs, resampling tracks."""
    values, tracks = np.asarray(values, float), np.asarray(tracks)
    _, inverse = np.unique(tracks, return_inverse=True)
    groups = [np.flatnonzero(inverse == k) for k in range(inverse.max() + 1)]
    draws = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        draws.append(stat(values[np.concatenate([groups[p] for p in pick])]))
    return [float(v) for v in np.nanpercentile(draws, [2.5, 97.5])]


def pair_tables(units: pd.DataFrame, pairs: pd.DataFrame) -> dict:
    """Same-unit pairs (sessions of one track) and neighbor pairs, with similarities."""
    good = units[~units["duplicate"]].copy()
    good["ffh"] = objects([halves(f) if f is not None else None for f in good["ff"]])
    index = {(s, u): i for i, s, u in zip(good.index, good["session"], good["unit_id"])}
    rows = []
    for track, g in good.groupby("track"):
        g = g.sort_values("day")
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                rows.append((track, g.index[i], g.index[j]))
    same = pd.DataFrame(rows, columns=["track", "a", "b"])
    near = pairs[
        (pairs["session_a"] != pairs["session_b"])
        & (pairs["distance_um"] < NEIGHBOR_UM)
    ]
    a = [index.get(k) for k in zip(near["session_a"], near["unit_a"])]
    b = [index.get(k) for k in zip(near["session_b"], near["unit_b"])]
    neighbors = pd.DataFrame({"a": a, "b": b}).dropna().astype(int)
    neighbors = neighbors[
        good.loc[neighbors["a"], "track"].to_numpy()
        != good.loc[neighbors["b"], "track"].to_numpy()
    ].reset_index(drop=True)
    neighbors["track"] = good.loc[neighbors["a"], "track"].to_numpy()
    for table in (same, neighbors):
        ua, ub = good.loc[table["a"]], good.loc[table["b"]]
        table["days"] = np.abs(ub["day"].to_numpy() - ua["day"].to_numpy())
        table["cls_a"] = ua["cls"].to_numpy()
        table["cls_b"] = ub["cls"].to_numpy()
        rates = np.c_[ua["ff_mean_rate"], ub["ff_mean_rate"]]
        table["active"] = (rates >= MIN_RATE).all(1)
        table["ff_r"] = [
            cross(x, y) if x is not None and y is not None else np.nan
            for x, y in zip(ua["ffh"], ub["ffh"], strict=True)
        ]
        table["acg_r"] = [
            cross(x, y) for x, y in zip(ua["acg"], ub["acg"], strict=True)
        ]
    self_rows = good.assign(
        ff_r=[within_r(h) for h in good["ffh"]],
        acg_r=[r(x[0], x[1]) for x in good["acg"]],
    )
    return {"good": good, "same": same, "neighbors": neighbors, "self": self_rows}


def within_r(h) -> float:
    return r(h[0], h[1]) if h is not None else np.nan


def mouse_mean(groups: dict) -> dict:
    """Mean over the units of each mouse, then mean ± SEM of the mice."""
    each = {m: float(np.nanmean(v)) for m, v in groups.items() if len(v)}
    values = np.array(list(each.values()))
    sem = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return {
        "mean_of_mice": float(values.mean()),
        "sem_of_mice": sem,
        "mean_of_each_mouse": each,
    }


def response(c: np.ndarray, kind: str, own_baseline: bool) -> float:
    """Window (`shared`: one per period), peak (excited) or dip (suppressed), spikes/s.

    Minus the 40 ms before the same flash if `own_baseline`. The pre-stimulus
    rate is not taken off: it cancels in `modulation`.
    """
    rate = c.mean(0) / BIN_S
    base = rate[MOV_BASE].mean() if own_baseline else 0
    if kind in ("in-port", "post-exit"):
        return float(shared_window(rate, MOV_CENTERS_MS, kind)) - base
    if kind == "excited":
        return float(window_peak(rate, MOV_CENTERS_MS)) - base
    return -float(window_peak(-rate, MOV_CENTERS_MS)) - base


def modulation(port, move, mean_counts, kind: str, own_baseline: bool = False) -> float:
    """After exit − in port, divided by the mean rate."""
    mean_rate = np.mean(mean_counts) / np.ptp(MEAN_RATE_S)
    if mean_rate <= 0:
        return np.nan
    before, after = ("in-port", "post-exit") if kind == "all" else (kind, kind)
    change = response(move, after, own_baseline) - response(port, before, own_baseline)
    return change / mean_rate


def trial_boot(port, move, mean_counts, kind: str, rng) -> list[float]:
    idx = rng.integers(0, len(port), (N_BOOT, len(port)))
    draws = [modulation(port[i], move[i], mean_counts[i], kind) for i in idx]
    return [float(v) for v in np.nanpercentile(draws, [2.5, 97.5])]


def track_class(ffs) -> str:
    """The StimulusResponse rule on the first flashes of all sessions of a track."""
    from labdata_plugin.schema import StimulusResponse

    peth = np.concatenate(ffs)[None] / BIN_S
    _, masks = StimulusResponse.compute(
        peth, FF_EDGES, [0], (-0.04, 0.0), (0.03, 0.12), 0.05
    )
    return (
        "excited"
        if masks["excited"][0]
        else "suppressed"
        if masks["suppressed"][0]
        else "none"
    )


def exit_changes(
    good: dict, rng, prefix: str = ""
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The post-exit change of each unit in each session, and with all sessions pooled.

    `prefix`: the flashes (`GAP_RULES`).
    One row for each baseline (`own`: the 40 ms before each flash) and group:
    "all", and the class of the track (for the printed check).
    """
    sessions, units = [], []
    columns = [prefix + c for c in ("port", "move", "mov_mean")]
    n_paired = prefix + "n_paired"
    for mouse, table in good.items():
        for track, g in table[table[n_paired] >= MIN_TRIALS].groupby("track"):
            g = g.sort_values("day")
            pooled = [np.concatenate(list(g[c])) for c in columns]
            if pooled[2].mean() / np.ptp(MEAN_RATE_S) < MIN_RATE:
                continue
            ffs = [f for f in g["ff"] if f is not None]
            kind = track_class(ffs) if ffs else "none"
            for group in ("all", *([kind] if kind != "none" else [])):
                for own in (False, True):
                    key = dict(mouse=mouse, track=track, group=group, own=own)
                    for _, u in g.iterrows():
                        c = [u[k] for k in columns]
                        sessions.append(
                            key
                            | dict(
                                session=u["session"],
                                change=modulation(*c, group, own),
                                odd=modulation(*(x[::2] for x in c), group, own),
                                even=modulation(*(x[1::2] for x in c), group, own),
                            )
                        )
                    item = key | dict(
                        n_sessions=len(g), change=modulation(*pooled, group, own)
                    )
                    if len(g) >= 3 and group == "all" and not own:
                        best = g.loc[g[n_paired].idxmax()]
                        one = [best[k] for k in columns]
                        item.update(
                            ci=trial_boot(*pooled, group, rng),
                            one_ci=trial_boot(*one, group, rng),
                            trials=len(pooled[0]),
                            one_trials=len(one[0]),
                        )
                    units.append(item)
    return pd.DataFrame(sessions), pd.DataFrame(units)


def rho(x, y) -> float:
    return float(spearmanr(x, y, nan_policy="omit").statistic)


def other_unit(pairs: pd.DataFrame, rng) -> pd.Series:
    """The later change of a random other unit of the same pair of sessions.

    The units of a pair of sessions form one random circle and each takes the
    value of the unit before it, so no unit keeps its own value. NaN for a pair
    of sessions with one unit.
    """

    def draw(v: pd.Series) -> np.ndarray:
        out = np.full(len(v), np.nan)
        if len(v) > 1:
            order = rng.permutation(len(v))
            out[order] = v.to_numpy()[np.roll(order, 1)]
        return out

    return pairs.groupby("step")["later"].transform(draw)


def next_session(sessions: pd.DataFrame, rng) -> tuple[dict, pd.DataFrame]:
    """Correlation of the change in two consecutive sessions, same and other unit."""
    q = sessions.copy()
    by = q.groupby(["mouse", "track"])
    q["later"], q["later_even"] = by["change"].shift(-1), by["even"].shift(-1)
    q["step"] = q["mouse"] + q["session"] + by["session"].shift(-1)
    pairs = q.dropna(subset=["step", "change", "later"]).reset_index(drop=True)
    pairs["key"] = pairs["mouse"] + pairs["track"].astype(str)
    q["key"] = q["mouse"] + q["track"].astype(str)
    mice = [m for m in MICE if (pairs["mouse"] == m).any()]
    of = {m: (pairs["mouse"] == m).to_numpy() for m in mice}
    other = {m: [] for m in (*mice, "pooled")}
    for _ in range(N_BOOT):
        pairs["other"] = other_unit(pairs, rng)
        other["pooled"].append(rho(pairs["change"], pairs["other"]))
        for m in mice:
            other[m].append(rho(pairs["change"][of[m]], pairs["other"][of[m]]))
    same = {
        m: spearman_ci(*(pairs.loc[of[m], c] for c in ("change", "later", "key")), rng)
        for m in mice
    }
    pooled = spearman_ci(*(pairs[c] for c in ("change", "later", "key")), rng)
    alone = pairs.groupby("step")["later"].transform("size") == 1
    halves_ = {
        m: {
            "same session": rho(*q.loc[q["mouse"] == m, ["odd", "even"]].T.values),
            "next session": rho(*pairs.loc[of[m], ["odd", "later_even"]].T.values),
        }
        for m in mice
    }
    report = {
        "same_unit": mouse_mean({m: [v[0]] for m, v in same.items()})
        | {"interval_of_each_mouse": {m: v[1] for m, v in same.items()}},
        "other_unit": mouse_mean({m: [np.median(other[m])] for m in mice})
        | {
            "range_95_of_each_mouse": {
                m: [float(v) for v in np.percentile(other[m], [2.5, 97.5])]
                for m in mice
            }
        },
        "pooled_over_pairs": {
            "same_unit": pooled[0],
            "interval": pooled[1],
            "other_unit_range_95": [
                float(v) for v in np.percentile(other["pooled"], [2.5, 97.5])
            ],
        },
        "half_the_trials": halves_,
        "pairs": {m: int(of[m].sum()) for m in mice},
        "pairs_of_sessions": {m: int(pairs.loc[of[m], "step"].nunique()) for m in mice},
        "pairs_of_sessions_with_one_unit": {
            m: int((alone & of[m]).sum()) for m in mice
        },
        "units": {m: int(pairs.loc[of[m], "track"].nunique()) for m in mice},
    }
    return report, pairs


def change_summary(units: pd.DataFrame) -> dict:
    """Post-exit change over units: the mean of mice ± SEM and the pooled median."""
    report = {}
    for name, q in (("all", units), (">= 3 sessions", units[units["n_sessions"] >= 3])):
        groups = {m: g["change"].dropna().to_numpy() for m, g in q.groupby("mouse")}
        report[name] = (
            mouse_mean(groups)
            | hierarchical_interval(list(groups.values()))
            | {
                "units": {m: len(g) for m, g in groups.items()},
                "share_above_0": {m: float(np.mean(g > 0)) for m, g in groups.items()},
            }
        )
    return report


def spearman_ci(x, y, tracks, rng) -> tuple[float, list[float]]:
    x, y, tracks = np.asarray(x), np.asarray(y), np.asarray(tracks)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, tracks = x[ok], y[ok], tracks[ok]
    rho = float(spearmanr(x, y).statistic)
    idx = np.arange(len(x))

    def stat(i):
        i = i.astype(int)
        return spearmanr(x[i], y[i]).statistic

    return rho, track_boot(idx, tracks, rng, stat=stat)


def exit_report(
    good: dict, prefix: str, rng
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """The report of one set of flashes (`GAP_RULES`), and what the figures need."""
    sessions, units = exit_changes(good, rng, prefix)
    every = sessions[(sessions["group"] == "all") & ~sessions["own"]]
    report = {"counts": {}}
    for mouse, table in good.items():
        n = table.groupby("session")[prefix + "n_paired"].first()
        q = every[every["mouse"] == mouse]
        report["counts"][mouse] = {
            "trials_with_a_flash_pair": int(n.sum()),
            "sessions_with_a_flash_pair": int((n > 0).sum()),
            "sessions_used": int((n >= MIN_TRIALS).sum()),
            "trials_used": int(n[n >= MIN_TRIALS].sum()),
            "units": int(q["track"].nunique()),
            "unit_sessions": len(q),
        }
    for group in ("all", *CLASSES[:2]):
        rows = {}
        for name, own in BASELINES.items():
            q, u = (
                t[(t["group"] == group) & (t["own"] == own)] for t in (sessions, units)
            )
            repeat, pairs = next_session(q, rng)
            rows[name] = {"next_session": repeat, "change": change_summary(u)}
            if group == "all" and not own:
                drawn, single = pairs, u
        report[group if group == "all" else f"check, {group}"] = rows
    return report, drawn, single


def day_bin_medians(table, value, rng):
    """Median and track-bootstrap interval of `value` in each bin of days apart."""
    out = []
    for lo, hi in zip(DAY_BINS[:-1], DAY_BINS[1:]):
        t = table[(table["days"] >= lo) & (table["days"] < hi)].dropna(subset=[value])
        if len(t) < 5:
            continue
        out.append(
            (
                int(lo),
                np.median(t["days"]),
                float(np.median(t[value])),
                track_boot(t[value], t["track"], rng),
                len(t),
            )
        )
    return out


# ---------------------------------------------------------------- figures


def track_map(ax, units: pd.DataFrame) -> dict:
    """One row per track seen in two or more sessions; open: no flash times."""
    seen = units.groupby("track")["session"].transform("nunique")
    multi = units[seen >= 2]
    order = (
        multi.groupby("track")
        .agg(shank=("shank", "median"), depth=("depth_um", "mean"))
        .sort_values(["shank", "depth"], ascending=[True, False])
    )
    row = {t: k for k, t in enumerate(order.index)}
    shank_start = order.reset_index().groupby("shank").head(1).index
    gap = 6
    y = {
        t: k + gap * int(np.searchsorted(shank_start, k, side="right") - 1)
        for t, k in row.items()
    }
    for t, g in multi.groupby("track"):
        ax.plot(
            [g["day"].min(), g["day"].max()], [y[t]] * 2, color="0.85", lw=0.4, zorder=1
        )
    for flashes in (True, False):
        q = multi[(multi["cls"] != "unknown") == flashes]
        ax.scatter(
            q["day"],
            q["track"].map(y),
            s=3.5,
            color="0.25" if flashes else "white",
            edgecolor="none" if flashes else "0.5",
            lw=0.3,
            zorder=2,
        )
    ax.invert_yaxis()
    ticks, names = [], []
    for shank, g in order.groupby("shank"):
        ticks.append(np.mean([y[t] for t in g.index]))
        names.append(f"shank {int(shank) + 1}")
    ax.set_yticks(ticks, names)
    ax.tick_params(axis="y", length=0)
    days = np.sort(units["day"].unique())
    dates = units.groupby("day")["date"].first()
    ax.set_xticks(days, minor=True)
    # The first session of each month gets a date label; every session a tick.
    months = [
        d
        for k, d in enumerate(days)
        if k == 0 or dates[d].month != dates[days[k - 1]].month
    ]
    ax.set_xticks(months, [dates[d].strftime("%-d %b").lower() for d in months])
    ax.set_xlabel("recording day")
    ax.set_ylabel("units followed over sessions (by shank, superficial up)")
    return {
        "tracks_drawn": int(multi["track"].nunique()),
        "units_seen_once": int((seen == 1).sum()),
    }


def example_unit(fig, spec, units: pd.DataFrame, track: int, mouse: str):
    """Waveforms of all sessions overlaid, and the first-flash response of each session."""
    g = units[units["track"] == track].sort_values("day")
    sub = spec.subgridspec(1, 3, width_ratios=(0.8, 2.2, 0.08), wspace=0.3)
    ax_w = fig.add_subplot(sub[0])
    ax_h = fig.add_subplot(sub[1])
    ax_c = fig.add_subplot(sub[2])
    waves = []
    positions = None
    for _, u in g.iterrows():
        d = np.load(MATCH / f"{mouse}_{u['session']}.npz")
        i = int(np.flatnonzero(d["unit_ids"] == u["unit_id"])[0])
        waves.append(d["waveforms"][i].mean(-1) * GAIN_UV)
        positions = d["channel_pos"]
    mean_wave = np.mean(waves, axis=0)
    peak = int(np.argmax(np.ptp(mean_wave, axis=0)))
    near = np.argsort(np.linalg.norm(positions - positions[peak], axis=1))[:8]
    amplitude = np.ptp(mean_wave[:, peak])
    t_ms = np.arange(mean_wave.shape[0]) / 30.0
    for w in waves:
        for c in near:
            dx = (positions[c, 0] - positions[peak, 0]) / 32 * 3.4
            dy = (positions[c, 1] - positions[peak, 1]) / 15 * 0.55 * amplitude
            ax_w.plot(t_ms + dx, w[:, c] + dy, color=SAME, lw=0.5, alpha=0.35)
    bar_uv = 50 if amplitude < 300 else 100
    # Below and left of every drawn waveform.
    drawn = np.concatenate([line.get_xydata() for line in ax_w.lines])
    x0 = drawn[:, 0].min()
    y0 = drawn[:, 1].min() - 0.1 * amplitude - bar_uv
    ax_w.plot([x0, x0 + 1], [y0, y0], color="black", lw=1)
    ax_w.plot([x0, x0], [y0, y0 + bar_uv], color="black", lw=1)
    ax_w.text(x0 + 0.5, y0 - 0.1 * amplitude, "1 ms", ha="center", va="top", fontsize=6)
    ax_w.text(
        x0 - 0.15,
        y0 + bar_uv / 2,
        f"{bar_uv} µV",
        ha="right",
        va="center",
        fontsize=6,
        rotation=90,
    )
    ax_w.set_axis_off()
    ax_w.set_title(f"{len(waves)} sessions overlaid", fontsize=7, color=SAME)
    rows, labels = [], []
    for _, u in g.iterrows():
        if u["ff"] is None:
            continue
        rate = u["ff"].mean(0) / BIN_S
        rows.append((rate - rate[FF_BASE].mean()) / max(u["ff_mean_rate"], 1e-9))
        labels.append(u["date"].strftime("%-d %b").lower())
    heat = np.array(rows)
    limit = np.nanpercentile(np.abs(heat), 99)
    image = ax_h.imshow(
        heat,
        aspect="auto",
        cmap="PuOr_r",
        vmin=-limit,
        vmax=limit,
        extent=(1000 * FF_EDGES[0], 1000 * FF_EDGES[-1], len(rows) - 0.5, -0.5),
        interpolation="nearest",
    )
    ax_h.axvline(0, color="black", ls="--", lw=0.8)
    ax_h.set_yticks(range(len(labels)), labels, fontsize=5.5)
    ax_h.set_xlabel("time from first flash (ms)")
    shank = int(g["shank"].median()) + 1
    depth = g["depth_um"].mean()
    ax_h.set_title(
        f"shank {shank}, {depth:.0f} µm from the tip",
        fontsize=7,
    )
    bar = fig.colorbar(image, cax=ax_c)
    bar.set_label("(rate − baseline) ÷ mean rate", fontsize=6)
    bar.ax.tick_params(labelsize=6)
    return ax_w


def found_again(ax, data: dict, breaks: dict) -> dict:
    """Share of a session's units whose track has a unit in a later session."""
    report = {}
    for mouse, (units, _) in data.items():
        tracks = units.groupby("session")["track"].apply(set)
        sessions = list(tracks.index)
        days = units.groupby("session")["day"].first()
        lo, hi = breaks[mouse]
        rows = []
        for i, a in enumerate(sessions):
            for j in range(i + 1, len(sessions)):
                b = sessions[j]
                rows.append(
                    (
                        days[b] - days[a],
                        len(tracks[a] & tracks[b]) / len(tracks[a]),
                        a <= lo and b >= hi,
                        j == i + 1,
                    )
                )
        t = pd.DataFrame(rows, columns=["days", "share", "across", "next"])
        m = MARKERS[mouse]
        q = t[~t["across"]]
        ax.scatter(q["days"], q["share"], s=14, marker=m, color=SAME, alpha=0.45, lw=0)
        q = t[t["across"]]
        ax.scatter(
            q["days"],
            q["share"],
            s=14,
            marker=m,
            facecolor="none",
            edgecolor=SAME,
            lw=0.6,
            alpha=0.7,
        )
        own = units.groupby("session")["self_prob"].apply(lambda p: np.mean(p > 0.5))
        ax.scatter(
            np.zeros(len(own)) - 1.5, own, s=14, marker=m, color=SAME, alpha=0.45, lw=0
        )
        report[mouse] = {
            "same_session_median": float(np.median(own)),
            "next_session_median": float(
                t.loc[t["next"] & ~t["across"], "share"].median()
            ),
            "next_session_across_break": t.loc[t["next"] & t["across"], "share"]
            .round(3)
            .tolist(),
            "longest_gap_days": int(t.loc[~t["across"], "days"].max()),
            "longest_gap_share": float(
                t.loc[~t["across"]].sort_values("days")["share"].iloc[-1]
            ),
        }
    ax.set_xlabel("days between sessions")
    ax.set_ylabel("share of units found again")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(-4, 72)
    ax.text(-1.5, 1.02, "same\nsession", ha="center", va="bottom", fontsize=6)
    ax.text(24, 0.16, "open: pairs across a tracking break", fontsize=6, color=SAME)
    return report


def mouse_key(ax, x: float, y: float) -> None:
    """The marker of each mouse, once per figure."""
    for k, mouse in enumerate(MICE):
        yy = y - 0.07 * k
        ax.plot(
            x,
            yy,
            MARKERS[mouse],
            ms=4,
            color=SAME,
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.text(x + 0.04, yy, mouse, transform=ax.transAxes, va="center", fontsize=6)


def similarity_violins(ax, groups: dict, value: str) -> dict:
    """Distribution of a similarity in each pair group, with the median of each mouse."""
    report = {}
    for k, (name, (frame, color)) in enumerate(groups.items()):
        v = frame[value].dropna().to_numpy()
        parts = ax.violinplot(v, [k], widths=0.75, showextrema=False)
        for body in parts["bodies"]:
            body.set_facecolor(color)
            body.set_edgecolor("none")
            body.set_alpha(0.35)
        for mouse in MICE:
            q = frame[frame["mouse"] == mouse][value].dropna()
            if len(q):
                median_marker(ax, k, float(np.median(q)), MARKERS[mouse], color, size=6)
        report[name] = {
            "pairs": int(len(v)),
            "median": float(np.median(v)),
            **{
                m: float(np.median(frame[frame["mouse"] == m][value].dropna()))
                for m in MICE
            },
        }
    ax.set_xticks(range(len(groups)), list(groups))
    ax.set_xlim(-0.6, len(groups) - 0.4)
    return report


def plot_tracking(data, tables, examples, breaks) -> dict:
    report = {}
    with plt.rc_context(FIGURE_STYLE):
        fig = plt.figure(figsize=(11, 9))
        grid = fig.add_gridspec(
            3, 3, width_ratios=(1.15, 1, 1), hspace=0.55, wspace=0.45
        )
        ax_map = fig.add_subplot(grid[:, 0])
        report["map"] = track_map(ax_map, data["GRB064"][0])
        mouse = "GRB064"
        axes_ex = [
            example_unit(fig, grid[k, 1:], data[mouse][0], examples[kind], mouse)
            for k, kind in enumerate(("excited", "suppressed"))
        ]
        ax_found = fig.add_subplot(grid[2, 1])
        report["found_again"] = found_again(ax_found, data, breaks)
        ax_acg = fig.add_subplot(grid[2, 2])
        same = pd.concat([t["same"].assign(mouse=m) for m, t in tables.items()])
        near = pd.concat([t["neighbors"].assign(mouse=m) for m, t in tables.items()])
        own = pd.concat([t["self"].assign(mouse=m) for m, t in tables.items()])
        report["acg"] = similarity_violins(
            ax_acg,
            {
                "same unit\nsame\nsession": (own, SAME),
                "same unit\nother\nsession": (same, SAME),
                "neighbor\nother\nsession": (near, REFERENCE_COLOR),
            },
            "acg_r",
        )
        ax_acg.set_ylabel("ACG similarity (r, half the spikes each)")
        ax_acg.set_ylim(-0.2, 1.02)
        mouse_key(ax_found, 0.62, 0.34)
        ax_map.text(
            0.02,
            -0.075,
            f"{report['map']['tracks_drawn']} units in ≥ 2 sessions; "
            f"{report['map']['units_seen_once']} seen once not drawn; "
            "open: session without flash times",
            transform=ax_map.transAxes,
            fontsize=6,
        )
        label_panels([ax_map, *axes_ex, ax_found, ax_acg], x=-0.12, y=1.03)
        fig.savefig(
            Path("figures/unit_tracking/tracking.png"), dpi=150, bbox_inches="tight"
        )
        print(save_figure(fig, OUT / "tracking"))
    return report


def plot_exit_change(reports: dict, pairs: pd.DataFrame, rng, name: str) -> int:
    """Same unit against other unit, and the next-session ρ with each baseline."""
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(
            1, 3, figsize=(14, 4.6), width_ratios=(1, 1, 1.25), layout="constrained"
        )
        fig.get_layout_engine().set(wspace=0.08)
        other = other_unit(pairs, rng)
        lim = float(np.percentile(np.abs(pairs[["change", "later"]]), 98))
        past = int((pairs[["change", "later"]].abs() > lim).any(axis=1).sum())
        for ax, later, color, label in (
            (axes[0], pairs["later"], SAME, "same unit"),
            (axes[1], other, "0.45", "other unit"),
        ):
            ax.axhline(0, color="0.85", lw=0.8, zorder=0)
            ax.axvline(0, color="0.85", lw=0.8, zorder=0)
            ax.axline((0, 0), slope=1, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            for mouse in MICE:
                of = pairs["mouse"] == mouse
                x, y = pairs["change"][of], later[of]
                out = (x.abs() > lim) | (y.abs() > lim)
                kw = dict(s=16, marker=MARKERS[mouse], clip_on=False)
                ax.scatter(x[~out], y[~out], color=color, alpha=0.3, lw=0, **kw)
                ax.scatter(
                    x[out].clip(-lim, lim),
                    y[out].clip(-lim, lim),
                    facecolor="none",
                    edgecolor=color,
                    alpha=0.5,
                    lw=0.7,
                    **kw,
                )
            ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
            ax.locator_params(nbins=5)
            ax.set_title(label, color=color, pad=10)
            ax.set_xlabel(
                "post-exit change, one session\n(÷ mean rate; open: past the axis)"
            )
            ax.set_ylabel(f"next session, {label}")
        ax = axes[2]
        ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=1)
        for k, report in enumerate(reports.values()):
            for j, (key, spread, color) in enumerate(
                (
                    ("same_unit", "interval_of_each_mouse", SAME),
                    ("other_unit", "range_95_of_each_mouse", "0.45"),
                )
            ):
                r = report[key]
                x = 2.4 * k + j
                for i, (mouse, value) in enumerate(r["mean_of_each_mouse"].items()):
                    at = x + 0.22 + 0.16 * i
                    ax.plot([at] * 2, r[spread][mouse], color=color, lw=1, alpha=0.5)
                    median_marker(ax, at, value, MARKERS[mouse], color, size=6)
                ax.errorbar(
                    x,
                    r["mean_of_mice"],
                    yerr=r["sem_of_mice"],
                    color=color,
                    fmt="o",
                    ms=8,
                    capsize=3,
                    zorder=6,
                )
        ax.set_xticks(
            [0.15, 1.15, 2.55, 3.55], ["same\nunit", "other\nunit"] * len(reports)
        )
        for tick, color in zip(ax.get_xticklabels(), (SAME, "0.45") * 2, strict=True):
            tick.set_color(color)
        for x, label in zip(
            (0.65, 3.05), ("pre-stimulus\nbaseline", "check: 40 ms\nbefore each flash")
        ):
            ax.text(x, 1.02, label, ha="center", transform=ax.get_xaxis_transform())
        ax.set(xlim=(-0.4, 4.1), ylim=(-0.3, 1))
        ax.set_ylabel("correlation with the next session (ρ)")
        for mouse, y in zip(MICE, (0.93, 0.84)):
            ax.plot(1.0, y, MARKERS[mouse], color="white", mec=SAME, mew=1.6, ms=6)
            ax.text(1.12, y, mouse, va="center", fontsize=11)
        label_panels(axes, x=-0.2, y=1.1, size=16)
        for suffix in (".png", ".svg"):
            fig.savefig(
                Path("figures/unit_tracking", name).with_suffix(suffix), dpi=200
            )
        plt.close(fig)
    return past


def similarity_by_days(table: pd.DataFrame, rng) -> dict:
    """Median first-flash similarity of each mouse in each bin of days, and the mice."""
    bins = {
        m: {
            b[0]: {
                "days_median": float(b[1]),
                "median": b[2],
                "ci": b[3],
                "pairs": b[4],
            }
            for b in day_bin_medians(table[table["mouse"] == m], "ff_r", rng)
        }
        for m in MICE
    }
    both = {}
    for k in sorted(set.intersection(*(set(v) for v in bins.values()))):
        both[k] = mouse_mean({m: [bins[m][k]["median"]] for m in MICE}) | {
            "days": max(bins[m][k]["days_median"] for m in MICE) + 1.3
        }
    return {"each mouse": bins, "both mice": both}


def plot_responses(tables, units: pd.DataFrame, rng, name: str) -> dict:
    report = {}
    same, near, own = (
        pd.concat([t[name].assign(mouse=m) for m, t in tables.items()])
        for name in ("same", "neighbors", "self")
    )
    own = own[own["ff_mean_rate"] >= MIN_RATE]
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), width_ratios=(1, 1.2))
        fig.subplots_adjust(wspace=0.28)
        ax = axes[0]
        stats = {}
        for pair, table, color in (
            ("same unit", same, SAME),
            ("neighbor", near, "0.55"),
        ):
            stats[pair] = similarity_by_days(table[table["active"]], rng)
            for mouse, bins in stats[pair]["each mouse"].items():
                b = list(bins.values())
                x = [v["days_median"] for v in b]
                ax.plot(x, [v["median"] for v in b], color=color, lw=1, alpha=0.5)
                for v in b:
                    ax.plot(
                        [v["days_median"]] * 2, v["ci"], color=color, lw=1, alpha=0.5
                    )
                    median_marker(
                        ax, v["days_median"], v["median"], MARKERS[mouse], color, size=5
                    )
            for v in stats[pair]["both mice"].values():
                ax.errorbar(
                    v["days"],
                    v["mean_of_mice"],
                    yerr=v["sem_of_mice"],
                    color=color,
                    fmt="o",
                    ms=5,
                    capsize=2,
                    zorder=6,
                )
        stats["same session"] = mouse_mean(
            {m: [np.nanmedian(own.loc[own["mouse"] == m, "ff_r"])] for m in MICE}
        )
        for mouse, v in stats["same session"]["mean_of_each_mouse"].items():
            median_marker(ax, -5, v, MARKERS[mouse], SAME, size=5)
        ax.errorbar(
            -3,
            stats["same session"]["mean_of_mice"],
            yerr=stats["same session"]["sem_of_mice"],
            color=SAME,
            fmt="o",
            ms=5,
            capsize=2,
        )
        ax.axhline(0, color=REFERENCE_COLOR, lw=0.6, ls="--")
        ax.text(30, 0.74, "same unit", ha="center", fontsize=8)
        ax.text(23, 0.04, "neighbor (< 50 µm)", ha="center", fontsize=8, color="0.45")
        ax.set_xticks([-3.6, 10, 20, 30, 40], ["same\nsession", 10, 20, 30, 40])
        ax.set(xlim=(-7, 50), ylim=(-0.1, 1))
        ax.set_xlabel("days between sessions")
        ax.set_ylabel("first-flash response similarity\n(r, half the trials each)")
        mouse_key(ax, 0.8, 0.97)
        # The check with the same class in both sessions: a neighbor is then not
        # less similar only because it has another class.
        stats["check, same flash class in both sessions"] = {
            name: similarity_by_days(
                t[
                    t["active"]
                    & t["cls_a"].isin(CLASSES[:2])
                    & (t["cls_a"] == t["cls_b"])
                ],
                rng,
            )["each mouse"]
            for name, t in (("same unit", same), ("neighbor", near))
        }
        stats["check, share with the same class in the other session"] = {
            name: {
                kind: {
                    m: float((q["cls_b"] == kind).mean())
                    for m, q in t[t["cls_a"] == kind].groupby("mouse")
                }
                for kind in CLASSES
            }
            for name, t in (("same unit", same), ("neighbor", near))
        }
        report["first_flash_similarity"] = stats

        ax = axes[1]
        followed = units[units["ci"].notna()]
        # A mouse with no unit in 3 or more sessions is left out.
        mice = [m for m in MICE if (followed["mouse"] == m).any()]
        start, ticks = 0, []
        for mouse in mice:
            q = followed[followed["mouse"] == mouse].sort_values("change")
            x = start + np.arange(len(q))
            ax.vlines(x + 0.35, *np.stack(q["one_ci"]).T, color="0.8", lw=1, zorder=1)
            ax.vlines(x, *np.stack(q["ci"]).T, color=SAME, lw=1, zorder=2)
            ax.plot(x, q["change"], MARKERS[mouse], ms=3, color=SAME, zorder=3)
            median_marker(ax, x[-1] + 5, q["change"].mean(), MARKERS[mouse], SAME, 6)
            ticks.append((x.mean(), f"{mouse}, {len(q)} units"))
            start = x[-1] + 14
        ci, one = np.stack(followed["ci"]), np.stack(followed["one_ci"])
        low, high = np.percentile(ci, [0.5, 99.5])
        low, high = (
            min(low, followed["change"].min()),
            max(high, followed["change"].max()),
        )
        low, high = low - 0.05 * (high - low), high + 0.05 * (high - low)
        ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
        ax.set_ylim(low, high)
        ax.set_xticks(*zip(*ticks))
        ax.tick_params(axis="x", length=0)
        cut = int(((one < low) | (one > high) | (ci < low) | (ci > high)).any(1).sum())
        ax.set_xlabel(
            "units followed in ≥ 3 sessions, in order of the change\n"
            f"open: mean of the mouse; the intervals of {cut} units pass the axis"
        )
        ax.set_ylabel("post-exit change (post-exit − in-port, ÷ mean rate)")
        ax.text(0.02, 0.96, "all sessions pooled", transform=ax.transAxes, fontsize=8)
        ax.text(
            0.02,
            0.9,
            "the one session with the most trials",
            transform=ax.transAxes,
            fontsize=8,
            color="0.6",
        )
        sides = {
            name: {
                m: {
                    "above 0": int((c[:, 0] > 0).sum()),
                    "below 0": int((c[:, 1] < 0).sum()),
                }
                for m in mice
                for c in [np.stack(followed.loc[followed["mouse"] == m, column])]
            }
            for name, column in (
                ("all sessions pooled", "ci"),
                ("one session", "one_ci"),
            )
        }
        report["single_units"] = {
            "units_with_interval": sides,
            "interval_width_ratio_pooled_to_one_session": float(
                np.median(np.ptp(ci, axis=1) / np.ptp(one, axis=1))
            ),
            "median_sessions": float(followed["n_sessions"].median()),
            "median_trials_pooled": float(followed["trials"].median()),
            "median_trials_one_session": float(followed["one_trials"].median()),
        }
        label_panels(axes, x=-0.12, y=1.03)
        fig.savefig(
            Path("figures/unit_tracking", f"{name}.png"), dpi=150, bbox_inches="tight"
        )
        print(save_figure(fig, OUT / name))
    return report


def pick_examples(units: pd.DataFrame, first_session: str) -> dict:
    """A unit that rises and one that falls: the most sessions, then the largest response.

    Only tracks with all sessions from `first_session` on: a link across the
    tracking break is likely a false match.
    """
    good = units[~units["duplicate"]]
    after = good.groupby("track")["session"].min() >= first_session
    n = good.groupby("track")["session"].nunique()
    picks = {}
    classes = {
        t: track_class(list(g["ff"].dropna()))
        for t, g in good[good["track"].map(after & (n >= n[after].max() - 1))].groupby(
            "track"
        )
        if g["ff"].notna().any()
    }
    for kind in CLASSES[:2]:
        candidates = [t for t, c in classes.items() if c == kind]
        scored = []
        for t in candidates:
            g = good[(good["track"] == t) & good["ff"].notna()]
            if not len(g):
                continue
            agree = np.mean(g["cls"] == kind)
            rate = np.concatenate(list(g["ff"])).mean(0) / BIN_S
            size = abs(
                rate[(FF_CENTERS >= 0.03) & (FF_CENTERS < 0.12)].mean()
                - rate[FF_BASE].mean()
            )
            scored.append((n[t], agree, size, t))
        scored.sort(reverse=True)
        picks[kind] = scored[0][3]
    return picks


def main() -> None:
    rng = np.random.default_rng(0)
    Path("figures/unit_tracking").mkdir(parents=True, exist_ok=True)
    data = {m: load_mouse(m) for m in MICE}
    tables = {m: pair_tables(*data[m]) for m in MICE}
    # The last session before and the first after the step that few units cross.
    breaks = {
        "GRB064": ("20260827_143334", "20260916_132939"),
        "GRB061": ("20261113_133142", "20261116_133457"),
    }
    examples = pick_examples(data["GRB064"][0], breaks["GRB064"][1])
    report = {
        "units": {m: int(len(d[0])) for m, d in data.items()},
        "tracks": {m: int(d[0]["track"].nunique()) for m, d in data.items()},
        "tracks_left_out_split_or_merge": {
            m: int(d[0].loc[d[0]["duplicate"], "track"].nunique())
            for m, d in data.items()
        },
        "examples": {k: int(v) for k, v in examples.items()},
    }
    report["tracking"] = plot_tracking(data, tables, examples, breaks)
    good = {m: t["good"] for m, t in tables.items()}
    report["exit_change"], report["responses"] = {}, {}
    for rule, prefix in GAP_RULES.items():
        exit_, drawn, single = exit_report(good, prefix, rng)
        end = "_all_gaps" if prefix else ""
        exit_["pairs_past_axes"] = plot_exit_change(
            {k: v["next_session"] for k, v in exit_["all"].items()},
            drawn,
            rng,
            f"exit_change{end}",
        )
        report["exit_change"][rule] = exit_
        report["responses"][rule] = plot_responses(
            tables, single, rng, f"responses{end}"
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
