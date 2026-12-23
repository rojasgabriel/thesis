"""How the post-exit flash response differs from in-port, in units followed over sessions.

Question: UnitMatch tracks (`unit_tracking.py`) give each unit many sessions of
trials. (a) Is the post-exit change of a unit large against the change of its
in-port response over weeks (drift)? (b–d) Does the timing of the response
change, and does that follow the turn side, that is, where the LED panel is in
the visual field? (e) Does the change depend on the speed of the movement,
inside the same units? (f) Do narrow- and broad-spiking units change
differently? In the report only, exploratory: do sessions with a different
movement time have a different flash response (Sadeh & Clopath 2022, eLife
11:e77907)?

Sessions: GRB064 from 16 sep to 2 nov (13; the two sessions before are before a
tracking break) and all 6 GRB061 sessions, not only the main session of each
mouse (`thesis.behavior.trials.SESSIONS`). No pair of sessions across a tracking
break (GRB061 13 nov → 16 nov).

Units and tracks: as `unit_tracking.py` (quality criterion 1, UnitMatch
"intermediate" tracks, no track with two units in one session). All units with
a mean rate of 2 spikes/s or more, with no split by the sign of the flash
response. The split (StimulusResponse rule on all first flashes of the track)
is only a printed check in the report. A unit-session needs `MIN_TRIALS` paired
trials.

Flashes (paired in each completed trial): the last flash whose window (-40 to
120 ms) is in the port, and the first flash whose window starts at or after the
center exit and ends before the response entry; both 160 ms or more after the
flash before (`GAP_MIN_MS`; the first flash of a train has no flash before and is
not used): after a shorter gap the response to the flash before is still in the
window or in the 40 ms before the flash (Gabriel, 2026-12-17). Only trials with
both. The two gaps of a pair are not matched: too few trials have both flashes in
one gap class (160, 200-240, >= 280 ms) for `MIN_TRIALS`, in GRB061 in no
session. The report has the median gap of each period (`counts`). Check, "gaps
>= 80 ms": the same with 80 ms or more, with its own figure, because with 160 ms
GRB061 has 2 of its 6 sessions, too few trials for the timing (60) or 3 sessions.

Baseline: the pre-stimulus rate of the unit in each session, the mean from
-40 to 0 ms before the first flash of the trial, all trials; the same value for
the two flashes. So a post-exit change also holds the change of the firing
level. The check "40 ms before each flash" gives each flash its own baseline;
the report has every measure with it.

Amplitude: the mean rate in the shared window (`peaks.shared_window`: 25 to 45
ms in-port, 15 to 35 ms post-exit, the same for each unit) − baseline, divided
by the mean rate of the unit over all its sessions (0.5 s before to 1.5 s after
each first flash). Change = post-exit − in-port. The report also has the change
in fixed windows: full (30–120 ms), early (30–60 ms) and late (60–120 ms). In
the check by class the window is the peak (or dip) of the unit
(`peaks.window_peak`, one window for both periods).

Timing: the centre of mass (ms) of the absolute response from 30 to 120 ms, so
that a rise and a fall both count; post-exit − in-port in the same trials (60
or more). The absolute value also counts noise, which pulls both periods to the
middle (75 ms) and makes the difference too small. With the pre-stimulus
baseline the firing level counts too, so read the timing in the check, where
only the response to the flash is left. The window starts at 30 ms and misses
the start of the post-exit response, so the report also has the time of the
largest 10-ms bin of the mean trace of each mouse (0–120 ms). In the check by
class only the positive (or negative) part of the response counts.

a. Each term is the difference of two independent half-trial estimates (odd and
   even trials): noise = in-port, odd − even; change = post-exit in one half −
   in-port in the other half, same session; drift = in-port in one session (one
   half) − in-port in a later session (other half). True root-mean-square change
   over units = sqrt(mean(term²) − mean(noise²)), with the noise of the same
   sessions and periods; for drift also the noise of the two pre-stimulus
   rates. Each mouse has its own line (GRB061 drawn 1 day to the right of its
   value, so that the points do not overlap); intervals resample tracks.
b. Mean flash response in-port, after a left turn and after a right turn (units
   with 20 or more paired trials of each side). In both mice the probe is in
   left V1 (aimed at the upper field and the binocular zone by coordinates only;
   no retinotopy), which sees the right visual field; the LED panel is above the
   center port, so after a left turn it lies to the right of the head
   (contralateral), after a right turn to the left (ipsilateral).
c. Timing for each turn side.
d. The fast part of the response (20–40 ms), left − right turn. In-port (split
   by the upcoming choice) the head is in the same place for both sides: the
   control. Fast trains are rewarded on the right, so the report also tests the
   turn side within each stimulus rate and in error trials (population rate;
   side shuffled within rate). The turn side cannot separate where the panel is
   in the visual field from the direction of the turn itself.
e. Movement time (center exit to response entry), split in thirds in each
   session, then pooled per third (units in 3+ sessions). The median latency of
   the post-exit flash and the share of completed trials with a pair are given
   for each third.
f. Spike duration: the labdata waveform metric, median over the sessions of the
   unit. Narrow and broad at the minimum of its density from 0.2 to 0.6 ms.

Sampling unit: the track. The figure gives the mean of the two mice ± SEM
between them, with the units as light points and the mean of each mouse as an
open marker (a: each mouse, intervals over tracks). The report also has the
pooled median with the hierarchical bootstrap (mice, then units). No GLM fits,
no video. The exit comes with sounds (go cue before it).

Writes `figures/unit_tracking/movement.svg`, `movement_gaps_80.svg` (the check)
and `results/unit_tracking/movement.json`. A panel leaves out a mouse that has
too few trials for it, and gives the number of mice.

    THESIS_CACHE_DIR=figures/cache uv run python -m \\
        thesis.ephys.analyses.tracked_movement
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, mannwhitneyu

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.ephys.analyses.glm.peaks import shared_window, window_peak
from thesis.ephys.analyses.unit_tracking import (
    BIN_S,
    DAY_BINS,
    FF_BASE,
    GAP_MIN_MS,
    MARKERS,
    MEAN_RATE_S,
    MICE,
    MIN_RATE,
    MIN_TRIALS,
    MOV_BASE,
    MOV_CENTERS_MS,
    MOV_EDGES,
    counts,
    load_mouse,
    mouse_mean,
    objects,
    pair_tables,
    track_boot,
    track_class,
)
from thesis.ephys.cache import cached
from thesis.ephys.trials import build_trial_table
from thesis.ephys.units import fetch_unit_table
from thesis.plotting import (
    FIGURE_STYLE,
    PERIOD_COLORS,
    REFERENCE_COLOR,
    hierarchical_interval,
    label_panels,
    median_marker,
    save_figure,
)

OUT = Path("results/unit_tracking")
FIRST_SESSION = {"GRB064": "20260916_132939", "GRB061": "20261109_134551"}
# Last session before and first session after a tracking break.
BREAKS = {"GRB061": ("20261113_133142", "20261116_133457")}
GAP_CHECK_MS = 75  # the check: gaps of 80 ms or more (40-ms steps, jitter < 1 ms)
THIRDS = ("fast", "middle", "slow")
KINDS = ("all", "excited", "suppressed")  # the classes: printed check only
IN_PORT, POST_EXIT = PERIOD_COLORS["in port"], PERIOD_COLORS["after exit"]
N_PERMUTATIONS = 9999


@cached(version="v1")
def paired_counts(subject: str, session: str, min_gap_ms: int) -> pd.DataFrame:
    """Per unit: counts around the paired flashes, with trial facts.

    Each of the two flashes has a gap of `min_gap_ms` or more.
    """
    table = fetch_unit_table(subject, session, 1, include_metrics=True)
    spikes = [np.sort(np.asarray(s, float)) for s in table["spike_times_s"]]
    n = len(spikes)
    try:
        trials = build_trial_table(subject, session, include_frames=False)
    except ValueError as err:
        print(f"{subject} {session}: no trial table ({err})")
        trials = pd.DataFrame(
            columns=["early_withdrawal", "response", "rewarded", "stim_pulse_times_s"]
            + ["center_entry_s", "center_exit_s", "response_port_entry_s"]
        )
    done = trials[(trials["early_withdrawal"] == 0) & trials["response"].isin((-1, 1))]
    port_t, move_t, first_t, move_time, latency, side = [], [], [], [], [], []
    port_gap, move_gap = [], []
    all_time, paired = [], []
    for flashes, entry, leave, response, choice in zip(
        done["stim_pulse_times_s"],
        done["center_entry_s"].to_numpy(float),
        done["center_exit_s"].to_numpy(float),
        done["response_port_entry_s"].to_numpy(float),
        done["response"].to_numpy(float),
        strict=True,
    ):
        f = np.asarray(flashes, float)
        if not len(f) or not np.isfinite([entry, leave, response]).all():
            continue
        gap = np.diff(f, prepend=np.nan) * 1000
        ok = gap >= min_gap_ms
        inside = ok & (f + MOV_EDGES[0] >= entry) & (f + MOV_EDGES[-1] <= leave)
        outside = ok & (f + MOV_EDGES[0] >= leave) & (f + MOV_EDGES[-1] <= response)
        all_time.append(response - leave)
        paired.append(bool(inside.any() and outside.any()))
        if paired[-1]:
            port_t.append(f[inside][-1])
            move_t.append(f[outside][0])
            port_gap.append(gap[inside][-1])
            move_gap.append(gap[outside][0])
            first_t.append(f[0])
            move_time.append(response - leave)
            latency.append(f[outside][0] - leave)
            side.append(int(choice))
    rows = pd.DataFrame(
        {
            "unit_id": table["unit_id"].astype(int).to_numpy(),
            "spike_duration_ms": table["spike_duration_ms"].to_numpy(float),
        }
    )
    session_facts = {
        "n_trials": len(trials),
        "n_early": int((trials["early_withdrawal"] == 1).sum()),
        "n_completed": len(done),
        "pct_correct": float(100 * done["rewarded"].mean()) if len(done) else np.nan,
    }
    for key, value in session_facts.items():
        rows[key] = value
    for key, value in (
        ("pair_move_time", np.array(move_time)),
        ("pair_latency", np.array(latency)),
        ("pair_side", np.array(side, dtype=int)),
        ("pair_port_gap", np.array(port_gap)),
        ("pair_move_gap", np.array(move_gap)),
        ("all_move_time", np.array(all_time)),
        ("all_paired", np.array(paired)),
    ):
        rows[key] = objects([value] * n)
    rows["n_pairs"] = len(port_t)
    if port_t:
        rows["pair_port"] = objects(
            [counts(s, port_t, MOV_EDGES).astype(np.int32) for s in spikes]
        )
        rows["pair_move"] = objects(
            [counts(s, move_t, MOV_EDGES).astype(np.int32) for s in spikes]
        )
        rows["pair_mean"] = objects(
            [counts(s, first_t, MEAN_RATE_S)[:, 0] for s in spikes]
        )
    else:
        for column in ("pair_port", "pair_move", "pair_mean"):
            rows[column] = objects([None] * n)
    return rows


def response(c: np.ndarray, window: np.ndarray, norm: float) -> float:
    """Mean of a window of the rates `c` (flash, bin), their baseline taken off."""
    return float(c.mean(0)[window].mean() / norm)


def peak_response(c: np.ndarray, t: dict, period: str) -> float:
    """Response ÷ mean rate in the shared window, or (check) in the window of the unit."""
    trace = c.mean(0)
    if t["kind"] == "all":
        return float(shared_window(trace, MOV_CENTERS_MS, period) / t["norm"])
    return float(window_peak(trace, MOV_CENTERS_MS, t["latency_from"]) / t["norm"])


def corrected(u: pd.Series, period: str, own_baseline: bool) -> np.ndarray:
    """Rate (flash, bin) minus the pre-stimulus rate, or minus the 40 ms before each flash."""
    rate = u[period] / BIN_S
    if own_baseline:
        return rate - rate[:, MOV_BASE].mean(1, keepdims=True)
    return rate - u["ff"][:, FF_BASE].mean() / BIN_S


def summary(groups: list) -> dict:
    """Pooled median with its hierarchical interval, and the mean of the mice ± SEM.

    A mouse with no unit is left out; empty if no mouse has one.
    """
    named = {m: g for m, g in zip(MICE, groups, strict=True) if len(g)}
    if not named:
        return {}
    return hierarchical_interval(list(named.values())) | mouse_mean(named)


def build_tracks(
    mouse: str, own_baseline: bool, min_gap_ms: int
) -> tuple[list, pd.DataFrame, dict]:
    """Tracks and their paired trials in each session: "all", then by class."""
    units, pairs = load_mouse(mouse)
    sessions = sorted(s for s in units["session"].unique() if s >= FIRST_SESSION[mouse])
    paired = pd.concat(
        [paired_counts(mouse, s, min_gap_ms).assign(session=s) for s in sessions],
        ignore_index=True,
    )
    units = units.merge(
        paired, on=["session", "unit_id"], how="left", validate="one_to_one"
    )
    use = units[~units["duplicate"] & (units["session"] >= FIRST_SESSION[mouse])]
    tracks = []
    for track, g in use.groupby("track"):
        g = g.sort_values("day")
        ffs = [f for f in g["ff"] if f is not None]
        if not ffs:
            continue
        kind = track_class(ffs)
        g = g[g["n_pairs"].fillna(0) >= MIN_TRIALS]
        if not len(g):
            continue
        both = np.concatenate([*g["pair_port"], *g["pair_move"]])
        latency_from = both.mean(0) * (1 if kind == "excited" else -1)
        norm = np.concatenate(list(g["pair_mean"])).mean() / np.ptp(MEAN_RATE_S)
        if norm < MIN_RATE:
            continue
        tracks.append(
            dict(
                mouse=mouse,
                track=f"{mouse}{track}",
                kind="all",
                norm=norm,
                spike_duration_ms=float(np.nanmedian(g["spike_duration_ms"])),
                sessions=[
                    dict(
                        session=u["session"],
                        day=int(u["day"]),
                        port=corrected(u, "pair_port", own_baseline),
                        move=corrected(u, "pair_move", own_baseline),
                        move_time=u["pair_move_time"],
                        latency=u["pair_latency"],
                        side=u["pair_side"],
                        base_noise=0
                        if own_baseline
                        else (u["ff"][:, FF_BASE].mean(1) / BIN_S).var(ddof=1)
                        / len(u["ff"]),
                    )
                    for _, u in g.iterrows()
                ],
            )
        )
        if kind != "none":
            tracks.append(tracks[-1] | dict(kind=kind, latency_from=latency_from))
    return tracks, units, pairs


def across_break(mouse: str, a: str, b: str) -> bool:
    if mouse not in BREAKS:
        return False
    last, first = BREAKS[mouse]
    return a <= last and b >= first


def movement_and_drift(tracks: list) -> pd.DataFrame:
    """Noise-corrected squared changes: movement (same session) and drift (two sessions)."""
    rows = []
    for t in tracks:
        halves = []
        for s in t["sessions"]:
            odd, even = slice(0, None, 2), slice(1, None, 2)
            r = {
                (period, half): peak_response(s[period][sl], t, name)
                for period, name in (("port", "in-port"), ("move", "post-exit"))
                for half, sl in (("odd", odd), ("even", even))
            }
            noise_port = (r["port", "odd"] - r["port", "even"]) ** 2
            noise_move = (r["move", "odd"] - r["move", "even"]) ** 2
            square = (
                (r["move", "odd"] - r["port", "even"]) ** 2
                + (r["move", "even"] - r["port", "odd"]) ** 2
            ) / 2
            rows.append(
                dict(
                    track=t["track"],
                    mouse=t["mouse"],
                    kind=t["kind"],
                    term="movement",
                    days=0,
                    value=square - (noise_port + noise_move) / 2,
                    noise=noise_port,
                    signed=(r["move", "odd"] + r["move", "even"]) / 2
                    - (r["port", "odd"] + r["port", "even"]) / 2,
                )
            )
            halves.append((s, r, noise_port))
        for i in range(len(halves)):
            for j in range(i + 1, len(halves)):
                (s1, r1, n1), (s2, r2, n2) = halves[i], halves[j]
                if across_break(t["mouse"], s1["session"], s2["session"]):
                    continue
                square = (
                    (r2["port", "odd"] - r1["port", "even"]) ** 2
                    + (r2["port", "even"] - r1["port", "odd"]) ** 2
                ) / 2
                rows.append(
                    dict(
                        track=t["track"],
                        mouse=t["mouse"],
                        kind=t["kind"],
                        term="drift",
                        days=abs(s2["day"] - s1["day"]),
                        value=square
                        - (n1 + n2) / 2
                        - (s1["base_noise"] + s2["base_noise"]) / t["norm"] ** 2,
                        noise=np.nan,
                        signed=np.nan,
                    )
                )
    return pd.DataFrame(rows)


def rms(values) -> float:
    return float(np.sqrt(max(np.mean(values), 0.0)))


def movement_thirds(tracks: list) -> list:
    """Per track with 3+ sessions: the movement change in each third of movement time."""
    out = []
    for t in tracks:
        if len(t["sessions"]) < 3:
            continue
        pooled = {
            k: {"port": [], "move": [], "latency": [], "time": []} for k in THIRDS
        }
        for s in t["sessions"]:
            edges = np.quantile(s["move_time"], [1 / 3, 2 / 3])
            label = np.digitize(s["move_time"], edges)
            for k, name in enumerate(THIRDS):
                q = label == k
                for key, value in (
                    ("port", s["port"][q]),
                    ("move", s["move"][q]),
                    ("latency", s["latency"][q]),
                    ("time", s["move_time"][q]),
                ):
                    pooled[name][key].append(value)
        changes = {}
        for name, p in pooled.items():
            port, move = np.concatenate(p["port"]), np.concatenate(p["move"])
            changes[name] = peak_response(move, t, "post-exit") - peak_response(
                port, t, "in-port"
            )
        out.append(
            dict(
                track=t["track"],
                mouse=t["mouse"],
                kind=t["kind"],
                changes=changes,
                latency={
                    k: float(np.median(np.concatenate(p["latency"])))
                    for k, p in pooled.items()
                },
                time={
                    k: float(np.median(np.concatenate(p["time"])))
                    for k, p in pooled.items()
                },
            )
        )
    return out


def pair_share(units: pd.DataFrame, mouse: str) -> dict:
    """Share of completed trials with a flash pair, in each third of movement time."""
    shares = {k: [] for k in THIRDS}
    one = units[units["session"] >= FIRST_SESSION[mouse]].drop_duplicates("session")
    for _, u in one.iterrows():
        times, paired = u["all_move_time"], u["all_paired"]
        if not isinstance(times, np.ndarray) or len(times) < 15:
            continue
        label = np.digitize(times, np.quantile(times, [1 / 3, 2 / 3]))
        for k, name in enumerate(THIRDS):
            shares[name].append(float(np.mean(paired[label == k])))
    return {k: float(np.median(v)) for k, v in shares.items() if v}


def narrow_threshold(durations: np.ndarray) -> float:
    """The minimum of the density of spike durations from 0.2 to 0.6 ms."""
    grid = np.linspace(0.2, 0.6, 401)
    density = gaussian_kde(durations[np.isfinite(durations)])(grid)
    return float(grid[np.argmin(density)])


def partial_mantel(neural, behaviour, days, rng) -> dict:
    """Correlation of neural and behavioural distances with days regressed out of both."""
    n = neural.shape[0]
    iu = np.triu_indices(n, 1)

    def residual(matrix):
        y = matrix[iu]
        x = np.c_[np.ones(len(y)), days[iu]]
        return y - x @ np.linalg.lstsq(x, y, rcond=None)[0]

    rb = residual(behaviour)

    def stat(matrix):
        return float(np.corrcoef(residual(matrix), rb)[0, 1])

    observed = stat(neural)
    null = []
    for _ in range(N_PERMUTATIONS):
        p = rng.permutation(n)
        null.append(stat(neural[np.ix_(p, p)]))
    null = np.asarray(null)
    plain = float(np.corrcoef(neural[iu], behaviour[iu])[0, 1])
    return {
        "sessions": int(n),
        "pairs": int(len(iu[0])),
        "r_plain": plain,
        "r_partial_days": observed,
        "p_permutation": float(
            (1 + np.sum(np.abs(null) >= abs(observed))) / (1 + len(null))
        ),
    }


def behaviour_drift(units: pd.DataFrame, pairs: pd.DataFrame, rng) -> dict:
    """GRB064: first-flash change between sessions against movement-time change, all units."""
    use = units[units["session"] >= FIRST_SESSION["GRB064"]]
    tables = pair_tables(use, pairs)
    same, good = tables["same"], tables["good"]
    keep = same[same["active"]].copy()
    keep["session_a"] = good.loc[keep["a"], "session"].to_numpy()
    keep["session_b"] = good.loc[keep["b"], "session"].to_numpy()
    sessions = sorted(
        s
        for s, u in use.drop_duplicates("session").set_index("session").iterrows()
        if isinstance(u["all_move_time"], np.ndarray) and len(u["all_move_time"]) >= 15
    )
    facts = use.drop_duplicates("session").set_index("session")
    move = np.array([np.median(facts.loc[s, "all_move_time"]) for s in sessions])
    day = np.array([facts.loc[s, "day"] for s in sessions], float)
    n = len(sessions)
    neural = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            q = keep[
                (
                    (keep["session_a"] == sessions[i])
                    & (keep["session_b"] == sessions[j])
                )
                | (
                    (keep["session_a"] == sessions[j])
                    & (keep["session_b"] == sessions[i])
                )
            ]["ff_r"].dropna()
            if len(q) >= 5:
                neural[i, j] = neural[j, i] = 1 - float(np.median(q))
    ok = np.array([np.sum(~np.isnan(neural[k])) == n - 1 for k in range(n)])
    sessions = [s for s, o in zip(sessions, ok, strict=True) if o]
    neural, move, day = neural[np.ix_(ok, ok)], move[ok], day[ok]
    np.fill_diagonal(neural, 0)
    behaviour = np.abs(move[:, None] - move[None, :]) * 1000
    days = np.abs(day[:, None] - day[None, :])
    result = partial_mantel(neural, behaviour, days, rng)
    iu = np.triu_indices(len(sessions), 1)
    result.update(
        sessions_used=[s[:8] for s in sessions],
        median_move_time_ms={
            s[:8]: round(float(m) * 1000) for s, m in zip(sessions, move, strict=True)
        },
        points={
            "behaviour_ms": behaviour[iu].tolist(),
            "neural": neural[iu].tolist(),
            "days": days[iu].tolist(),
        },
    )
    return result


RESP = (MOV_CENTERS_MS > 30) & (MOV_CENTERS_MS < 120)
EARLY = (MOV_CENTERS_MS > 30) & (MOV_CENTERS_MS < 60)
LATE = (MOV_CENTERS_MS > 60) & (MOV_CENTERS_MS < 120)


def centre(c: np.ndarray, kind: str) -> float:
    """Centre of mass (ms) of the response, 30–120 ms: absolute, or the sign of the class."""
    r = c.mean(0)[RESP]
    w = np.abs(r) if kind == "all" else np.clip(r if kind == "excited" else -r, 0, None)
    return (
        float(np.sum(MOV_CENTERS_MS[RESP] * w) / np.sum(w)) if w.sum() > 0 else np.nan
    )


SIDES = {"left turn": -1, "right turn": 1}
# 20–40 ms after the flash: the fast transient after a left turn.
FAST = (MOV_CENTERS_MS > 20) & (MOV_CENTERS_MS < 40)
MIN_SIDE_TRIALS = 20


def trace(c: np.ndarray, norm: float) -> np.ndarray:
    return c.mean(0) / norm


def timing(tracks: list, rng, n_boot: int = 500) -> list:
    """Per unit (all sessions pooled): response timing and the fast part, by turn side.

    In the port the head is in the same place whatever the next choice is, so
    the split of in-port flashes by the upcoming side is the control.
    """
    out = []
    for t in tracks:
        port = np.concatenate([s["port"] for s in t["sessions"]])
        move = np.concatenate([s["move"] for s in t["sessions"]])
        side = np.concatenate([s["side"] for s in t["sessions"]])
        if len(port) < 60:
            continue
        kind, norm = t["kind"], t["norm"]
        a, b = centre(port, kind), centre(move, kind)
        if not np.isfinite(a) or not np.isfinite(b):
            continue
        idx = rng.integers(0, len(port), (n_boot, len(port)))
        draws = [centre(move[i], kind) - centre(port[i], kind) for i in idx]
        item = dict(
            track=t["track"],
            mouse=t["mouse"],
            kind=kind,
            trials=len(port),
            port=a,
            move=b,
            shift=b - a,
            ci=[float(v) for v in np.nanpercentile(draws, [2.5, 97.5])],
            early=response(move, EARLY, norm) - response(port, EARLY, norm),
            late=response(move, LATE, norm) - response(port, LATE, norm),
            full=response(move, RESP, norm) - response(port, RESP, norm),
            shared=peak_response(move, t, "post-exit")
            - peak_response(port, t, "in-port"),
            traces={"in-port": trace(port, norm), "post-exit": trace(move, norm)},
        )
        sides_ok = all(np.sum(side == v) >= MIN_SIDE_TRIALS for v in SIDES.values())
        if sides_ok:
            for name, v in SIDES.items():
                q = side == v
                item["traces"][f"post-exit, {name}"] = trace(move[q], norm)
                item[f"shift, {name}"] = centre(move[q], kind) - centre(port[q], kind)
                item[f"fast in-port, {name}"] = response(port[q], FAST, norm)
                item[f"fast post-exit, {name}"] = response(move[q], FAST, norm)
                item[f"full in-port, {name}"] = response(port[q], RESP, norm)
                item[f"full post-exit, {name}"] = response(move[q], RESP, norm)
            item["fast left − right, in-port"] = (
                item["fast in-port, left turn"] - item["fast in-port, right turn"]
            )
            item["fast left − right, post-exit"] = (
                item["fast post-exit, left turn"] - item["fast post-exit, right turn"]
            )
            for name in SIDES:
                item[f"full change, {name}"] = (
                    item[f"full post-exit, {name}"] - item[f"full in-port, {name}"]
                )
        out.append(item)
    return out


def strip(ax, x: float, groups: dict, color, lim: float, seed: int) -> None:
    """Units of each mouse as light points, open means, mean of the mice ± SEM."""
    rng = np.random.default_rng(seed)
    groups = {m: np.asarray(v, float) for m, v in groups.items() if len(v)}
    for k, (mouse, values) in enumerate(groups.items()):
        values = values[np.isfinite(values)]
        at = x - 0.2 + 0.22 * k + rng.uniform(-0.07, 0.07, len(values))
        out = np.abs(values) > lim
        kw = dict(s=7, marker=MARKERS[mouse], clip_on=False)
        ax.scatter(at[~out], values[~out], color=color, alpha=0.3, lw=0, **kw)
        ax.scatter(
            at[out],
            values[out].clip(-lim, lim),
            facecolor="none",
            edgecolor=color,
            alpha=0.5,
            lw=0.6,
            **kw,
        )
        median_marker(
            ax, x + 0.3 + 0.1 * k, np.mean(values), MARKERS[mouse], color, size=5
        )
    mice = mouse_mean({m: v[np.isfinite(v)] for m, v in groups.items()})
    ax.errorbar(
        x + 0.18,
        mice["mean_of_mice"],
        yerr=mice["sem_of_mice"],
        color=color,
        fmt="o",
        ms=5,
        capsize=2,
        zorder=6,
    )


def mouse_key(ax, x: float, y: float) -> None:
    """The marker of each mouse, once per figure."""
    for k, mouse in enumerate(MICE):
        ax.plot(
            x,
            y - 0.06 * k,
            MARKERS[mouse],
            ms=4,
            color="black",
            transform=ax.transAxes,
            clip_on=False,
        )
        ax.text(
            x + 0.035,
            y - 0.06 * k,
            mouse,
            transform=ax.transAxes,
            va="center",
            fontsize=6,
        )


def plot(
    report: dict,
    change: pd.DataFrame,
    thirds: list,
    tracks: list,
    times: list,
    threshold: float,
    name: str,
) -> None:
    times = [t for t in times if t["kind"] == "all"]
    thirds = [t for t in thirds if t["kind"] == "all"]
    sided = [t for t in times if "shift, left turn" in t]
    # A mouse with too few trials for a panel is not in it.
    mice = [m for m in MICE if any(t["mouse"] == m for t in sided)]

    def count(n):
        return "1 mouse" if n == 1 else f"{n} mice"

    def by_mouse(key):
        return {m: [t[key] for t in sided if t["mouse"] == m] for m in mice}

    def limit(values):
        return float(np.nanpercentile(np.abs(values), 98))

    with plt.rc_context(FIGURE_STYLE):
        fig = plt.figure(figsize=(11, 7.4))
        grid = fig.add_gridspec(2, 3, hspace=0.5, wspace=0.42)
        axes = [fig.add_subplot(grid[r, c]) for r in range(2) for c in range(3)]

        # a: post-exit change against drift
        ax = axes[0]
        for k, mouse in enumerate(MICE):
            r = report["movement_vs_drift"][mouse]["all"]
            # The second mouse a little to the right: both can have a point at 1 day.
            x = [b["days_median"] + k for b in r["drift"]]
            ax.plot(x, [b["rms"] for b in r["drift"]], color=IN_PORT, lw=1.2)
            for at, b in zip(x, r["drift"], strict=True):
                ax.plot([at] * 2, b["ci"], color=IN_PORT, lw=1)
                median_marker(ax, at, b["rms"], MARKERS[mouse], IN_PORT, size=5)
            m, at = r["movement"], -9 + 3 * k
            ax.plot([at] * 2, m["ci"], color=POST_EXIT, lw=1.3)
            median_marker(ax, at, m["rms"], MARKERS[mouse], POST_EXIT, size=5)
        ax.set_xlim(-13, 40)
        top = max(
            b["ci"][1]
            for m in MICE
            for r in [report["movement_vs_drift"][m]["all"]]
            for b in (r["movement"], *r["drift"])
        )
        ax.set_ylim(0, 1.45 * top)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.text(
            0.03,
            0.97,
            "post-exit − in-port",
            color=POST_EXIT,
            transform=ax.transAxes,
            va="top",
        )
        ax.text(
            0.03,
            0.89,
            "in-port, one session − another",
            color=IN_PORT,
            transform=ax.transAxes,
            va="top",
        )
        ax.set_xlabel("days between sessions")
        ax.set_ylabel(
            "true change of the flash response\n(RMS over units, ÷ mean rate)"
        )
        mouse_key(ax, 0.72, 0.78)

        # b: mean flash response in-port and after each turn
        ax = axes[1]
        for label, color, ls in (
            ("in-port", IN_PORT, "-"),
            ("post-exit, left turn", POST_EXIT, "-"),
            ("post-exit, right turn", POST_EXIT, "--"),
        ):
            traces = np.array(
                [
                    np.mean([t["traces"][label] for t in sided if t["mouse"] == m], 0)
                    for m in mice
                ]
            )
            mean = traces.mean(0)
            ax.plot(MOV_CENTERS_MS, mean, color=color, ls=ls, lw=1.5)
            if len(mice) == 1:
                continue
            sem = traces.std(0, ddof=1) / np.sqrt(len(mice))
            ax.fill_between(
                MOV_CENTERS_MS, mean - sem, mean + sem, color=color, alpha=0.15, lw=0
            )
        ax.axvline(0, ymax=0.74, color="black", ls="--", lw=0.8)
        ax.axhline(0, color=REFERENCE_COLOR, lw=0.6)
        low, high = ax.get_ylim()
        ax.set_ylim(low, high + 0.38 * (high - low))
        for k, (text, color) in enumerate(
            (
                (f"in-port, {len(sided)} units, {count(len(mice))}", IN_PORT),
                ("post-exit, left turn (solid)", POST_EXIT),
                ("post-exit, right turn (dashed)", POST_EXIT),
            )
        ):
            ax.text(
                0.03,
                0.97 - 0.08 * k,
                text,
                color=color,
                transform=ax.transAxes,
                va="top",
            )
        ax.set_xlabel("time from flash (ms)")
        ax.set_ylabel("firing minus pre-stimulus rate\n(÷ mean rate)")

        # c: timing after each turn; d: the fast part, left − right turn
        for ax, names, label in (
            (
                axes[2],
                {
                    "shift, left turn": ("left turn", "black"),
                    "shift, right turn": ("right turn", "black"),
                },
                "response timing, post-exit − in-port\n(centre of mass, ms)",
            ),
            (
                axes[3],
                {
                    "fast left − right, in-port": ("in-port\n(next choice)", IN_PORT),
                    "fast left − right, post-exit": ("post-exit", POST_EXIT),
                },
                "20–40 ms response, left − right turn\n(÷ mean rate)",
            ),
        ):
            values = np.concatenate([v for k in names for v in by_mouse(k).values()])
            lim = limit(values)
            for x, (key, (_, color)) in enumerate(names.items()):
                strip(ax, x, by_mouse(key), color, lim, seed=x)
            ax.set_xticks(range(2), [n for n, _ in names.values()])
            for tick, (_, color) in zip(
                ax.get_xticklabels(), names.values(), strict=True
            ):
                tick.set_color(color)
            ax.set_ylim(-lim, lim)
            ax.set_ylabel(label)
            ax.set_xlabel(
                f"one point per unit, {count(len(mice))}\n(open: {np.sum(np.abs(values) > lim)} past the axis)"
            )

        # e: movement time
        ax = axes[4]
        every = np.array([[t["changes"][n] for n in THIRDS] for t in thirds])
        lim = limit(every)
        for row in every:
            ax.plot(range(3), row, color="black", alpha=0.07, lw=0.6)
        r = report["movement_time"]["all"]["mice"]
        for k, mouse in enumerate(MICE):
            for x, n in enumerate(THIRDS):
                if mouse not in r[n]["mean_of_each_mouse"]:
                    continue
                median_marker(
                    ax,
                    x + 0.1 + 0.08 * k,
                    r[n]["mean_of_each_mouse"][mouse],
                    MARKERS[mouse],
                    "black",
                    size=5,
                )
        ax.errorbar(
            range(3),
            [r[n]["mean_of_mice"] for n in THIRDS],
            yerr=[r[n]["sem_of_mice"] or np.nan for n in THIRDS],
            color="black",
            marker="o",
            ms=5,
            lw=1.6,
            capsize=2,
            zorder=6,
        )
        facts = report["movement_time"]
        ax.set_xticks(range(3), [f"{n}\n{facts['time_ms'][n]:.0f} ms" for n in THIRDS])
        ax.set_ylim(-lim, lim)
        ax.set_xlim(-0.2, 2.4)
        facts["unit_values_past_axes"] = int(np.sum(np.abs(every) > lim))
        ax.set_xlabel(
            f"third of movement time (median)\n{len(thirds)} units in ≥ 3 sessions, "
            f"{count(len({t['mouse'] for t in thirds}))} "
            f"({facts['unit_values_past_axes']} values past the axis)"
        )
        ax.set_ylabel("post-exit change\n(post-exit − in-port, ÷ mean rate)")

        # f: spike duration
        ax = axes[5]
        facts = report["spike_duration"]
        lim = facts["display_limit"]
        for x, width in enumerate(("narrow", "broad")):
            strip(ax, x, facts["all"][width]["by_mouse"], "black", lim, seed=10 + x)
        ax.set_xticks(range(2), ["narrow spikes", "broad spikes"])
        ax.set_ylim(-lim, lim)
        ax.set_ylabel("post-exit change\n(post-exit − in-port, ÷ mean rate)")
        ax.set_xlabel(
            f"spike duration < or ≥ {threshold:.2f} ms\n"
            f"(open: {facts['past_axes']} units past the axis)"
        )
        for ax in (axes[2], axes[3], axes[5]):
            ax.set_xlim(-0.45, 1.5)
        for ax in axes[2:]:
            ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
        label_panels(axes, x=-0.2, y=1.04)
        fig.savefig(
            Path("figures/unit_tracking", f"{name}.png"), dpi=150, bbox_inches="tight"
        )
        print(save_figure(fig, OUT / name))


def turn_side_within_rate(
    mouse: str, sessions: list, rng, own_baseline: bool, min_gap_ms: int
) -> dict:
    """Population control: the fast after-exit response by turn side within each rate.

    All units of each session; the first post-exit flash of each completed trial
    with a gap of `min_gap_ms` or more; rate 20–40 ms after it minus the pre-stimulus rate of the
    session (or minus -40–0 ms before it if `own_baseline`), in spikes/s per unit. Fast trains are rewarded on the right, so the turn side
    goes with the rate; the left-turn effect is fitted with the rate as a
    factor and tested by shuffling the side within each rate.
    """
    rows = []
    for session in sessions:
        try:
            trials = build_trial_table(mouse, session, include_frames=False)
        except ValueError:
            continue
        units = fetch_unit_table(mouse, session, 1, include_metrics=False)
        spikes = np.sort(
            np.concatenate([np.asarray(x, float) for x in units["spike_times_s"]])
        )
        done = trials[
            (trials["early_withdrawal"] == 0) & trials["response"].isin((-1, 1))
        ]
        first = np.array([f[0] for f in trials["stim_pulse_times_s"] if len(f)])
        prestim = counts(spikes, first, np.array([-0.04, 0])).mean() / 0.04
        for _, r in done.iterrows():
            f = np.asarray(r["stim_pulse_times_s"], float)
            ends = [r["center_entry_s"], r["center_exit_s"], r["response_port_entry_s"]]
            if not len(f) or not np.isfinite(ends).all():
                continue
            gap = np.diff(f, prepend=np.nan) * 1000
            outside = (
                (gap >= min_gap_ms)
                & (f + MOV_EDGES[0] >= ends[1])
                & (f + MOV_EDGES[-1] <= ends[2])
            )
            if not outside.any():
                continue
            x = f[outside][0]
            own = np.diff(np.searchsorted(spikes, [x - 0.04, x]))[0] / 0.04
            base = own if own_baseline else prestim
            fast = np.diff(np.searchsorted(spikes, [x + 0.02, x + 0.04]))[0] / 0.02
            rows.append(
                (
                    float(r["visual_stim_rate_hz"]),
                    int(r["response"]),
                    int(r["rewarded"]),
                    (fast - base) / len(units),
                    float(gap[outside][0]),
                    1000 * float(x - ends[1]),
                )
            )
    d = pd.DataFrame(
        rows, columns=["rate", "side", "rewarded", "fast", "gap_ms", "latency_ms"]
    )
    x = pd.get_dummies(d["rate"].astype(str)).astype(float)
    x["left"] = (d["side"] == -1).astype(float)
    effect = float(
        np.linalg.lstsq(x.to_numpy(), d["fast"].to_numpy(), rcond=None)[0][-1]
    )
    null = []
    for _ in range(N_PERMUTATIONS // 5):
        shuffled = d.groupby("rate")["side"].transform(
            lambda v: rng.permutation(v.to_numpy())
        )
        x["left"] = (shuffled.to_numpy() == -1).astype(float)
        null.append(
            np.linalg.lstsq(x.to_numpy(), d["fast"].to_numpy(), rcond=None)[0][-1]
        )
    within = {}
    for rate, q in d.groupby("rate"):
        a, b = q[q["side"] == -1]["fast"], q[q["side"] == 1]["fast"]
        if len(a) >= 5 and len(b) >= 5:
            within[f"{rate:g} Hz"] = {
                "left − right": float(a.mean() - b.mean()),
                "n left": len(a),
                "n right": len(b),
            }
    errors = d[d["rewarded"] == 0]
    return {
        "trials": int(len(d)),
        "left_turn_effect_rate_as_factor": effect,
        "p_side_shuffled_within_rate": float(
            (1 + np.sum(np.abs(null) >= abs(effect))) / (1 + len(null))
        ),
        "within_rate": within,
        "error_trials_mean_by_side": {
            "left": float(errors.loc[errors["side"] == -1, "fast"].mean()),
            "right": float(errors.loc[errors["side"] == 1, "fast"].mean()),
            "n left": int((errors["side"] == -1).sum()),
            "n right": int((errors["side"] == 1).sum()),
        },
        "median_gap_ms_by_side": {
            "left": float(d.loc[d["side"] == -1, "gap_ms"].median()),
            "right": float(d.loc[d["side"] == 1, "gap_ms"].median()),
        },
        "median_latency_ms_by_side": {
            "left": float(d.loc[d["side"] == -1, "latency_ms"].median()),
            "right": float(d.loc[d["side"] == 1, "latency_ms"].median()),
        },
    }


def drift_report(change: pd.DataFrame, rng) -> dict:
    out = {}
    for mouse in MICE:
        out[mouse] = {}
        for kind in KINDS:
            q = change[(change["kind"] == kind) & (change["mouse"] == mouse)]
            mv = q[q["term"] == "movement"]
            if not len(mv):
                continue
            drift = []
            for lo, hi in zip(DAY_BINS[:-1], DAY_BINS[1:], strict=False):
                d = q[(q["term"] == "drift") & (q["days"] >= lo) & (q["days"] < hi)]
                if len(d) >= 5:
                    drift.append(
                        {
                            "days_median": float(np.median(d["days"])),
                            "rms": rms(d["value"]),
                            "ci": track_boot(d["value"], d["track"], rng, stat=rms),
                            "pairs": int(len(d)),
                        }
                    )
            alld = q[q["term"] == "drift"]
            out[mouse][kind] = {
                "movement": {
                    "rms": rms(mv["value"]),
                    "ci": track_boot(mv["value"], mv["track"], rng, stat=rms),
                    "unit_sessions": int(len(mv)),
                    "median_signed_change": float(np.median(mv["signed"])),
                    "noise_rms_half_trials": float(np.sqrt(np.mean(mv["noise"]))),
                },
                "drift": drift,
                "drift_all_days": {
                    "rms": rms(alld["value"]) if len(alld) else None,
                    "ci": track_boot(alld["value"], alld["track"], rng, stat=rms)
                    if len(alld)
                    else None,
                    "pairs": int(len(alld)),
                },
            }
    return out


def pair_facts(units: pd.DataFrame, mouse: str, tracks: list) -> dict:
    """Flash pairs, sessions and units of a mouse, and the gaps before the two flashes."""
    one = units[units["session"] >= FIRST_SESSION[mouse]].drop_duplicates("session")
    used = one[one["n_pairs"] >= MIN_TRIALS]
    port, move = (
        np.concatenate([np.empty(0), *used[c]])
        for c in ("pair_port_gap", "pair_move_gap")
    )
    every = [t for t in tracks if t["kind"] == "all" and t["mouse"] == mouse]
    return {
        "trials_with_a_flash_pair": int(one["n_pairs"].sum()),
        "sessions_with_a_flash_pair": int((one["n_pairs"] > 0).sum()),
        "sessions_used": len(used),
        "trials_used": len(port),
        "units": len(every),
        "unit_sessions": sum(len(t["sessions"]) for t in every),
        "median_gap_ms": {
            "in-port": float(np.median(port)),
            "post-exit": float(np.median(move)),
        }
        if len(port)
        else None,
        "share_of_pairs_with_the_same_gap": float(
            np.mean(np.rint(port / 40) == np.rint(move / 40))
        )
        if len(port)
        else None,
    }


def analyze(own_baseline: bool, min_gap_ms: int) -> tuple:
    """Return the report and what `plot` needs, with one baseline and one gap rule."""
    rng = np.random.default_rng(0)
    tracks, data = [], {}
    for mouse in MICE:
        t, units, pairs = build_tracks(mouse, own_baseline, min_gap_ms)
        tracks.extend(t)
        data[mouse] = (units, pairs)
    report: dict = {
        "counts": {m: pair_facts(data[m][0], m, tracks) for m in MICE},
        "tracks": {m: sum(t["mouse"] == m for t in tracks) for m in MICE},
        "tracks_by_class": {
            k: {
                m: sum(t["kind"] == k and t["mouse"] == m for t in tracks) for m in MICE
            }
            for k in KINDS
        },
    }
    change = movement_and_drift(tracks)
    report["movement_vs_drift"] = drift_report(change, rng)

    times = timing(tracks, rng)
    report["timing"] = {}
    keys = (
        "shift",
        "early",
        "late",
        "full",
        "shared",
        "shift, left turn",
        "shift, right turn",
        "fast in-port, left turn",
        "fast in-port, right turn",
        "fast post-exit, left turn",
        "fast post-exit, right turn",
        "fast left − right, in-port",
        "fast left − right, post-exit",
        "full change, left turn",
        "full change, right turn",
    )
    for kind in KINDS:
        items = [t for t in times if t["kind"] == kind]
        entry = {}
        for key in keys:
            groups = [
                np.array([t[key] for t in items if t["mouse"] == m and key in t])
                for m in MICE
            ]
            groups = [g[np.isfinite(g)] for g in groups]
            entry[key] = summary(groups)
            entry[key]["units"] = [int(len(g)) for g in groups]
        entry["units_per_mouse"] = {
            m: sum(t["mouse"] == m for t in items) for m in MICE
        }
        entry["earlier_interval_below_0"] = {
            m: sum(t["ci"][1] < 0 for t in items if t["mouse"] == m) for m in MICE
        }
        entry["later_interval_above_0"] = {
            m: sum(t["ci"][0] > 0 for t in items if t["mouse"] == m) for m in MICE
        }
        entry["centre_ms_median"] = {
            m: {
                "in-port": float(
                    np.median([t["port"] for t in items if t["mouse"] == m])
                ),
                "post-exit": float(
                    np.median([t["move"] for t in items if t["mouse"] == m])
                ),
            }
            for m in MICE
            if any(t["mouse"] == m for t in items)
        }
        entry["largest_bin_of_mean_trace_ms"] = {
            m: {
                p: float(
                    MOV_CENTERS_MS[MOV_CENTERS_MS > 0][
                        np.mean([t["traces"][p] for t in items if t["mouse"] == m], 0)[
                            MOV_CENTERS_MS > 0
                        ].argmax()
                    ]
                )
                for p in ("in-port", "post-exit")
            }
            for m in MICE
            if any(t["mouse"] == m for t in items)
        }
        report["timing"][kind] = entry

    thirds = movement_thirds(tracks)
    everyone = [t for t in thirds if t["kind"] == "all"]
    report["movement_time"] = {
        "time_ms": {
            n: 1000 * float(np.median([t["time"][n] for t in everyone])) for n in THIRDS
        },
        "latency_ms": {
            n: 1000 * float(np.median([t["latency"][n] for t in everyone]))
            for n in THIRDS
        },
        "share_of_trials_paired": {m: pair_share(data[m][0], m) for m in MICE},
    }
    for kind in KINDS:
        items = [t for t in thirds if t["kind"] == kind]
        med, ci, mice = {}, {}, {}
        for n in THIRDS:
            groups = [
                np.array([t["changes"][n] for t in items if t["mouse"] == m])
                for m in MICE
            ]
            s = summary(groups)
            med[n], ci[n] = s.get("median"), s.get("interval_95")
            mice[n] = mouse_mean(dict(zip(MICE, groups, strict=True)))
        slope_groups = [
            np.array(
                [
                    t["changes"]["fast"] - t["changes"]["slow"]
                    for t in items
                    if t["mouse"] == m
                ]
            )
            for m in MICE
        ]
        report["movement_time"][kind] = {
            "units_per_mouse": {
                m: int(len(g)) for m, g in zip(MICE, slope_groups, strict=True)
            },
            "median": med,
            "ci": ci,
            "mice": mice,
            "fast_minus_slow": summary(slope_groups),
        }

    threshold = narrow_threshold(
        np.array([t["spike_duration_ms"] for t in tracks if t["kind"] == "all"])
    )
    report["spike_duration"] = {"threshold_ms": threshold}
    pooled = {}
    for t in tracks:
        port = np.concatenate([s["port"] for s in t["sessions"]])
        move = np.concatenate([s["move"] for s in t["sessions"]])
        pooled[t["kind"], t["track"]] = peak_response(
            move, t, "post-exit"
        ) - peak_response(port, t, "in-port")
    allv = np.array([v for (kind, _), v in pooled.items() if kind == "all"])
    changes = {
        m: [
            pooled["all", t["track"]]
            for t in tracks
            if (t["kind"], t["mouse"]) == ("all", m)
        ]
        for m in MICE
    }
    report["change_all_units"] = mouse_mean(changes) | {
        "interval_of_each_mouse": {
            m: track_boot(v, np.arange(len(v)), rng, stat=np.mean)
            for m, v in changes.items()
            if v
        },
        "units": {m: len(v) for m, v in changes.items()},
    }
    lim = float(np.nanpercentile(np.abs(allv), 98))
    report["spike_duration"]["display_limit"] = lim
    report["spike_duration"]["past_axes"] = int(np.sum(np.abs(allv) > lim))
    for kind in KINDS:
        entry = {}
        for width, test in (
            ("narrow", lambda d: d < threshold),
            ("broad", lambda d: d >= threshold),
        ):
            sel = [
                t for t in tracks if t["kind"] == kind and test(t["spike_duration_ms"])
            ]
            by_mouse = {
                m: [pooled[kind, t["track"]] for t in sel if t["mouse"] == m]
                for m in MICE
            }
            s = summary([np.array(v) for v in by_mouse.values()])
            entry[width] = {
                **mouse_mean(by_mouse),
                "units_per_mouse": {m: len(v) for m, v in by_mouse.items()},
                "median": s.get("median"),
                "ci": s.get("interval_95"),
                "median_of_each_mouse": s.get("median_of_each_mouse"),
                "by_mouse": by_mouse,
            }
        a = np.concatenate([np.array(v) for v in entry["narrow"]["by_mouse"].values()])
        b = np.concatenate([np.array(v) for v in entry["broad"]["by_mouse"].values()])
        entry["p_mann_whitney"] = float(mannwhitneyu(a, b).pvalue)
        report["spike_duration"][kind] = entry

    units64, pairs64 = data["GRB064"]
    report["behaviour_drift"] = behaviour_drift(units64, pairs64, rng)
    report["turn_side_within_rate"] = {
        m: turn_side_within_rate(
            m,
            sorted(s for s in data[m][0]["session"].unique() if s >= FIRST_SESSION[m]),
            rng,
            own_baseline,
            min_gap_ms,
        )
        for m in MICE
    }
    return report, change, thirds, tracks, times, threshold


def main() -> None:
    Path("figures/unit_tracking").mkdir(parents=True, exist_ok=True)
    reports = {}
    for min_gap_ms, name in (
        (GAP_MIN_MS, "movement"),
        (GAP_CHECK_MS, "movement_gaps_80"),
    ):
        report, *drawn = analyze(False, min_gap_ms)
        plot(report, *drawn, name)
        report["check, 40 ms before each flash"] = analyze(True, min_gap_ms)[0]
        reports[name] = report
    report = reports["movement"]
    report["check, gaps >= 80 ms"] = reports["movement_gaps_80"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "movement.json").write_text(json.dumps(report, indent=1, default=float))
    for rule, r in reports.items():
        print(rule, json.dumps(r["counts"], indent=1))


if __name__ == "__main__":
    main()
