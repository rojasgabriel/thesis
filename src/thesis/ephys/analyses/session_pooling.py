"""Do more sessions of a mouse make the post-exit flash response more precise?

Feasibility only: the main analyses stay on `SESSIONS`.

Comparison: three sets of data for each mouse, with one and the same measure.
- main: the units and flashes of the analyzed session (`RECORDED`).
- A, more units: the main units and one unit for each UnitMatch track that is
  absent from the main session, taken from its session with the most post-exit
  flashes. Each unit keeps the flashes of its own session.
- B, more trials: the main units; a tracked unit pools the flashes of all
  sessions of its track.

Units: `fit.analysis_units(..., "all")` (quality 1, stability 0, fit
exclusions) with >=2 spikes/s, firing divided by the mean rate. Tracks:
the intermediate UnitMatch ID. A track with two units in one session (a split or
a merge) is not used in B. Uncertain matches: `counts` also uses the liberal ID
(fewest different units) and the conservative ID (most). Main units with such a
track stay in main, A and B here, but not in `counts`, so those numbers are a
little smaller.

Flashes: nonfirst flashes after a gap of >=160 ms with a complete -40 to 120 ms
window before the response entry; in-port -480 to -40 ms and post-exit 0 to
160 ms from the center exit. Inside a session, both groups get the same total
weight in each gap class (160, 200-240, >=280 ms). Trials: those of
`flash_context.trial_data` (completed, nonoverlapping, probe-covered, visual).

Baseline: the firing of each unit from -40 to 0 ms before the first flash of the
trial, the mean over all trials of its session, the same for in-port and
post-exit. Check: the 40 ms before each flash.

Measures, post-exit minus in-port, from raw 1 ms counts of the population mean:
- 25% time: the time when 25% of the evoked spikes up to 80 ms have arrived
  (`peaks.evoked_time`), with three baselines: pre-stimulus; flash minus empty
  flash slot (the mean empty slot of the same session, period and gap class is
  subtracted, so the shared baseline cancels); 40 ms before each flash (check).
  With the pre-stimulus baseline the in-port time is undefined, because in-port
  firing stays below that baseline also during the response (`levels`).
- size: the flash peak (`peaks.window_peak`): the mean from -10 to +10 ms around
  the center of the largest 10 ms bin from 0 to 120 ms, found in each period
  apart, signed, with the same three baselines.
All windows are used (column `windows` of precision.csv). An empty-slot window
can hold the response to the next flash, and an in-port window that starts after
-120 ms holds up to 80 ms of post-exit firing, so the values are not those of
isolated in-port flashes; main, A and B share this. In a draw, a gap class
without empty slots in one period is left out of both periods.

Sampling unit: the mouse (mean +/- SEM between mice). The interval of one mouse
resamples the trials inside each session (one draw for all units of the session;
flashes and baseline follow their trial) and the units inside the mouse, with a
correction (`add_corrected`); also trials only and units only, to show which of
the two is the larger noise source (`glm/trials_or_units.py` continues this).

Checks of the matches (`match_checks`), on signals that UnitMatch does not use:
the in-port flash trace, the post-exit minus in-port change in firing (15 to
70 ms after the flash) and the mean rate. Pairs: two halves of one session (the
upper limit), the same track in two sessions, and neighbours (two sessions,
different tracks, centroids <50 um apart).

Exclusions: a session without StreamSync has no flash file and is left out.
Sessions that fail the camera or GLM rule are not excluded here: these measures
use neither.

Needs the UnitMatch tables `<mouse>_ids.csv` and `<mouse>_pairs.csv`
(`preprocessing/unit_match.py`, `unit_match_run.py`) in `--matches`. Run where
the database is reachable, then analyze (4 CPUs, about 2 h for 1000 draws):

    uv run python -m thesis.ephys.analyses.session_pooling extract \\
        GRB064 20261007_141927 20261008_143359
    sbatch -p normal -c 4 -t 08:00:00 -J pool_final --wrap "OMP_NUM_THREADS=1 \\
        uv run python -m thesis.ephys.analyses.session_pooling analyze"

Writes `sessions/<mouse>_<session>.npz` and `precision.csv` in `--out`; the
counts and the checks are printed.
"""

import argparse
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from thesis.behavior.trials import RECORDED
from thesis.ephys.analyses.glm.peaks import evoked_time, window_peak
from thesis.plotting import crossed_factor

OUT_DIR = Path("results/session_pooling")
MATCH_DIR = Path("results/unit_match")
LAGS_MS = np.arange(-40, 120)
MIN_RATE_HZ = 2
NEIGHBOUR_UM = 50
DRAWS = 1000
WINDOWS = "all: in-port windows can reach 80 ms after the exit"
TRACKS = ("track_liberal", "track", "track_conservative")
MEASURES = (
    "25% time, pre-stimulus",
    "size, pre-stimulus",
    "25% time, flash minus empty slot",
    "size, flash minus empty slot",
    "25% time, 40 ms before each flash",
    "size, 40 ms before each flash",
)


def extract(mouse: str, session: str, out: Path) -> None:
    """Save the raw 1 ms counts of every unit around flashes and empty flash slots.

    Both have no flash in the 120 ms before them. An empty slot lies on the 40 ms
    flash grid of the trial, within 1 s of the first flash. Windows may cross the
    center exit. Columns of `events`: trial, post-exit, gap (40 ms slots), flash
    (1) or empty (0), time to the next flash (ms), time from the center exit (ms),
    time from the first flash (ms). `prestim` (unit, trial) is the firing -40 to
    0 ms before the first flash divided by the mean rate of the unit.
    """
    from thesis.ephys.analyses.glm import dmat, fit
    from thesis.ephys.analyses.glm.flash_context import trial_data

    trials, align, centers, valid, _ = trial_data(mouse, session)
    slot = dmat.FLASH_SLOT_S
    rows, events = [], []
    for i, trial in enumerate(trials.itertuples()):
        times = np.asarray(trial.stim_pulse_times_s)
        at = np.rint((times - times[0]) / slot).astype(int)
        for k in range(3, 25):
            last = at[at < k].max()
            gap = k - last
            if gap < 3:
                continue
            here = np.flatnonzero(at == k)
            # an empty slot keeps the timing offset of the flash before it
            time = (
                times[here[0]]
                if len(here)
                else times[np.flatnonzero(at == last)[0]] + gap * slot
            )
            start = (time - align[i] - centers[0]) / dmat.BINWIDTH_S
            ix = int(np.rint(start)) + LAGS_MS
            if ix[0] < 0 or ix[-1] >= len(centers) or not valid[i, ix].all():
                continue
            later = times[at > k]
            events.append(
                [
                    int(trial.trial_num),
                    time >= trial.center_exit_s,
                    gap,
                    len(here) > 0,
                    (later[0] - time) * 1000 if len(later) else 1e4,
                    (time - trial.center_exit_s) * 1000,
                    (time - align[i]) * 1000,
                ]
            )
            rows.append(i * len(centers) + ix)
    rows = np.array(rows)
    before = int(np.rint(-centers[0] / dmat.BINWIDTH_S)) + np.arange(-40, 0)
    before = np.arange(len(trials))[:, None] * len(centers) + before
    spikes, rates, ids, prestim = [], [], [], []
    metadata = dict(subject_name=mouse, session_name=session)
    for unit in fit.analysis_units(dict(metadata=metadata), "all"):
        counts = fit.build_unit_counts(align, unit["spike_times"])
        rate = counts[valid.ravel()].mean() / dmat.BINWIDTH_S
        if rate < MIN_RATE_HZ:
            continue
        spikes.append(counts[rows].astype("uint8"))
        rates.append(rate)
        ids.append(unit["unit_id"])
        prestim.append(counts[before].mean(1) / dmat.BINWIDTH_S / rate)
    path = out / "sessions" / f"{mouse}_{session}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        spikes=spikes,
        rate=rates,
        events=np.array(events, float),
        unit_ids=ids,
        prestim=np.array(prestim, np.float32).reshape(len(ids), len(trials)),
        prestim_trial=trials.trial_num.to_numpy(int),
        n_trials=len(trials),
    )
    print(f"{path}: {len(ids)} units, {len(events)} events", flush=True)


def load(path: Path, clean: bool = False) -> dict:
    """Return the used events of one session; firing is divided by the mean rate.

    `clean`: only windows with no flash for >=120 ms after time 0 (flash and empty
    slot alike) and, in-port, with their end before the center exit.
    """
    with np.load(path) as file:
        d = {k: file[k] for k in file.files}
    e = d["events"]
    from_exit = e[:, 5]
    post = (from_exit >= 0) & (from_exit < 160)
    in_port = (from_exit >= -480) & (from_exit < (-120 if clean else -40))
    used = (e[:, 2] >= 4) & (post | in_port)
    if clean:
        used &= e[:, 4] > 100
    trial = np.searchsorted(d["prestim_trial"], e[used, 0].astype(int))
    if not np.array_equal(d["prestim_trial"][trial], e[used, 0].astype(int)):
        raise ValueError(f"{path.name}: an event trial has no baseline")
    flash = e[used, 3] == 1
    return dict(
        ids=[int(u) for u in d["unit_ids"]],
        rate=d["rate"],
        firing=d["spikes"][:, used].astype(np.float32)
        * (1000 / d["rate"])[:, None, None],
        post=post[used].astype(int),
        gap=np.digitize(e[used, 2], [5, 7]),
        flash=flash,
        trial=trial,
        prestim=np.nan_to_num(d["prestim"]),
        n_trials=len(d["prestim_trial"]),
        n_in=int((flash & ~post[used]).sum()),
        n_post=int((flash & post[used]).sum()),
    )


def load_mouse(
    mouse: str, matches: Path, out: Path, clean: bool = False
) -> tuple[dict, pd.DataFrame]:
    """Return the matched sessions with a flash file, and the UnitMatch row of each unit."""
    ids = pd.read_csv(matches / f"{mouse}_ids.csv", dtype={"session": str})
    data = {
        s: load(path, clean)
        for s in sorted(ids.session.unique())
        if (path := out / "sessions" / f"{mouse}_{s}.npz").exists()
    }
    if RECORDED[mouse] not in data:
        raise ValueError(f"{mouse}: the main session is not matched or has no file")
    units = {(s, u) for s, d in data.items() for u in d["ids"]}
    return data, ids[[key in units for key in zip(ids.session, ids.unit_id)]]


def split_or_merge(ids: pd.DataFrame, track: str = "track") -> pd.Series:
    """True for the units of a track that has two units in one session."""
    return ids.groupby(track).session.transform(lambda s: s.duplicated().any())


def weighted_sums(d: dict, copies: np.ndarray) -> tuple:
    """Return the weighted sums (unit, group, ms) and the weights of each group.

    First pair: flash minus pre-stimulus baseline. Second pair: flash minus the mean
    empty slot of the same group and gap class. `copies`: how often each trial is
    in the draw.
    """
    times = copies[d["trial"]]
    group, gap, flash, firing = d["post"], d["gap"], d["flash"], d["firing"]
    n = np.zeros((2, 3))
    np.add.at(n, (group[flash], gap[flash]), times[flash])
    balance = n[1 - group, gap] / np.maximum(n.sum(0)[gap], 1e-12)
    w = np.where(flash, times * balance, 0.0)
    total = np.stack(
        [np.tensordot(firing[:, group == g], w[group == g], (1, 0)) for g in (0, 1)], 1
    )
    weight = np.array([w[group == g].sum() for g in (0, 1)])
    evoked, evoked_weight = np.zeros_like(total), np.zeros(2)
    for c in range(3):
        # a gap class without empty slots in one period is left out of both
        if min(times[(group == g) & (gap == c) & ~flash].sum() for g in (0, 1)) == 0:
            continue
        for g in (0, 1):
            cell = (group == g) & (gap == c)
            on, off = cell & flash, cell & ~flash
            here, n_empty = w[on].sum(), times[off].sum()
            if here == 0:
                continue
            empty = np.tensordot(firing[:, off], times[off], (1, 0)) / n_empty
            evoked[:, g] += np.tensordot(firing[:, on], w[on], (1, 0)) - here * empty
            evoked_weight[g] += here
    base = d["prestim"] @ copies / copies.sum()
    total -= weight[None, :, None] * base[:, None, None]
    return total, weight, evoked, evoked_weight


def measures(trace: np.ndarray, evoked: np.ndarray) -> np.ndarray:
    """Return `MEASURES`, post-exit minus in-port; traces are (group, ms)."""
    flash = trace - trace[:, :40].mean(1, keepdims=True)

    def size(x):
        return np.subtract(*window_peak(x, LAGS_MS + 0.5)[::-1])

    return np.array(
        [
            np.subtract(*evoked_time(trace, 0.25, baseline=0)[::-1]),
            size(trace),
            np.subtract(*evoked_time(evoked, 0.25, baseline=0)[::-1]),
            size(evoked),
            np.subtract(*evoked_time(trace, 0.25)[::-1]),
            size(flash),
        ]
    )


def scenarios(mouse: str, data: dict, ids: pd.DataFrame) -> dict:
    """Return {scenario: [unit]}; a unit is a list of (session, row in the file).

    "A+B": the units of A, each with the flashes of all sessions of its track.
    """
    main = RECORDED[mouse]
    row = {s: {u: i for i, u in enumerate(d["ids"])} for s, d in data.items()}
    clean = ids[~split_or_merge(ids)]
    tracks = {
        t: [(s, row[s][u]) for s, u in zip(g.session, g.unit_id)]
        for t, g in clean.groupby("track")
    }
    in_main = clean[clean.session == main]
    track_of = dict(zip(in_main.unit_id, in_main.track))
    units = data[main]["ids"]
    base = [[(main, row[main][u])] for u in units]
    new = ids[~ids.track.isin(ids.loc[ids.session == main, "track"])]
    new = new.assign(n=new.session.map({s: d["n_post"] for s, d in data.items()}))
    new = new.sort_values("n", ascending=False).drop_duplicates("track")
    single = [[(s, row[s][u])] for s, u in zip(new.session, new.unit_id)]
    pooled = [tracks.get(track_of.get(u), b) for u, b in zip(units, base)]
    return {
        "main": base,
        "A": base + single,
        "B": pooled,
        "A+B": pooled + [tracks.get(t, u) for t, u in zip(new.track, single)],
    }


def precision(mouse: str, matches: Path, out: Path, draws: int) -> list[dict]:
    """Return the value and the bootstrap interval of each scenario and measure."""
    data, ids = load_mouse(mouse, matches, out)
    rng = np.random.default_rng(0)
    all_trials = {s: weighted_sums(d, np.ones(d["n_trials"])) for s, d in data.items()}

    def estimate(units, resample_trials, resample_units):
        sums = all_trials
        if resample_trials:
            sums = {}
            for s in sorted({s for unit in units for s, _ in unit}):
                n = data[s]["n_trials"]
                copies = rng.multinomial(n, np.ones(n) / n).astype(float)
                sums[s] = weighted_sums(data[s], copies)
        pick = np.arange(len(units))
        if resample_units:
            pick = rng.integers(0, len(units), len(units))
        traces = []
        for k in pick:
            total, evoked = (
                sum(sums[s][j][r] for s, r in units[k])
                / sum(sums[s][j + 1] for s, _ in units[k])[:, None]
                for j in (0, 2)
            )
            traces.append((total, evoked))
        return measures(*np.mean(traces, 0))

    rows = []
    found = scenarios(mouse, data, ids)
    added = pd.Series([u[0][0] for u in found["A"][len(found["main"]) :]], dtype=str)
    print(f"{mouse}: units that A adds: {added.value_counts().sort_index().to_dict()}")
    for scenario in ("main", "A", "B"):
        units = found[scenario]
        value = estimate(units, False, False)
        for mode in ("both", "trials", "units"):
            boot = np.array(
                [
                    estimate(units, mode != "units", mode != "trials")
                    for _ in range(draws)
                ]
            )
            for j, measure in enumerate(MEASURES):
                lo, hi = np.nanpercentile(boot[:, j], [2.5, 97.5])
                rows.append(
                    dict(
                        mouse=mouse,
                        scenario=scenario,
                        resampled=mode,
                        measure=measure,
                        windows=WINDOWS,
                        value=value[j],
                        lo=lo,
                        hi=hi,
                        width=hi - lo,
                        sd=np.nanstd(boot[:, j]),
                        undefined=np.isnan(boot[:, j]).mean(),
                        units=len(units),
                        tracked=sum(len(u) > 1 for u in units),
                    )
                )
    print(f"{mouse}: precision done", flush=True)
    return rows


def add_corrected(table: pd.DataFrame) -> pd.DataFrame:
    """Add the rows "corrected", the interval to report (`plotting.crossed_factor`).

    The ends of the "both" interval move toward the value by that factor.
    """
    key = ["mouse", "scenario", "measure"]
    width = table.pivot(index=key, columns="resampled", values="width")
    factor = crossed_factor(width.trials, width.units, width.both).rename("factor")
    rows = table[table.resampled == "both"].join(factor, on=key)
    f = rows.pop("factor")
    for end in ("lo", "hi"):
        rows[end] = rows.value + f * (rows[end] - rows.value)
    rows["width"], rows["sd"] = f * rows.width, f * rows.sd
    return pd.concat([table, rows.assign(resampled="corrected")], ignore_index=True)


def report_mean(table: pd.DataFrame) -> None:
    """Print the intervals, the mean of the mice and the two parts of the SEM."""
    key = ["measure", "scenario", "mouse"]
    print(table.pivot(index=key, columns="resampled", values="width").round(2))
    corrected = table[table.resampled == "corrected"]
    print(corrected.round(3).to_string(index=False))
    for (measure, scenario), g in corrected.groupby(
        ["measure", "scenario"], sort=False
    ):
        if len(g) < 2 or g.value.isna().any():
            print(f"{measure}, {scenario}: undefined in a mouse")
            continue
        sem = g.value.sem()
        within = np.sqrt(np.mean(g.sd**2) / len(g))
        between = np.sqrt(max(sem**2 - within**2, 0))
        print(
            f"{measure}, {scenario}: {g.value.mean():.3f} +/- {sem:.3f} "
            f"({len(g)} mice; within-mouse part {within:.3f}, between {between:.3f})"
        )


def counts(mouse: str, data: dict, ids: pd.DataFrame) -> None:
    """Print the units of A for each match rule, and the sessions and flashes of B."""
    main = RECORDED[mouse]
    for s, d in data.items():
        print(
            f"{mouse} {s}: {len(d['ids'])} units, flashes in-port {d['n_in']}, "
            f"post-exit {d['n_post']}"
        )
    for track in TRACKS:
        clean = ids[~split_or_merge(ids, track)]
        n = int((clean.session == main).sum())
        new = set(clean[track]) - set(clean.loc[clean.session == main, track])
        print(f"  A, {track}: {n} main units, {n + len(new)} different units")
    clean = ids[~split_or_merge(ids)]
    clean = clean[clean.track.isin(clean.loc[clean.session == main, "track"])]
    flashes = clean.assign(
        in_port=clean.session.map({s: d["n_in"] for s, d in data.items()}),
        post_exit=clean.session.map({s: d["n_post"] for s, d in data.items()}),
    )
    tracks = flashes.groupby("track").agg(
        sessions=("session", "size"),
        in_port=("in_port", "sum"),
        post_exit=("post_exit", "sum"),
    )
    table = tracks.groupby("sessions").median()
    table.insert(0, "units", tracks.sessions.value_counts())
    print("  B, median flashes of a main unit by sessions in its track")
    print(table.to_string())


def levels(mouse: str, d: dict) -> None:
    """Print where the firing of the main session lies against the baseline."""
    total, weight, _, _ = weighted_sums(d, np.ones(d["n_trials"]))
    for name, trace in zip(
        ("in-port", "post-exit"), (total / weight[None, :, None]).mean(0), strict=True
    ):
        print(
            f"{mouse} {name}, minus the pre-stimulus baseline: before the flash "
            f"{trace[:40].mean():+.2f}, largest evoked sum to 80 ms "
            f"{np.cumsum(trace[40:120]).max():+.1f}, 25% time "
            f"{evoked_time(trace, 0.25, baseline=0):.1f} ms"
        )


def unit_halves(d: dict) -> dict:
    """Return {unit: features}, each from the odd and from the even flashes."""
    base = d["prestim"].mean(1)[:, None]
    half = {}
    for g in (0, 1):
        events = np.flatnonzero(d["flash"] & (d["post"] == g))
        for h in (0, 1):
            half[g, h] = d["firing"][:, events[h::2]].mean(1) - base
    out = {}
    for i, unit in enumerate(d["ids"]):
        trace = [half[0, h][i].reshape(-1, 10).mean(-1) for h in (0, 1)]
        change, check = [], []
        for h in (0, 1):
            x = [half[g, h][i] for g in (0, 1)]
            change.append(x[1][55:110].mean() - x[0][55:110].mean())
            check.append(change[h] - (x[1][:40].mean() - x[0][:40].mean()))
        out[unit] = dict(trace=trace, change=change, check=check, rate=d["rate"][i])
    return out


def match_checks(mouse: str, data: dict, ids: pd.DataFrame, pairs: pd.DataFrame):
    """Print how alike matched units are, against one session and neighbours."""

    def r(a, b):
        return np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan

    features = {(s, u): f for s, d in data.items() for u, f in unit_halves(d).items()}
    track = dict(zip(zip(ids.session, ids.unit_id), ids.track))
    links = [("same session", key, key) for key in features]
    for _, g in ids[~split_or_merge(ids)].groupby("track"):
        keys = list(zip(g.session, g.unit_id))
        links += [
            ("same track", a, b) for i, a in enumerate(keys) for b in keys[i + 1 :]
        ]
    near = pairs[
        (pairs.session_a != pairs.session_b) & (pairs.distance_um < NEIGHBOUR_UM)
    ]
    for p in near.itertuples():
        a, b = (p.session_a, p.unit_a), (p.session_b, p.unit_b)
        if a in track and b in track and track[a] != track[b]:
            links.append(("neighbours", a, b))
    rows = []
    for kind, a, b in links:
        x, y = features[a], features[b]
        alike = [r(x["trace"][0], y["trace"][1])]
        if a != b:
            alike.append(r(x["trace"][1], y["trace"][0]))
        rows.append(
            dict(
                kind=kind,
                trace=np.nanmean(alike) if np.isfinite(alike).any() else np.nan,
                a=x["change"][0],
                b=y["change"][1],
                check_a=x["check"][0],
                check_b=y["check"][1],
                rate=abs(np.log2(x["rate"] / y["rate"])),
            )
        )
    for kind, g in pd.DataFrame(rows).groupby("kind", sort=False):
        print(
            f"{mouse} {kind}: {len(g)} pairs, trace r {g.trace.median():.2f}, "
            f"change rho {spearmanr(g.a, g.b)[0]:.2f} "
            f"(40 ms before each flash {spearmanr(g.check_a, g.check_b)[0]:.2f}), "
            f"|log2 rate ratio| {g.rate.median():.2f}"
        )


def analyze(matches: Path, out: Path, draws: int) -> None:
    for mouse in RECORDED:
        data, ids = load_mouse(mouse, matches, out)
        pairs = pd.read_csv(
            matches / f"{mouse}_pairs.csv", dtype={"session_a": str, "session_b": str}
        )
        counts(mouse, data, ids)
        levels(mouse, data[RECORDED[mouse]])
        match_checks(mouse, data, ids, pairs)
    job = partial(precision, matches=matches, out=out, draws=draws)
    with Pool(len(RECORDED)) as pool:
        table = pd.DataFrame(sum(pool.map(job, RECORDED), []))
    table = add_corrected(table)
    table.to_csv(out / "precision.csv", index=False)
    report_mean(table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("extract", help="save the flash windows of sessions")
    one.add_argument("mouse")
    one.add_argument("sessions", nargs="+")
    every = commands.add_parser("analyze", help="counts, match checks, intervals")
    every.add_argument("--matches", type=Path, default=MATCH_DIR)
    every.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    if args.command == "extract":
        for session in args.sessions:
            extract(args.mouse, session, args.out)
    else:
        analyze(args.matches, args.out, args.draws)


if __name__ == "__main__":
    main()
