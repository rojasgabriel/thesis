"""More trials or more units: which makes the post-exit flash response more precise?

Comparison: post-exit minus in-port, flash minus empty flash slot, the population
mean of one mouse. How its 95% interval depends on the number of trials (T, given
as post-exit flashes) and of units (U), and what one added session gives.

Units, flashes, weights and alignment: those of `session_pooling` (units of the
main session with >=2 spikes/s, divided by their mean firing rate; nonfirst flashes
after a gap of >=160 ms; in-port from -480 ms and post-exit 0 to 160 ms from the
center exit; the same total weight in each gap class). Baseline: the mean empty slot
of the same session, period and gap class is subtracted, so the pre-stimulus
baseline cancels. Exclusions: "clean" windows have no flash for >=120 ms after
time 0, in flashes and empty slots alike, and end before the exit in-port; "all"
windows are those of `session_pooling`. Sampling unit: trials and units inside
a mouse; the mouse at the group level.

Measures, from raw 1 ms counts, never smoothed:
- 25% time (`peaks.evoked_time`). Draws without a response above noise have no
  time and are left out; their share is printed ("undefined"). The width and P
  of a mouse with many such draws are too good.
- size (`peaks.window_peak`): within 10 ms of the largest 10 ms bin.
- split-half peak height and size: a random half of the trials gives the peak time,
  the other half gives the height of that 10 ms bin (or the size), both ways.
  All copies of a trial stay in one half. Mean of `SPLITS` splits; the variance
  that this number of splits adds is subtracted.

`run` (one mouse) resamples the main session: trials x units at `FRACTIONS` of their
number, trials only, units only, disjoint halves, and without one tenth (the
interval of trials_over_units: a jackknife over the tenths, without the noise of
its own bootstrap draws, `jackknife_se`). It also resamples the main session with real added sessions: A (new units, each unit
once), B (the main units with more trials) and A+B.

`report` fits variance = a/T + b/U + c/(T U). Resampled data keep their own noise,
so resampling both gives a/T + b/U + 3c/(T U) (Owen 2007, "The pigeonhole
bootstrap", Ann. Appl. Stat. 1, 386-411); "corrected" has c once. Tests of the
fit: the disjoint halves (no resampling) and the added sessions; the rival is "the
width does not change". P is the probability that the interval leaves out 0 if the
true effect is the observed one (normal approximation). Group level: the SEM
between mice, the part from noise inside the mice, and the rest. The rest is
the lowest SEM that more data of these mice can give; it is 0 where the
noise alone explains the SEM, and then it cannot be estimated.

Figures (clean windows), one for the 25% time and one for the split-half peak height.
a: width when trials, units or both are resampled; b: the width predicted from the
main session against the width measured with added sessions; c: the predicted
width against the amount of data. Mean of the mice +/- SEM; light markers: mice.
For the 25% time in clean windows, b is no better than the rival (see `report`), so
c holds for more data of the main session, not for added sessions.

Needs the files of `session_pooling extract` and the UnitMatch tables. Writes
results/glm/trials_or_units/<mouse>.pkl and
figures/glm/trials_or_units_time.svg and _height.svg:

    sbatch -p normal -c 1 -t 04:00:00 -J pool_power -a 0-3 --wrap "OMP_NUM_THREADS=1 \\
        uv run python -m thesis.ephys.analyses.glm.trials_or_units run"
    uv run python -m thesis.ephys.analyses.glm.trials_or_units report
"""

import argparse
import os
import pickle
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.stats import chi2, norm

from thesis.behavior.trials import RECORDED
from thesis.ephys.analyses import session_pooling
from thesis.ephys.analyses.glm.mouse_power import REPS, p_values
from thesis.ephys.analyses.glm.peaks import PEAK_MS, evoked_time, window_peak
from thesis.plotting import (
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_marker,
    save_figure,
)

OUT = Path("results/glm/trials_or_units")
DRAWS = 2000  # 4x for each jackknife run, half for A, a quarter for B and A+B
BATCH = 50
SPLITS = 8
FRACTIONS = (0.5, 0.75, 1, 1.5, 2)
MS = session_pooling.LAGS_MS + 0.5
BINS = np.arange(-35, 120, 10)  # centers of the 10 ms bins
WINDOWS = ("all", "clean")
MEASURES = ("25% time", "size", "peak height, split half", "size, split half")
KINDS = ("A", "B", "A+B")
Z = norm.ppf(0.975)
TRIALS, UNITS = "#0E7C7B", "#8C510A"
SIZES = ("font.size", "axes.labelsize", "xtick.labelsize", "ytick.labelsize")


# ---- resampling -------------------------------------------------------------


def periods(d: dict) -> list[dict]:
    """Split the events of a session (`session_pooling.load`) by period."""
    out = []
    for g in (0, 1):
        i = d["post"] == g
        out.append(
            dict(
                firing=d["firing"][:, i].astype(np.float32).reshape(len(d["ids"]), -1),
                trial=d["trial"][i],
                flash=d["flash"][i],
                cell=np.eye(3)[d["gap"][i]],
            )
        )
    return out


def coefficients(parts: list[dict], copies: np.ndarray) -> list[tuple]:
    """Return for each period the event weights (draw, event) and their sum.

    The weights give flash minus mean empty slot, balanced over the gap classes as
    in `session_pooling.weighted_sums`. `copies` (draw, trial).
    """
    times = [copies[:, p["trial"]] for p in parts]
    n = [(t * p["flash"]) @ p["cell"] for t, p in zip(times, parts)]
    empty = [(t * ~p["flash"]) @ p["cell"] for t, p in zip(times, parts)]
    # a gap class without empty slots in one period is left out of both
    here = np.where((empty[0] > 0) & (empty[1] > 0), 1.0, 0.0)
    here *= n[0] * n[1] / np.maximum(n[0] + n[1], 1e-12)
    out = []
    for k, (t, p) in enumerate(zip(times, parts)):
        on = (here / np.maximum(n[k], 1e-12)) @ p["cell"].T
        off = (here / np.maximum(empty[k], 1e-12)) @ p["cell"].T
        out.append((np.where(p["flash"], t * on, -t * off), here.sum(1)))
    return out


def traces(data: dict, units: list, versions: list[dict], pick: np.ndarray):
    """Return the population trace (version, draw, period, ms).

    units: list of [(session, row)]; pick (draw, unit): how often a unit is drawn;
    versions: {session: copies of each trial (draw, trial)}. A unit in more sessions
    is the weighted mean over them. If no unit is, the slow sum over units is the
    same for every version.
    """
    sessions = sorted({s for u in units for s, _ in u})
    draws = len(pick)
    member = {
        s: np.array([(k, r) for k, u in enumerate(units) for t, r in u if t == s])
        for s in sessions
    }
    coef = [{s: coefficients(data[s], c[s]) for s in sessions} for c in versions]
    share = pick / pick.sum(1, keepdims=True)
    out = np.zeros((len(versions), draws, 2, len(MS)))
    single = all(len(u) == 1 for u in units)

    def unit_sum(s, g, q):
        firing = data[s][g]["firing"]
        weight = np.zeros((draws, len(firing)), np.float32)
        weight[:, member[s][:, 1]] = q[:, member[s][:, 0]]
        return (weight @ firing).reshape(draws, -1, len(MS))

    def event_sum(w, y):
        return np.einsum("de,det->dt", w.astype(np.float32), y)

    for g in (0, 1):
        shared = {s: unit_sum(s, g, share) for s in sessions} if single else None
        for v, c in enumerate(coef):
            with np.errstate(divide="ignore", invalid="ignore"):
                if single:
                    for s in sessions:
                        w, total = c[s][g]
                        out[v, :, g] += event_sum(w / total[:, None], shared[s])
                    continue
                total = np.zeros(pick.shape)
                for s in sessions:
                    total[:, member[s][:, 0]] += c[s][g][1][:, None]
                q = np.where(pick > 0, share / total, 0.0)
            for s in sessions:
                out[v, :, g] += event_sum(c[s][g][0], unit_sum(s, g, q))
    out[~np.isfinite(out).all((-1, -2))] = np.nan
    return out


def peak_bin(trace: np.ndarray, latency_from: np.ndarray) -> np.ndarray:
    """Return the 10 ms bin of `trace` where `latency_from` has its largest bin."""
    on = (BINS > PEAK_MS[0]) & (BINS < PEAK_MS[1])
    bins, source = (
        x.reshape(*x.shape[:-1], -1, 10).mean(-1)[..., on]
        for x in (trace, latency_from)
    )
    return np.take_along_axis(bins, source.argmax(-1)[..., None], -1)[..., 0]


def measure(data, units, copies: dict, pick, rng, splits: int = SPLITS) -> np.ndarray:
    """Return (draw, `MEASURES` + the split variance of the last two)."""
    versions = [copies]
    for _ in range(splits):
        half = {
            s: rng.random(c.shape).argsort(1).argsort(1) < c.shape[1] // 2
            for s, c in copies.items()
        }
        versions += [{s: c * half[s] for s, c in copies.items()}]
        versions += [{s: c * ~half[s] for s, c in copies.items()}]
    y = traces(data, units, versions, pick)
    a, b = y[1::2], y[2::2]

    def change(x):
        return x[..., 1] - x[..., 0]

    split = np.stack(
        [
            change(f(a, latency_from=b) + f(b, latency_from=a)) / 2
            for f in (peak_bin, lambda x, **k: window_peak(x, MS, **k))
        ],
        -1,
    )
    split[np.isnan(a).any((-1, -2)) | np.isnan(b).any((-1, -2))] = np.nan
    n = np.isfinite(split[..., :1]).sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(split, 0) / n
        extra = np.nansum((split - mean) ** 2, 0) / (n - 1) / n
    time = evoked_time(y[0], 0.25, baseline=0)
    return np.column_stack([change(time), change(window_peak(y[0], MS)), mean, extra])


def draw(
    rng,
    data: dict,
    units: list,
    draws: int,
    f: float = 1,
    g: float = 1,
    trials: bool = True,
    cells: bool = True,
    keep: np.ndarray | None = None,
    splits: int = SPLITS,
) -> np.ndarray:
    """Resample f x the trials of each session and g x the units; `keep`: trials."""
    sessions = sorted({s for u in units for s, _ in u})
    n_units, out = len(units), []
    for start in range(0, draws, BATCH):
        size = min(BATCH, draws - start)
        copies = {}
        for s in sessions:
            p = np.ones(data[s][0]["n_trials"]) if keep is None else keep.astype(float)
            copies[s] = (
                rng.multinomial(round(f * p.sum()), p / p.sum(), size).astype(float)
                if trials
                else np.tile(p, (size, 1))
            )
        pick = (
            rng.multinomial(round(g * n_units), np.ones(n_units) / n_units, size)
            if cells
            else np.ones((size, n_units))
        ).astype(float)
        out.append(measure(data, units, copies, pick, rng, splits))
    return np.concatenate(out)


def halves(rng, data, units, draws, split_trials, split_units) -> np.ndarray:
    """Return the difference of two disjoint halves of the trials and/or the units."""
    s = units[0][0][0]
    out = []

    def two(n, size, split):
        if not split:
            return [np.ones((size, n))] * 2
        order = rng.random((size, n)).argsort(1).argsort(1)
        # an odd one out is in neither half
        return [
            (order < n // 2) * 1.0,
            ((order >= n // 2) & (order < n // 2 * 2)) * 1.0,
        ]

    for start in range(0, draws, BATCH):
        size = min(BATCH, draws - start)
        t = two(data[s][0]["n_trials"], size, split_trials)
        u = two(len(units), size, split_units)
        one, other = (
            measure(data, units, {s: t[i]}, u[i], rng, SPLITS) for i in (0, 1)
        )
        out.append(
            np.column_stack([one[:, :4] - other[:, :4], one[:, 4:] + other[:, 4:]])
        )
    return np.concatenate(out)


def session_shares(data: dict, units: list) -> tuple[np.ndarray, list[str]]:
    """Return the share of each session in each unit (unit, session), and the sessions."""
    sessions = sorted({s for u in units for s, _ in u})
    total = {
        s: np.mean([c[1][0] for c in coefficients(data[s], np.ones((1, data[s][0]["n_trials"])))])
        for s in sessions
    }  # fmt: skip
    w = np.zeros((len(units), len(sessions)))
    for k, unit in enumerate(units):
        for s, _ in unit:
            w[k, sessions.index(s)] = total[s]
    return w / w.sum(1, keepdims=True), sessions


def run(mouse: str, pooled: Path, matches: Path, draws: int) -> None:
    home, result = RECORDED[mouse], {}
    for windows in WINDOWS:
        rng = np.random.default_rng(int(mouse[3:]))
        sessions, ids = session_pooling.load_mouse(
            mouse, matches, pooled, clean=windows == "clean"
        )
        data = {s: periods(d) for s, d in sessions.items()}
        for s, parts in data.items():
            parts[0]["n_trials"] = sessions[s]["n_trials"]
        base = session_pooling.scenarios(mouse, sessions, ids)["main"]
        n_trials = sessions[home]["n_trials"]

        def value(units):
            return draw(rng, data, units, 1, trials=False, cells=False, splits=200)[0]

        r = dict(T=sessions[home]["n_post"], U=len(base), value=value(base))
        r["grid"] = {
            (f, g): draw(rng, data, base, draws, f, g)
            for f, g in product(FRACTIONS, FRACTIONS)
        }
        r["only"] = dict(
            trials=draw(rng, data, base, draws, cells=False),
            units=draw(rng, data, base, draws, trials=False),
        )
        r["halves"] = {
            key: halves(rng, data, base, draws, *key)
            for key in ((1, 0), (0, 1), (1, 1))
        }
        fold_t = rng.permutation(n_trials) % 10
        fold_u = rng.permutation(len(base)) % 10
        r["jack"] = []
        for source, j in product(("trials", "units"), range(10)):
            keep, units = np.ones(n_trials, bool), base
            if source == "trials":
                keep = fold_t != j
            else:
                units = [u for u, k in zip(base, fold_u) if k != j]
            pair = [
                draw(rng, data, units, 4 * draws, trials=a, cells=not a, keep=keep)
                for a in (True, False)
            ]
            r["jack"].append((source, j, *pair))
        others = sorted(set(data) - {home}, key=lambda s: -sessions[s]["n_post"])
        added = [("one", [s]) for s in others]
        added += [("first", others[:i]) for i in range(2, len(others) + 1)]
        r["real"] = []
        for key, add in added:
            some = {s: sessions[s] for s in (home, *add)}
            found = session_pooling.scenarios(mouse, some, ids[ids.session.isin(some)])
            for kind in KINDS:
                units = found[kind]
                w, used = session_shares(data, units)
                r["real"].append(
                    dict(
                        key=key,
                        sessions=add,
                        kind=kind,
                        w=w,
                        T=np.array([sessions[s]["n_post"] for s in used]),
                        value=value(units),
                        draws=draw(
                            rng, data, units, draws // (2 if kind == "A" else 4)
                        ),
                    )
                )
        result[windows] = r
        print(mouse, windows, "done", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{mouse}.pkl").write_bytes(pickle.dumps(result))


# ---- noise model --------------------------------------------------------------


def variance(d: np.ndarray, j: int) -> float:
    """Return (95% width / 3.92)^2 of measure j, without the noise of the splits."""
    x = d[np.isfinite(d[:, j]), j]
    v = (np.subtract(*np.percentile(x, [97.5, 2.5])) / (2 * Z)) ** 2
    return v - (np.nanmean(d[:, j + 2]) if j >= 2 else 0)


def width(v):
    return 2 * Z * np.sqrt(v)


def design(f, g, copies=1):
    """Return the factors of (a/T, b/U, c/(T U)) at f x the trials and g x the units."""
    return np.array([1 / f, 1 / g, 1 / (f * g)]) + (
        [0, 0, 1 / f + 1 / g] if copies == 3 else [0, 0, 0]
    )


def fit(r: dict, j: int) -> tuple[np.ndarray, float]:
    """Return a/T, b/U, c/(T U) of the main session (all >= 0) and R2 (log variance).

    Relative least squares on the grid up to 100% and the two one-source runs.
    """
    x = [design(f, g, 3) for f, g in r["grid"] if max(f, g) <= 1]
    y = [variance(d, j) for (f, g), d in r["grid"].items() if max(f, g) <= 1]
    x += [[1, 0, 1], [0, 1, 1]] * 2  # counted twice: they tell a from b
    y += [variance(r["only"][k], j) for k in ("trials", "units")] * 2
    x, y = np.array(x, float), np.array(y)
    p, _ = nnls(x / y[:, None], np.ones(len(y)))
    log = np.log(y)
    return p, 1 - ((log - np.log(x @ p)) ** 2).sum() / ((log - log.mean()) ** 2).sum()


def added_variance(p, r, x, copies: int) -> float:
    """Return the variance that the main session predicts for an added-session set."""
    w, t, n = x["w"], x["T"], len(x["w"])
    return (
        p[0] * r["T"] * (w.mean(0) ** 2 / t).sum()
        + p[1] * r["U"] / n
        + copies * p[2] * r["T"] * r["U"] * (w**2 / t).sum() / n**2
    )


def power(effect: float, v: float) -> float:
    return norm.cdf(abs(effect) / np.sqrt(v) - Z)


def jackknife_se(r: dict, j: int) -> tuple[float, float]:
    """Return the SE of log(trials-only / units-only variance), leaving out tenths.

    Each tenth has its own bootstrap draws. Their noise (variance s2 in each log
    ratio) adds (n - 1)^2 / n x s2 to the jackknife variance; s2 is (h1 - h2)^2 / 4,
    from the two halves of the draws, and is taken off. Also returns the share of
    the jackknife variance that was this noise.
    """
    total = noise = 0
    for source in ("trials", "units"):
        q, s2 = [], []
        for k, _, a, b in r["jack"]:
            if k != source:
                continue
            q.append(np.log(variance(a, j) / variance(b, j)))
            h = [np.log(variance(a[i::2], j) / variance(b[i::2], j)) for i in (0, 1)]
            s2.append((h[0] - h[1]) ** 2 / 4)
        n = len(q)
        total += (n - 1) / n * ((q - np.mean(q)) ** 2).sum()
        noise += (n - 1) ** 2 / n * np.mean(s2)
    return np.sqrt(max(total - noise, 0)), noise / total


def tables(runs: dict, j: int) -> dict[str, pd.DataFrame]:
    """Return the tables of one measure; `runs` is {mouse: run}."""
    noise, split, real, decision = [], [], [], []
    for mouse, r in runs.items():
        p, r2 = fit(r, j)
        effect, full = r["value"][j], r["grid"][1, 1]
        only = {k: variance(d, j) for k, d in r["only"].items()}
        ratio, (se, mc) = only["trials"] / only["units"], jackknife_se(r, j)
        noise.append(
            dict(mouse=mouse, T=r["T"], U=r["U"], value=effect)
            | dict(a=p[0], b=p[1], c=p[2], R2=r2)
            | dict(undefined=np.isnan(full[:, j]).mean())
            | dict(both=width(variance(full, j)), corrected=width(p.sum()))
            | {k: width(v) for k, v in only.items()}
            | dict(trials_over_units=ratio)
            | dict(lo=ratio * np.exp(-Z * se), hi=ratio * np.exp(Z * se))
            | dict(jackknife_noise=mc)
        )
        predicted = {
            (1, 0): 2 * (p[0] + p[2]),
            (0, 1): 2 * (p[1] + p[2]),
            (1, 1): p @ design(0.5, 0.5),
        }
        for key, d in r["halves"].items():
            split.append(
                dict(mouse=mouse, trials=key[0], units=key[1])
                | dict(measured=np.sqrt(variance(d, j) / 2))
                | dict(predicted=np.sqrt(predicted[key]))
            )
        for x in r["real"]:
            real.append(
                dict(mouse=mouse, kind=x["kind"], added=len(x["sessions"]))
                | dict(set=x["key"], U=len(x["w"]), T=x["T"].sum(), value=x["value"][j])
                | dict(undefined=np.isnan(x["draws"][:, j]).mean())
                | dict(measured=width(variance(x["draws"], j)))
                | dict(predicted=width(added_variance(p, r, x, 3)))
                | dict(corrected=width(added_variance(p, r, x, 1)))
            )
        cases = {"now": p.sum(), "2T": p @ design(2, 1), "2U": p @ design(1, 2)}
        cases |= {"2T 2U": p @ design(2, 2), "4T": p @ design(4, 1)}
        cases |= {"4U": p @ design(1, 4)}
        for kind in KINDS:  # the mean over the sessions that we have
            cases["+1 " + kind] = np.mean(
                [
                    added_variance(p, r, x, 1)
                    for x in r["real"]
                    if x["key"] == "one" and x["kind"] == kind
                ]
            )
        row = dict(mouse=mouse, effect=effect)
        for name, v in cases.items():
            row |= {name: width(v), f"P {name}": power(effect, v)}
        decision.append(row)
    names = ("noise", "halves", "real", "decision")
    return dict(zip(names, map(pd.DataFrame, (noise, split, real, decision))))


def group_level(runs: dict, j: int) -> dict:
    """Split the SEM between mice into the noise inside the mice and the rest."""
    fits = np.array([fit(r, j)[0] for r in runs.values()])
    values = np.array([r["value"][j] for r in runs.values()])
    n = len(values)
    sem = values.std(ddof=1) / np.sqrt(n)
    rest = max(sem**2 - fits.sum(1).mean() / n, 0)

    def sem_at(f, g):
        return np.sqrt(rest + (fits @ design(f, g)).mean() / n)

    rng = np.random.default_rng(1)
    noise, spread = rng.standard_normal((2, REPS, n))
    means = values.mean() + np.sqrt(rest * n) * spread + np.sqrt(fits.sum(1)) * noise
    return {
        "mean": values.mean(),
        "SEM": sem,
        "SEM low": sem * np.sqrt((n - 1) / chi2.ppf(0.975, n - 1)),
        "SEM high": sem * np.sqrt((n - 1) / chi2.ppf(0.025, n - 1)),
        "within": np.sqrt(fits.sum(1).mean() / n),
        "between (0 = cannot be estimated)": np.sqrt(rest),
        "SEM 2T": sem_at(2, 1),
        "SEM 2U": sem_at(1, 2),
        "P(t-test over mice < 0.05)": (p_values(means) < 0.05).mean(),
    }


def report() -> None:
    runs = {m: pickle.loads((OUT / f"{m}.pkl").read_bytes()) for m in sorted(RECORDED)}
    pd.set_option("display.width", 250)
    found = {}
    for windows, (j, name) in product(WINDOWS, enumerate(MEASURES)):
        here = {m: r[windows] for m, r in runs.items()}
        t = found[windows, j] = tables(here, j)
        print(f"\n######## {name}, {windows} windows")
        print(t["noise"].round(3).to_string(index=False))
        ratio = t["halves"].predicted / t["halves"].measured
        print(t["halves"].round(3).to_string(index=False))
        print(f"halves, predicted / measured SD: median {ratio.median():.2f}")
        real = t["real"]
        every = real[real.added == real.groupby("mouse").added.transform("max")]
        print("all sessions added\n" + every.round(2).to_string(index=False))
        ratio = real.predicted / real.measured
        now = real.mouse.map(t["noise"].set_index("mouse").both)
        print(
            f"added sessions, predicted / measured width: median {ratio.median():.2f} "
            f"[{ratio.min():.2f}, {ratio.max():.2f}], within 20%: "
            f"{((ratio - 1).abs() < 0.2).sum()} of {len(ratio)}; mean |log error| "
            f"{np.log(ratio).abs().mean():.3f}, if the width does not change "
            f"{np.log(now / real.measured).abs().mean():.3f}"
        )
        print(t["decision"].round(2).to_string(index=False))
        print({k: round(float(v), 3) for k, v in group_level(here, j).items()})
        for kind, g in every.groupby("kind"):
            within = np.sqrt(((g.corrected / 2 / Z) ** 2).mean() / len(g))
            print(
                f"  {kind}, all sessions: {g.value.mean():.2f} +/- {g.value.sem():.2f}"
                f" (within {within:.2f})"
            )
    print(*plot({m: r["clean"] for m, r in runs.items()}, found))


# ---- figure -------------------------------------------------------------------


def plot(runs: dict, found: dict) -> list[Path]:
    sources = {"trials": TRIALS, "units": UNITS, "both": OBSERVED_COLOR}
    amounts = np.geomspace(1, 4, 25)
    height_unit = "\n(÷ mean firing rate)"
    figures = {
        "_time": (0, "25% time", " (ms)"),
        "_height": (2, "split-half peak height", height_unit),
    }
    paths = []
    with plt.rc_context(SLIDE_STYLE | dict(zip(SIZES, (17, 17, 15, 15)))):
        for suffix, (j, name, unit) in figures.items():
            fig, (a, b, c) = plt.subplots(
                1, 3, figsize=(17, 5.8), width_ratios=(1, 1.35, 1)
            )
            fig.subplots_adjust(wspace=0.55)
            t = found["clean", j]
            for x, (source, color) in enumerate(sources.items()):
                v = t["noise"][source].to_numpy()
                for k, (mouse, w) in enumerate(zip(runs, v)):
                    a.plot(x - 0.27 + 0.06 * k, w, mouse_marker(mouse), color=color,
                           alpha=0.35, ms=8, mew=0)  # fmt: skip
                sem = v.std(ddof=1) / np.sqrt(len(v))
                a.errorbar(x + 0.14, v.mean(), sem, fmt="o", color=color, ms=9, lw=2.2)
                a.text(x, -0.07, source, color=color, ha="center", va="top",
                       transform=a.get_xaxis_transform())  # fmt: skip
            a.set(xticks=[], xlim=(-0.5, 2.5), ylim=(0, None))
            a.set_xlabel("what is resampled", labelpad=42)
            a.set_ylabel(f"{name},\n95% interval width{unit}")

            real = t["real"]
            for kind, color in zip(KINDS, (UNITS, TRIALS, OBSERVED_COLOR)):
                for mouse, g in real[real.kind == kind].groupby("mouse"):
                    b.plot(g.predicted, g.measured, mouse_marker(mouse), color=color,
                           alpha=0.5, ms=7, mew=0)  # fmt: skip
            both = real[["predicted", "measured"]]
            limits = (both.min().min() * 0.85, both.max().max() * 1.15)
            b.plot(limits, limits, color=REFERENCE_COLOR, lw=1.2, ls="--", zorder=0)
            b.set(xscale="log", yscale="log", xlim=limits, ylim=limits, box_aspect=1)
            ticks = [v for v in (0.5, 1, 2, 5, 10, 20, 40) if limits[0] < v < limits[1]]
            for axis in (b.xaxis, b.yaxis):
                axis.set_ticks(ticks, [f"{v:g}" for v in ticks])
            b.minorticks_off()
            b.set_xlabel("predicted from the main session" + unit)
            b.set_ylabel("measured with\nadded sessions" + unit.replace("\n", " "))

            ends = []
            for source, color in sources.items():
                y = np.array(
                    [
                        [
                            p @ design(n if source != "units" else 1, n if source != "trials" else 1)
                            for n in amounts
                        ]
                        / p.sum()
                        for p in (fit(r, j)[0] for r in runs.values())
                    ]
                )  # fmt: skip
                y = np.sqrt(y)
                mean, sem = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
                c.fill_between(
                    amounts, mean - sem, mean + sem, color=color, alpha=0.18, lw=0
                )
                c.plot(amounts, mean, color=color, lw=2.4)
                for mouse, v in zip(runs, y):
                    c.plot(amounts[[12, 24]], v[[12, 24]], mouse_marker(mouse), color=color,
                           alpha=0.3, ms=7, mew=0)  # fmt: skip
                ends.append((mean[-1], source, color))
            at = -1.0
            for y, source, color in sorted(ends):
                at = max(y, at + 0.08)
                c.text(4.2, at, f"{source} × n", color=color, va="center")
            c.set(xscale="log", xlim=(1, 4.15), ylim=(0, 1.05))
            c.set_xticks([1, 2, 4], ["1", "2", "4"])
            c.minorticks_off()
            c.set_xlabel("amount of data, n (1 = main session)")
            c.set_ylabel("predicted interval width\n(÷ main session)")
            label_panels((a, b, c), x=-0.28, y=1.03, size=20)
            paths.append(save_figure(fig, OUT.with_name(OUT.name + suffix)))
    return paths


def demo() -> None:
    """Both ways to sum agree; without a peak the split-half height is about 0."""
    rng = np.random.default_rng(0)
    n, units, draws = 40, 7, 5
    trial = np.repeat(np.arange(n), 4)
    flash = np.tile([True, False], 2 * n)

    def session():
        return [
            dict(
                firing=rng.normal(size=(units, len(trial) * len(MS))).astype(
                    np.float32
                ),
                trial=trial,
                flash=flash,
                cell=np.eye(3)[rng.integers(0, 3, len(trial))],
            )
            for _ in (0, 1)
        ]

    data = {"a": session(), "b": session()}
    copies = {s: rng.multinomial(n, np.ones(n) / n, draws) * 1.0 for s in data}
    singles = [[(s, i)] for s in data for i in range(units - 1)]
    pick = rng.multinomial(len(singles), np.ones(len(singles)) / len(singles), draws)
    one = traces(data, singles, [copies], pick)
    # a pooled unit that is never drawn forces the other way to sum
    singles += [[("a", units - 1), ("b", units - 1)]]
    other = traces(data, singles, [copies], np.column_stack([pick, np.zeros(draws)]))
    assert np.allclose(one, other, atol=1e-4)
    a, b = rng.normal(size=(2, 4000, len(MS)))
    assert abs(peak_bin(b, a).mean()) < 0.03 < 0.3 < peak_bin(a, a).mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run", help="resample one mouse")
    one.add_argument("mouse", nargs="?", help="default: the Slurm array index")
    one.add_argument("--pooled", type=Path, default=session_pooling.OUT_DIR)
    one.add_argument("--matches", type=Path, default=session_pooling.MATCH_DIR)
    one.add_argument("--draws", type=int, default=DRAWS)
    commands.add_parser("report", help="fit the noise model, print, draw the figure")
    args = parser.parse_args()
    demo()
    if args.command == "run":
        index = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        mouse = args.mouse or sorted(RECORDED)[index]
        run(mouse, args.pooled, args.matches, args.draws)
    else:
        report()


if __name__ == "__main__":
    main()
