"""Compare the IFI scales of `ifi_scale` with the observed flash responses.

Comparison: held-out traces of the model, the fixed shapes (saturating,
linear) and the fitted scale of one step (`free`, `lags` or `depression`),
against the observed traces, after short and long IFIs. Units: those of the
fits with a mean firing rate of at least 2 spikes/s (the units of the email
figure). Baseline: each series minus its own mean from -40 to 0 ms before the
first flash of the trial (pre-stimulus baseline). Traces in 10 ms bins
(÷ the unit's mean firing rate). Windows: in-port 20-50 ms, post-exit 10-40 ms
(the 10 ms bins around the observed peak at IFI >= 280 ms), and the late
window 50-100 ms. Prior-IFI effect: at a last IFI of 80, 120 or 160 ms, the
response after a long IFI before it (>= 120 ms) minus after a short one
(40 ms), averaged over the last IFIs of the unit. Scale curves: the mean scale
of each IFI bin, mean of the folds, set to 0 at 40 ms and 1 at >= 280 ms (the
scale is defined only up to an offset and a size, which the kernels take),
so every mouse uses the same normalization. Held-out bits/spike: the summed
log likelihood minus that of the model, ÷ spikes ÷ ln 2, for each unit.
Sampling unit: the mouse (units averaged in each mouse; mean of the 4 mouse
means ± SEM between mice).

    uv run python -m thesis.ephys.analyses.glm.ifi_scale_report {free,lags,depression,profile} FITS_DIR OUT_DIR
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from thesis.behavior.trials import SESSIONS
from thesis.plotting import FIGURE_STYLE, MODEL_COLOR, MOUSE_MARKERS, OBSERVED_COLOR

CENTERS = np.arange(-35, 120, 10)
SLOTS = (1.0, 2.0, 3.0, 4.0, 5.0, 7.0)  # IFI groups of the traces
LABELS = ("40", "80", "120", "160", "200-\n240", "≥280")
WINDOWS = {"in-port": (20, 50), "post-exit": (10, 40), "late": (50, 100)}
PERIODS = ("in-port", "post-exit")
COLORS = {
    "observed": OBSERVED_COLOR,
    "model": MODEL_COLOR,
    "saturating": "0.55",
    "linear": "#0072B2",
    "free": "#D55E00",
    "lags": "#009E73",
    "depression": "#CC79A7",
}
NAMES = {
    "observed": "observed",
    "model": "model",
    "saturating": "model + flash response scaled\nby 1 − exp(−IFI / 120 ms)",
    "linear": "model + flash response scaled\nby min(IFI, 300 ms) / 300 ms",
    "free": "model + flash response scaled\nby a free value for each IFI",
    "lags": "model + flash response scaled\nby the earlier flashes (lags)",
    "depression": "model + flash response scaled\nby a depleted resource",
}
SHAPES = {
    "free": ("model", "linear", "free"),
    "lags": ("model", "linear", "lags"),
    "depression": ("model", "linear", "depression"),
}


def window(trace, bounds):
    return trace[..., (CENTERS > bounds[0]) & (CENTERS < bounds[1])].mean(-1)


def load(step: str, fits: Path) -> dict:
    """Return, for each mouse, the traces (unit, series, key) and the scores."""
    out = {}
    for name in SESSIONS:
        base = pickle.loads((fits / f"{name}_free.pkl").read_bytes())
        run = (
            base
            if step == "free"
            else pickle.loads((fits / f"{name}_{step}.pkl").read_bytes())
        )
        if run["unit_ids"] != base["unit_ids"]:
            raise ValueError(f"{name}: units differ between the fits.")
        shapes = {
            "model": base["model"],
            "linear": base["linear"],
            "saturating": base["saturating"],
        }
        shapes[step] = run[step]
        keep = [
            i for i, r in enumerate(base["model"]) if r["rate_hz"] and r["rate_hz"] >= 2
        ]
        keys = list(base["model"][keep[0]]["traces"])
        traces = {"observed": [], **{s: [] for s in shapes}}
        for i in keep:
            first = {s: shapes[s][i]["traces"][False, np.inf] for s in shapes}
            obs = base["model"][i]["traces"]
            traces["observed"].append(
                {k: obs[k][:, 0] - first["model"][:4, 0].mean() for k in keys}
            )
            for s in shapes:
                tr = shapes[s][i]["traces"]
                traces[s].append(
                    {k: tr[k][:, 1] - first[s][:4, 1].mean() for k in keys}
                )
        bits = {}
        for s in shapes:
            values = []
            for i in keep:
                ll = sum(t["loglik"] for t in shapes[s][i]["test"].values())
                ll0 = sum(t["loglik"] for t in shapes["model"][i]["test"].values())
                spikes = sum(t["spikes"] for t in shapes[s][i]["test"].values())
                values.append((ll - ll0) / spikes / np.log(2))
            bits[s] = np.array(values)
        curves = run[f"{step}_curve"]
        scale = np.mean([[curves[f][p]["scale"] for p in PERIODS] for f in curves], 0)
        fixed = {
            s: np.array([base[f"{s}_curve"][p]["scale"] for p in PERIODS])
            for s in ("saturating", "linear")
        }
        counts = np.array([base["saturating_curve"][p]["flashes"] for p in PERIODS])
        out[name[:6]] = dict(
            traces=traces, keys=keys, bits=bits, curve=scale, fixed=fixed, counts=counts,
            units=len(keep), run=run,
        )  # fmt: skip
    return out


def unit_matrix(per_unit: list, key) -> np.ndarray:
    return np.array([u[key] for u in per_unit])


def mouse_values(data, series, key, bounds) -> np.ndarray:
    """The mean over the units of each mouse of a window value (mouse,)."""
    return np.array(
        [
            window(unit_matrix(d["traces"][series], key), bounds).mean()
            if key in d["keys"]
            else np.nan
            for d in data.values()
        ]
    )


def prior_effect(d, series, after, bounds) -> float:
    """Long minus short previous IFI at the same last IFI, mean over units."""
    values = []
    for slot in (2.0, 3.0, 4.0):
        if (after, slot, "long") in d["keys"] and (after, slot, "short") in d["keys"]:
            long = window(
                unit_matrix(d["traces"][series], (after, slot, "long")), bounds
            )
            short = window(
                unit_matrix(d["traces"][series], (after, slot, "short")), bounds
            )
            values.append(long - short)
    return float(np.mean(values, 0).mean()) if values else np.nan


def normalize(curve):
    curve = np.asarray(curve, dtype=float)
    return (curve - curve[..., :1]) / (curve[..., -1:] - curve[..., :1])


def mean_sem(x):
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)), float(
        np.nanstd(x, ddof=1) / np.sqrt(np.isfinite(x).sum())
    )


def summary(step, data) -> dict:
    series = ("observed", *SHAPES[step], "saturating")
    out = {"units": {m: d["units"] for m, d in data.items()}, "growth": {}, "prior": {}}
    for p, period in enumerate(PERIODS):
        for name, bounds in ((period, WINDOWS[period]), ("late", WINDOWS["late"])):
            for s in series:
                change = mouse_values(data, s, (bool(p), 7.0), bounds) - mouse_values(
                    data, s, (bool(p), 2.0), bounds
                )
                prior = [prior_effect(d, s, bool(p), bounds) for d in data.values()]
                label = f"{period} {name if name == 'late' else 'shared'}"
                out["growth"].setdefault(label, {})[s] = (
                    *mean_sem(change),
                    change.round(3).tolist(),
                )
                out["prior"].setdefault(label, {})[s] = (
                    *mean_sem(prior),
                    np.round(prior, 3).tolist(),
                )
    out["bits_per_spike_vs_model"] = {
        s: mean_sem([d["bits"][s].mean() for d in data.values()])
        for s in data[next(iter(data))]["bits"]
    }
    out["curve"] = {
        m: {
            p: normalize(d["curve"][j]).round(3).tolist() for j, p in enumerate(PERIODS)
        }
        for m, d in data.items()
    }
    out["flashes"] = {
        m: {p: d["counts"][j].tolist() for j, p in enumerate(PERIODS)}
        for m, d in data.items()
    }
    if step == "depression":
        out["depression_best"] = {
            m: {str(f): list(v) for f, v in d["run"]["depression_best"].items()}
            for m, d in data.items()
        }
    return out


def figure(step, data, output: Path) -> None:
    series = ("observed", *SHAPES[step])
    style = {**FIGURE_STYLE, "font.size": 13, "axes.labelsize": 13}
    with plt.rc_context(style):
        fig, grid = plt.subplots(2, 5, figsize=(19, 8.4), width_ratios=(1, 1, 1, 1, 1))
        fig.subplots_adjust(
            left=0.06, right=0.99, bottom=0.12, top=0.9, wspace=0.32, hspace=0.5
        )
        for p, period in enumerate(PERIODS):
            row = grid[p]
            for axis, slot in zip(row[:2], (2.0, 7.0), strict=True):
                for name, bounds in (
                    (period, WINDOWS[period]),
                    ("late", WINDOWS["late"]),
                ):
                    axis.axvspan(
                        *bounds,
                        color="0.9" if name != "late" else "0.95",
                        lw=0,
                        zorder=0,
                    )
                axis.axhline(0, color="0.5", lw=0.8)
                axis.axvline(0, color="0.65", lw=0.8, ls="--")
                for s in series:
                    y = np.stack(
                        [
                            unit_matrix(d["traces"][s], (bool(p), slot)).mean(0)
                            for d in data.values()
                        ]
                    )
                    m, e = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
                    look = dict(ls=(0, (3, 1.6))) if s == "model" else {}
                    axis.plot(CENTERS, m, color=COLORS[s], lw=2, **look)
                    if s == "observed":
                        axis.fill_between(
                            CENTERS, m - e, m + e, color="0.5", alpha=0.25, lw=0
                        )
                axis.set(
                    xlim=(-40, 120), ylim=(-0.8, 1.6), xlabel="time from flash (ms)"
                )
                axis.set_title(
                    f"{period} flashes, IFI {LABELS[SLOTS.index(slot)].replace(chr(10), '')} ms"
                )
            row[0].set_ylabel("change in firing rate\n(÷ mean firing rate)")
            row[1].text(
                WINDOWS[period][0] + 2,
                1.55,
                "shared\nwindow",
                fontsize=10,
                color="0.4",
                va="top",
            )
            row[1].text(
                WINDOWS["late"][0] + 3,
                1.55,
                "late\nwindow",
                fontsize=10,
                color="0.4",
                va="top",
            )
            for axis, name in zip(row[2:4], (period, "late"), strict=True):
                bounds = WINDOWS[name]
                axis.axhline(0, color="0.5", lw=0.8)
                for k, s in enumerate(series):
                    y = np.stack(
                        [
                            mouse_values(data, s, (bool(p), slot), bounds)
                            for slot in SLOTS
                        ],
                        1,
                    )
                    x = np.arange(len(SLOTS)) + 0.06 * (k - 1.5)
                    m = np.nanmean(y, 0)
                    e = np.nanstd(y, 0, ddof=1) / np.sqrt(np.isfinite(y).sum(0))
                    look = dict(ls=(0, (3, 1.6))) if s == "model" else {}
                    axis.plot(x, m, color=COLORS[s], lw=1.8, **look)
                    axis.errorbar(x, m, e, fmt="o", ms=5, color=COLORS[s], lw=1.4,
                                  mfc="white" if s == "model" else COLORS[s])  # fmt: skip
                axis.set_xticks(range(len(SLOTS)), LABELS, fontsize=11)
                axis.set(xlabel="IFI (ms)", ylim=(-0.8, 1.0))
                axis.set_title(f"{period}, {bounds[0]}-{bounds[1]} ms")
            axis = row[4]
            for s in ("saturating", "linear"):
                fixed = np.stack([normalize(d["fixed"][s][p]) for d in data.values()])
                axis.plot(
                    range(6),
                    fixed.mean(0),
                    color=COLORS[s],
                    lw=1.6,
                    ls=":" if s == "saturating" else "-",
                )
            y = np.stack([normalize(d["curve"][p]) for d in data.values()])
            for mouse, values in zip(data, y, strict=True):
                axis.plot(range(6), values, MOUSE_MARKERS[mouse], color=COLORS[step], alpha=0.35,
                          mfc="none", ms=6)  # fmt: skip
            m, e = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
            axis.errorbar(range(6), m, e, fmt="o-", color=COLORS[step], lw=2, ms=6)
            axis.axhline(0, color="0.5", lw=0.8)
            axis.set_xticks(range(len(SLOTS)), LABELS, fontsize=11)
            axis.set(xlabel="IFI (ms)", ylabel="scale (40 ms: 0, ≥280 ms: 1)")
            axis.set_title(f"{period}, fitted scale")
            for axis, letter in zip(row, "abcde" if p == 0 else "fghij", strict=True):
                axis.text(
                    -0.2,
                    1.1,
                    letter,
                    transform=axis.transAxes,
                    weight="bold",
                    fontsize=16,
                )
        key = grid[0, 0]
        for k, s in enumerate(series):
            key.text(0.03, 0.97 - 0.13 * k - 0.04 * sum(NAMES[t].count("\n") for t in series[:k]),
                     NAMES[s], color=COLORS[s], transform=key.transAxes, va="top", fontsize=10.5)  # fmt: skip
        curve_key = grid[0, 4]
        for k, s in enumerate(("saturating", "linear")):
            curve_key.text(0.97, 0.05 + 0.1 * (1 - k), ("1 − exp(−IFI / 120 ms)", "min(IFI, 300 ms) / 300 ms")[k],
                           color=COLORS[s], transform=curve_key.transAxes, va="bottom", ha="right", fontsize=10.5)  # fmt: skip
        units = ", ".join(f"{m} {d['units']}" for m, d in data.items())
        fig.text(0.06, 0.015, f"Mean of 4 mice ± SEM between mice (units: {units}; averaged in each mouse first). "
                 "Light markers in e, j: single mice.", fontsize=11, color="0.3")  # fmt: skip
        for end in ("svg", "png"):
            fig.savefig(output / f"{step}.{end}", dpi=150)


def profile(fits: Path, output: Path) -> dict:
    """The held-out profile over (U, tau): bits/spike minus the best grid point.

    All fitted units; summed over units and folds in each session; mean of the
    4 mice. The selected point of each fold uses the training objective.
    """
    values, best = [], {}
    for name in SESSIONS:
        run = pickle.loads((fits / f"{name}_depression.pkl").read_bytes())
        grid = run["depression_grid"]
        spikes = sum(t["spikes"] for r in run["depression"] for t in r["test"].values())
        points = sorted(grid)
        ll = np.array([sum(v[1] for r in grid[k] for v in r.values()) for k in points])
        values.append((ll - ll.max()) / spikes / np.log(2))
        best[name[:6]] = points[int(ll.argmax())]
    us = sorted({k[0] for k in points})
    taus = sorted({k[1] for k in points})
    table = np.full((len(values), len(us), len(taus)), np.nan)
    for m, v in enumerate(values):
        for k, (u, tau) in enumerate(points):
            table[m, us.index(u), taus.index(tau)] = v[k]
    mean = table.mean(0)
    style = {**FIGURE_STYLE, "font.size": 13, "axes.labelsize": 13}
    with plt.rc_context(style):
        fig, axis = plt.subplots(figsize=(6.4, 4.6))
        fig.subplots_adjust(left=0.14, right=0.88, bottom=0.15, top=0.92)
        image = axis.imshow(mean * 1e3, origin="lower", aspect="auto", cmap="viridis_r")
        for i in range(len(us)):
            for j in range(len(taus)):
                axis.text(j, i, f"{mean[i, j] * 1e3:.1f}", ha="center", va="center", fontsize=10,
                          color="white" if mean[i, j] < mean.min() / 2 else "black")  # fmt: skip
        axis.set_xticks(range(len(taus)), [f"{t * 1000:.0f}" for t in taus])
        axis.set_yticks(range(len(us)), [f"{u:g}" for u in us])
        axis.set(
            xlabel="recovery time constant τ (ms)", ylabel="fraction used per flash, U"
        )
        bar = fig.colorbar(image, ax=axis)
        bar.set_label("held-out bits/spike × 1000\nminus the best point")
        fig.text(0.14, 0.015, "Mean of 4 mice (each session summed over units and folds).",
                 fontsize=10, color="0.3")  # fmt: skip
        for end in ("svg", "png"):
            fig.savefig(output / f"depression_profile.{end}", dpi=150)
    return {
        "u": us,
        "tau_s": taus,
        "mean_bits_minus_best": mean.round(6).tolist(),
        "per_mouse": table.round(6).tolist(),
        "best_held_out": {m: list(b) for m, b in best.items()},
    }


def main() -> None:
    step, fits, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    output.mkdir(parents=True, exist_ok=True)
    if step == "profile":
        result = profile(fits, output)
        (output / "depression_profile.json").write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1))
        return
    data = load(step, fits)
    result = summary(step, data)
    (output / f"{step}.json").write_text(json.dumps(result, indent=1))
    figure(step, data, output)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("units", "growth", "prior", "bits_per_spike_vs_model")
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
