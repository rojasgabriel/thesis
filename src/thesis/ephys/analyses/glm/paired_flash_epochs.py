"""Does the post-exit change precede the flash or survive local baseline subtraction?

Compare the same M5 units in port and after exit, within each mouse and preceding
flash interval (40, 80, 120, 160, ≥200 ms). Use the revised scatter's ≥2 spikes/s
scored-trial cutoff, complete flash windows, and saved peak/dip polarity. Exclude
first flashes without a preceding interval. In-port windows must end before exit.
Each point is one unit in one session. The pre-flash measure is mean firing from
−40 to 0 ms. Evoked change is the signed window peak/dip (30–120 ms search)
minus that epoch's pre-flash rate. Both measures are in spikes/s.

Retain the all-flash estimate and average estimates over 200 equal-count draws.
Each draw samples without replacement within mouse, gap and epoch. Units with
the same scored trials share the draws. Pair units, not individual flash events.
The preceding flash can contribute to both windows, particularly at 40 ms.

Run at the analysis data root with --measure DIRECTORY to save the measurements.
Run with the resulting CSV as an argument to plot it.
"""

import argparse
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from thesis.ephys.analyses.glm.flash_recovery import BASELINE, CENTERS_S, MIN_FLASHES
from thesis.ephys.analyses.glm.peaks import window_peak

MODEL = Path("results/glm_lean/M5")
CACHE = Path("figures/cache")
GAPS = (40, 80, 120, 160, 200)
EPOCHS = ("port", "exit")
DRAWS = 200


def flash_groups(prepared, trials):
    from thesis.ephys.analyses.glm.flash_recovery import flash_windows

    centers = prepared["relative_centers"]
    exit_times = trials["center_exit_s"].to_numpy() - prepared["alignments"]
    groups = {}
    for epoch in EPOCHS:
        windows, _ = flash_windows(prepared, trials, after_exit=epoch == "exit")
        for gap in GAPS:
            chunks = [
                rows
                for k, rows in windows.items()
                if np.isfinite(k) and min(40 * k, 200) == gap
            ]
            rows = np.concatenate(chunks)
            if epoch == "port":
                rows = rows[
                    centers[rows[:, -1] % len(centers)]
                    < exit_times[rows[:, 0] // len(centers)]
                ]
            groups[epoch, gap] = rows
    return groups


@lru_cache(maxsize=64)
def draw_weights(subject, gap, epoch, available, target):
    if available == target:
        return np.full((1, available), 1 / target)
    rng = np.random.default_rng([20261207, int(subject[3:]), gap, EPOCHS.index(epoch)])
    weights = np.zeros((DRAWS, available))
    for row in weights:
        row[rng.choice(available, target, replace=False)] = 1 / target
    return weights


def session_counts():
    from thesis.behavior.trials import RECORDED
    from thesis.ephys.analyses.glm import dmat, fit

    with (MODEL / "lean_checks_units.pkl").open("rb") as stream:
        sessions = pickle.load(stream)
    for session in sessions:
        subject = session["subject"]
        stamp = RECORDED[subject]
        root = MODEL / f"{subject}_{stamp}"
        prepared = dmat._load_windows(root / "stimulus_windows_me.npz")
        trials = dmat._load_selected_trials(prepared)
        groups = flash_groups(prepared, trials)
        spikes = pd.read_pickle(
            CACHE
            / f"fetch_unit_table_subject-{subject}_session-{stamp}_unit_criteria_id-1_stability_param_id-0_include_metrics-False.pkl"
        ).set_index("unit_id")
        valid = dmat._valid_bin_mask(prepared).reshape(len(trials), -1)
        folds = fit.trial_folds(len(trials), fit.CV_FOLDS, fit.CV_SEED)
        units = [u for u in session["units"] if u["mean_rate_hz"] >= 2]
        for unit in units:
            uid = unit["id"]
            counts = fit.build_unit_counts(
                prepared["alignments"], spikes.at[uid, "spike_times_s"]
            )
            trial_counts = (counts.reshape(valid.shape) * valid).sum(axis=1)
            has_spikes = np.bincount(folds, weights=trial_counts)[folds] > 0
            scored = (valid & has_spikes[:, None]).ravel()
            np.testing.assert_allclose(
                counts[scored].mean() / dmat.BINWIDTH_S, unit["mean_rate_hz"]
            )
            yield subject, stamp, unit, counts, scored, groups, valid.shape


def export_counts(path, gaps=(40,)):
    """Save event-by-unit counts and trial identities for paired resampling."""
    by_gap = {gap: {} for gap in gaps}
    for subject, _, unit, counts, scored, groups, shape in session_counts():
        for gap, arrays in by_gap.items():
            arrays.setdefault(subject + "_units", []).append(unit["id"])
            arrays.setdefault(subject + "_sign", []).append(
                -1 if unit["suppressed"] else 1
            )
            for epoch in EPOCHS:
                rows = groups[epoch, gap]
                rows = rows[scored[rows].all(axis=1)]
                key = subject + "_" + epoch
                # Shared flash and trial draws require identical retained events across units.
                if key + "_starts" not in arrays:
                    arrays[key + "_starts"] = rows[:, 0]
                    arrays[key + "_trials"] = rows[:, 0] // shape[1]
                np.testing.assert_array_equal(arrays[key + "_starts"], rows[:, 0])
                v = counts[rows].reshape(len(rows), -1, 10).sum(axis=2)
                assert np.all((v >= 0) & (v <= 255) & (v == np.floor(v)))
                trace_key = gap // 40 if epoch == "port" else ("after", gap // 40)
                if gap == 200:
                    trace_key = (
                        "later flash in port, long gap"
                        if epoch == "port"
                        else "flash after exit, long gap"
                    )
                np.testing.assert_allclose(
                    v.mean(axis=0) * 100,
                    unit["trace", trace_key][0] * unit["mean_rate_hz"],
                    atol=1e-8,
                )
                arrays.setdefault(key, []).append(v.astype(np.uint8))
    for gap, arrays in by_gap.items():
        np.savez_compressed(
            path if len(gaps) == 1 else path / f"counts_{gap}ms.npz", **arrays
        )


def measurements():
    from itertools import groupby

    from thesis.ephys.analyses.glm import dmat

    records = []
    spread = []
    for subject, session in groupby(session_counts(), key=lambda entry: entry[0]):
        short_draws = {epoch: [] for epoch in EPOCHS}
        for _, stamp, unit, counts, scored, groups, _ in session:
            uid = unit["id"]
            sign = -1 if unit["suppressed"] else 1
            for gap in GAPS:
                eligible = {}
                for epoch in EPOCHS:
                    rows = groups[epoch, gap]
                    eligible[epoch] = rows[scored[rows].all(axis=1)]
                target = min(map(len, eligible.values()))
                if target < MIN_FLASHES:
                    continue
                record = dict(
                    mouse=subject,
                    session=stamp,
                    unit=uid,
                    gap_ms=gap,
                    suppressed=unit["suppressed"],
                    matched_flashes=target,
                )
                for epoch, rows in eligible.items():
                    key = gap // 40 if epoch == "port" else ("after", gap // 40)
                    if gap == 200:
                        key = (
                            "later flash in port, long gap"
                            if epoch == "port"
                            else "flash after exit, long gap"
                        )
                    binned = counts[rows].reshape(len(rows), -1, 10).sum(axis=-1) / (
                        10 * dmat.BINWIDTH_S
                    )
                    full = binned.mean(axis=0)
                    np.testing.assert_allclose(
                        full, unit["trace", key][0] * unit["mean_rate_hz"], atol=1e-8
                    )
                    matched = (
                        draw_weights(subject, gap, epoch, len(rows), target) @ binned
                    )
                    record[f"{epoch}_flashes"] = len(rows)
                    for name, traces in [("all", full[None]), ("matched", matched)]:
                        baseline = traces[:, BASELINE].mean(axis=-1)
                        peak = sign * window_peak(sign * traces, 1000 * CENTERS_S)
                        record[f"{name}_{epoch}_pre"] = baseline.mean()
                        record[f"{name}_{epoch}_evoked"] = (peak - baseline).mean()
                        if gap == 40 and name == "matched":
                            record[f"draw1_{epoch}_pre"] = baseline[0]
                            record[f"draw1_{epoch}_evoked"] = peak[0] - baseline[0]
                            short_draws[epoch].append(
                                np.broadcast_to(peak - baseline, (DRAWS,))
                            )
                records.append(record)
        # Compare dispersion within each equal-count draw before averaging draws.
        draw_iqr = {}
        for epoch, curves in short_draws.items():
            q25, q75 = np.percentile(curves, [25, 75], axis=0)
            draw_iqr[epoch] = q75 - q25
        spread.extend(
            dict(mouse=subject, draw=i + 1, port_iqr=port, exit_iqr=exit_)
            for i, (port, exit_) in enumerate(
                zip(draw_iqr["port"], draw_iqr["exit"], strict=True)
            )
        )
        print(
            f"{subject}: verified {len(short_draws['port'])} units against saved M5 traces",
            file=sys.stderr,
        )
    return pd.DataFrame(records), pd.DataFrame(spread)


def plot(table):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path("figures/paired_flash_epochs")
    out.mkdir(parents=True, exist_ok=True)
    subjects = list(table.mouse.unique())
    colors = ["#286783", "#995325"]
    measures = ("pre", "evoked")
    fig, axes = plt.subplots(
        2, len(subjects), figsize=(11.3, 5.8), sharex=True, sharey=True
    )
    rng = np.random.default_rng(123)
    for col, subject in enumerate(subjects):
        data = table[table.mouse == subject]
        for row, measure in enumerate(measures):
            ax = axes[row, col]
            ax.axhline(0, color="0.45", lw=0.8)
            medians = []
            for x, gap in enumerate(GAPS):
                block = data[data.gap_ms == gap]
                delta = (
                    block[f"matched_exit_{measure}"] - block[f"matched_port_{measure}"]
                )
                ax.scatter(
                    x + rng.uniform(-0.15, 0.15, len(delta)),
                    delta,
                    s=5,
                    alpha=0.32,
                    color=colors[row],
                    linewidths=0,
                )
                medians.append(np.median(delta))
            ax.plot(
                range(5), medians, color=colors[row], lw=1.6, marker="_", ms=12, mew=2
            )
            ax.set_yscale("asinh", linear_width=3)
            ax.set_xticks(range(5), ["40", "80", "120", "160", "≥200"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.text(
                -0.09,
                1.06,
                chr(97 + row * len(subjects) + col),
                transform=ax.transAxes,
                weight="bold",
            )
            if row == 0:
                ax.set_title(f"{subject} · {data.unit.nunique()} units", fontsize=11)
            if col == 0:
                label = "Pre-flash firing" if row == 0 else "Peak/dip minus pre-flash"
                ax.set_ylabel(f"{label}\nExit − port (spikes/s)", color=colors[row])
    extent = max(abs(x) for x in axes[0, 0].get_ylim())
    axes[0, 0].set_ylim(-extent, extent)
    ticks = [x for x in [-100, -30, -10, -3, 0, 3, 10, 30, 100] if abs(x) < extent]
    axes[0, 0].set_yticks(ticks, [str(t) for t in ticks])
    fig.supxlabel("Interval since preceding flash (ms)", fontsize=11, y=0.07)
    fig.text(
        0.5,
        0.018,
        "Each point is one unit. Lines connect within-mouse medians. "
        "The vertical scale expands near zero.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(
        left=0.1, right=0.99, bottom=0.18, top=0.92, wspace=0.16, hspace=0.27
    )
    fig.savefig(out / "paired_flash_epochs.svg")
    fig.savefig(out / "paired_flash_epochs.png", dpi=145)
    plt.close(fig)

    # Direct port-versus-exit view of the interval that motivated the comparison.
    fig, axes = plt.subplots(2, len(subjects), figsize=(11.3, 6.1))
    short = table[table.gap_ms == 40]
    for row, measure in enumerate(measures):
        columns = [f"draw1_{epoch}_{measure}" for epoch in EPOCHS]
        values = short[columns].to_numpy()
        limits = (
            -0.3 if measure == "pre" else 1.05 * min(0, values.min()),
            1.05 * values.max(),
        )
        ticks = [
            t
            for t in [-100, -30, -10, -3, 0, 3, 10, 30, 100]
            if limits[0] <= t <= limits[1]
        ]
        for col, subject in enumerate(subjects):
            ax = axes[row, col]
            xy = short.loc[short.mouse == subject, columns].to_numpy()
            ax.set(
                xscale="asinh", yscale="asinh", xlim=limits, ylim=limits, aspect="equal"
            )
            ax.set_xticks(ticks, [str(t) for t in ticks])
            ax.set_yticks(ticks, [str(t) for t in ticks])
            ax.tick_params(labelleft=(col == 0), labelsize=8)
            ax.plot(limits, limits, "--", color="0.60", lw=0.9)
            ax.scatter(*xy.T, s=10, color=colors[row], alpha=0.48, linewidths=0)
            middle = np.median(xy, axis=0)
            draws = rng.integers(len(xy), size=(2000, len(xy)))
            lo, hi = np.percentile(np.median(xy[draws], axis=1), [2.5, 97.5], axis=0)
            ax.errorbar(
                *middle,
                xerr=[[middle[0] - lo[0]], [hi[0] - middle[0]]],
                yerr=[[middle[1] - lo[1]], [hi[1] - middle[1]]],
                fmt="D",
                ms=4,
                color="#212121",
                capsize=2,
                lw=1.1,
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.text(
                -0.09,
                1.06,
                chr(97 + row * len(subjects) + col),
                transform=ax.transAxes,
                weight="bold",
            )
            if col == 0:
                label = "Pre-flash firing" if row == 0 else "Peak/dip minus pre-flash"
                ax.set_ylabel(f"{label}\nAfter exit (spikes/s)", color=colors[row])
            if row == 0:
                ax.set_title(f"{subject} · {len(xy)} units", fontsize=11)
            else:
                ax.set_xlabel("In port (spikes/s)")
    fig.text(
        0.5,
        0.016,
        "40 ms · One equal-count draw · Dots are units. Diamonds mark medians with 95% unit-bootstrap intervals. "
        "Axes expand near zero.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(
        left=0.10, right=0.99, bottom=0.13, top=0.92, wspace=0.15, hspace=0.26
    )
    fig.savefig(out / "paired_40ms.svg")
    fig.savefig(out / "paired_40ms.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--measure", type=Path, metavar="DIRECTORY")
    group.add_argument("--plot", type=Path, metavar="CSV")
    group.add_argument("--counts-40ms", type=Path, metavar="NPZ")
    group.add_argument("--counts-all", type=Path, metavar="DIRECTORY")
    args = parser.parse_args()
    if args.counts_40ms:
        export_counts(args.counts_40ms)
    elif args.counts_all:
        args.counts_all.mkdir(parents=True, exist_ok=True)
        export_counts(args.counts_all, GAPS)
    elif args.measure:
        units, spread = measurements()
        args.measure.mkdir(parents=True, exist_ok=True)
        units.to_csv(args.measure / "units.csv", index=False)
        spread.to_csv(args.measure / "spread_40ms.csv", index=False)
    else:
        plot(pd.read_csv(args.plot))
