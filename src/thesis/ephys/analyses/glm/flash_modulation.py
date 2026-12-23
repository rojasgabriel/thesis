"""Compare post-exit versus in-port flash responses by IFI and post-exit order.

Use observed spikes from fitted units >=2 Hz, all response signs, valid completed
trial windows (-40 to 120 ms around onset, in-port windows end before exit).
Exclude trial-first flashes from comparisons. Require >=15 flashes per period
and all four mice per IFI. For order, match the three groups within each mouse
on the previous IFI in 40-ms slots, including the long tail. Baseline: the
pre-stimulus level of each unit, -40 to 0 ms before the trial-first flash
(Gabriel, 2026-12-17); -40 to 0 ms before the current flash is the check
"40 ms before each flash" ("Local" in the code). Units are paired observations
nested in mice. Peak of a unit: `peaks.window_peak` (largest 10-ms bin from 0 to
120 ms, +-10 ms), found in one random half of the trials and measured in the other
half. Window means (sign agreement, fixed change, the order bootstrap and the
printed rises) use 0 to 120 ms, the search range of the peak, with the
pre-stimulus baseline; it cancels in each paired difference. The same means minus
the 40 ms before each flash are the printed check. The mouse-average PSTHs weight each mouse equally after
unit averaging and show individual mice for groups with at least two mice.
The four-mouse comparison retains all nonempty groups for 40, 80 and 120 ms,
with trial bootstrap intervals conditional on these mice. As a sensitivity check,
the matched cohort requires both orders at 40, 80 and 120 ms in every mouse.
Resample whole trials for the reliability check.

Run with --extract on the data host, then run without arguments to analyze.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from thesis.ephys.analyses.glm.flash_by_ifi import (
    BASELINE,
    CENTERS_MS,
    IFIS,
    MIN_RATE_HZ,
    OUT,
)
from thesis.ephys.analyses.glm.flash_recovery import MIN_FLASHES
from thesis.ephys.analyses.glm.peaks import PEAK_MS, window_peak

CACHE = Path("results/flash_events.npz")
# The fixed window of the window means: the search range of the peak (2026-12-17).
# Until 2026-12-21: 30 to 120 ms, which left out the post-exit peak near 25 ms.
RESPONSE = (CENTERS_MS >= PEAK_MS[0]) & (CENTERS_MS < PEAK_MS[1])
WINDOW_TEXT = f"{PEAK_MS[0]} to {PEAK_MS[1]} ms"


def extract():
    import pandas as pd

    from thesis.behavior.trials import RECORDED
    from thesis.ephys.analyses.glm import dmat, fit
    from thesis.ephys.analyses.glm.flash_recovery import LAGS_MS

    root = OUT / "M5"
    data = pickle.loads((root / "checks_units.pkl").read_bytes())
    result = {}
    for session in data:
        mouse = session["subject"]
        date = RECORDED[mouse]
        prepared = dmat._load_windows(
            root / f"{mouse}_{date}" / "stimulus_windows_me.npz"
        )
        trials = dmat._load_selected_trials(prepared)
        centers = prepared["relative_centers"]
        valid = dmat._valid_bin_mask(prepared).reshape(len(trials), -1)
        rows, events = [], []
        for i, trial in trials.iterrows():
            pulses = np.asarray(trial.stim_pulse_times_s)
            exit_time = trial.center_exit_s
            rank = 0
            for j, t in enumerate(pulses):
                if t >= exit_time:
                    rank += 1
                start = t - prepared["alignments"][i] - centers[0]
                cols = int(np.rint(start / dmat.BINWIDTH_S)) + LAGS_MS
                if cols[0] < 0 or cols[-1] >= len(centers) or not valid[i, cols].all():
                    continue
                if (
                    rank == 0
                    and centers[cols[-1]] >= exit_time - prepared["alignments"][i]
                ):
                    continue
                gap = round((t - pulses[j - 1]) / dmat.FLASH_SLOT_S) if j else -1
                events.append((i, rank, gap))
                rows.append(i * len(centers) + cols)
        rows = np.array(rows)
        trial, order, gap = np.array(events).T
        units = [u for u in session["units"] if u["mean_rate_hz"] >= MIN_RATE_HZ]
        table = pd.read_pickle(
            Path("figures/cache")
            / f"fetch_unit_table_subject-{mouse}_session-{date}_unit_criteria_id-1_stability_param_id-0_include_metrics-False.pkl"
        ).set_index("unit_id")
        counts = []
        for u in units:
            spikes = np.asarray(table.loc[u["id"], "spike_times_s"], float)
            y = fit.build_unit_counts(prepared["alignments"], spikes)
            counts.append(y[rows].reshape(len(rows), 16, 10).sum(-1))
        counts = np.stack(counts, axis=1)
        assert counts.max() < 256 and counts.min() >= 0
        rate = np.array([u["mean_rate_hz"] for u in units])
        for k in IFIS:
            for post in (False, True):
                mask = (np.minimum(gap, 7) == k) & ((order > 0) == post)
                if mask.sum() >= MIN_FLASHES:
                    key = ("after", k) if post else k
                    ref = np.array([u["trace", key][0] for u in units])
                    np.testing.assert_allclose(
                        counts[mask].mean(0) * 100 / rate[:, None], ref, atol=1e-6
                    )
        result[mouse] = counts.astype(np.uint8)
        result[mouse + "_events"] = np.array(events)
        result[mouse + "_rate"] = rate
        result[mouse + "_ids"] = np.array([u["id"] for u in units])
    return result


def order_weights(rank, gap):
    # Weight each slot by the smallest count common to all three periods.
    weights = np.zeros((3, len(gap)))
    for slot in np.unique(gap[gap > 0]):
        group = np.array([(gap == slot) & (np.minimum(rank, 2) == r) for r in range(3)])
        n = group.sum(1)
        if n.min():
            weights += group * (n.min() / n)[:, None]
    assert weights.sum(1).min() >= MIN_FLASHES
    return weights


def summarize(events, counts, rate, rng):
    trial, rank, gap = events.T
    traces = counts * 100.0 / rate[None, :, None]
    prestim = traces[gap == -1][:, :, BASELINE].mean((0, 2))
    masks = {}
    for k, label in IFIS.items():
        valid = np.minimum(gap, 7) == k
        pair = [valid & (rank == 0), valid & (rank > 0)]
        if min(m.sum() for m in pair) >= MIN_FLASHES:
            masks[label] = np.array(pair, float)
    weights = order_weights(rank, gap)
    masks["First"] = weights[[0, 1]]
    masks["Later"] = weights[[0, 2]]
    half = rng.random((250, trial.max() + 1))[:, trial] < 0.5
    fixed = traces[:, :, RESPONSE].mean(2)
    local = traces[:, :, BASELINE].mean(2)
    output = {}
    for label, w in masks.items():
        avg = w / w.sum(1, keepdims=True)
        # Keep simultaneous neurons and every flash on a trial in the same half.
        a, b = [h[:, None, :] * avg for h in (half, ~half)]
        for split in (a, b):
            assert np.all(split.sum(2) > 0)
            split /= split.sum(2, keepdims=True)
        # The peak of each unit, found in one half and measured in the other.
        a_psth, b_psth = [
            (s @ traces.reshape(len(trial), -1)).reshape(*s.shape[:2], len(rate), -1)
            for s in (a, b)
        ]
        peak = (
            window_peak(a_psth, CENTERS_MS, latency_from=b_psth)
            + window_peak(b_psth, CENTERS_MS, latency_from=a_psth)
        ).mean(0) / 2
        for name, base, response in [
            ("Shared", prestim, fixed),
            ("Local", avg @ local, fixed - local),
        ]:
            pair = peak - base
            den = np.abs(pair).sum(0)
            delta = pair[1] - pair[0]
            mi = np.divide(
                delta, den, out=np.full_like(delta, np.nan), where=den > 1e-12
            )
            signs = [
                np.sign(np.round((s[:, 1] - s[:, 0]) @ response, 10)) for s in (a, b)
            ]
            # Ties receive half credit. Chance preserves mouse and split sign imbalance.
            agree = (1 + signs[0] * signs[1]) / 2
            chance = (1 + signs[0].mean(1) * signs[1].mean(1)) / 2
            output[name, label] = np.column_stack(
                [
                    np.abs(mi),
                    mi,
                    delta,
                    (avg[1] - avg[0]) @ response,
                    agree.mean(0),
                    np.full(len(mi), chance.mean()),
                ]
            )
    return output


def plot_order_psth(data, mice, windows):
    """Plot unit-normalized PSTHs before and after pre-stimulus subtraction."""
    import matplotlib.pyplot as plt

    from thesis.plotting import label_panels

    groups, levels = [], []
    for mouse in mice:
        _, rank, gap = data[mouse + "_events"].T
        weights = order_weights(rank, gap)[1:]
        weights /= weights.sum(1, keepdims=True)
        rates = np.einsum("ij,jkl->ikl", weights, data[mouse]) * 100
        groups.append(rates / data[mouse + "_rate"][None, :, None])
        first = data[mouse][gap == -1] * 100.0 / data[mouse + "_rate"][None, :, None]
        levels.append(first[:, :, BASELINE].mean((0, 2)))  # pre-stimulus
    pooled = np.concatenate(groups, axis=1)
    local = pooled - pooled[:, :, BASELINE].mean(-1, keepdims=True)
    shared = pooled - np.concatenate(levels)[None, :, None]
    response = RESPONSE
    values = np.array(
        [
            traces[:, :, mask].mean((1, 2))
            for traces, mask in [
                (pooled, BASELINE),
                (pooled, response),
                (local, response),
            ]
        ]
    )
    np.testing.assert_allclose(values[:, 0] - values[:, 1], windows, atol=1e-10)
    print("First, later — pre, post, change", values)
    colors = ("#2361a1", "#b64b25")
    with plt.rc_context(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    ):
        fig = plt.figure(figsize=(9.3, 5.3))
        grid = fig.add_gridspec(
            2,
            4,
            height_ratios=[1.6, 1],
            wspace=0.47,
            hspace=0.72,
            left=0.09,
            right=0.98,
            bottom=0.12,
            top=0.91,
        )
        axes = [
            fig.add_subplot(grid[0, :2]),
            fig.add_subplot(grid[0, 2:]),
            *[fig.add_subplot(grid[1, j]) for j in range(len(mice))],
        ]
        for i, (ax, traces, title) in enumerate(
            zip(
                axes,
                [pooled, shared, *groups],
                ["Normalized firing rate", "Change from pre-stimulus rate", *mice],
                strict=True,
            )
        ):
            ax.axvline(0, ymax=0.85 if i < 2 else 1, color=".45", lw=0.85, ls="--")
            if i == 1:
                ax.axhline(0, color=".75", lw=0.8)
            for trace, c in zip(traces, colors, strict=True):
                mean = trace.mean(0)
                sem = trace.std(0, ddof=1) / np.sqrt(len(trace))
                ax.fill_between(
                    CENTERS_MS, mean - sem, mean + sem, color=c, alpha=0.16, lw=0
                )
                ax.plot(CENTERS_MS, mean, color=c, lw=1.7 if i < 2 else 1.25)
            ax.set(
                xlim=(-40, 120),
                xticks=[-40, 0, 40, 80, 120],
                ylim=(None if i == 1 else (0.65, 1.72) if i == 0 else (0.55, 1.98)),
            )
            if i < 2:
                ax.set_xlabel("Time from flash onset (ms)")
                for x, label, c in zip(
                    [0.04, 0.56],
                    ["First after exit", "Later after exit"],
                    colors,
                    strict=True,
                ):
                    ax.text(
                        x, 0.91, label, transform=ax.transAxes, color=c, weight="bold"
                    )
            else:
                ax.tick_params(labelsize=8)
                title += f"  ·  {traces.shape[1]} units"
            ax.set_title(title, fontsize=10 if i < 2 else 9, pad=8)
            if i in (0, 2):
                ax.set_ylabel("Rate / unit mean")
            elif i == 1:
                ax.set_ylabel("Rate change / unit mean")
        fig.text(0.54, 0.025, "Time from flash onset (ms)", ha="center")
        label_panels(axes[:2], x=-0.13, y=1.05)
        label_panels([None, None, *axes[2:]], x=-0.2, y=1.08)
        fig.savefig("figures/flash_order_psth.svg")
        plt.close(fig)


def plot_order_ifi(data, mice):
    """Use paired mice with >=15 first and later flashes per preceding IFI.

    The per-mouse diagnostic also shows sparse pairs. Within the >=280 ms
    group only keep slots with common support, using the pooled order weights.
    """
    import matplotlib.pyplot as plt

    from thesis.plotting import label_panels

    colors = ("#2361a1", "#b64b25")
    eligible = {}
    panels = {}
    report = {}
    for k, label in IFIS.items():
        groups = []
        report[label] = {}
        for mouse in mice:
            _, rank, gap = data[mouse + "_events"].T
            weights = order_weights(rank, gap)[1:] * (np.minimum(gap, 7) == k)
            n = (weights > 0).sum(1)
            report[label][mouse] = n.tolist()
            if not n.min():
                continue
            weights /= weights.sum(1, keepdims=True)
            traces = (
                np.einsum("ij,jkl->ikl", weights, data[mouse])
                * 100
                / data[mouse + "_rate"][None, :, None]
            )
            panels[label, mouse] = traces
            if n.min() >= MIN_FLASHES:
                groups.append(traces)
        if groups:
            eligible[label] = np.concatenate(groups, axis=1)

    mouse_groups = {}
    for mouse in mice:
        _, rank, gap = data[mouse + "_events"].T
        w = order_weights(rank, gap)[1:]
        w /= w.sum(1, keepdims=True)
        mouse_groups[mouse] = (
            np.einsum("ij,jkl->ikl", w, data[mouse])
            * 100
            / data[mouse + "_rate"][None, :, None]
        ).mean(1)
    by_mouse = {"All IFIs": mouse_groups}
    for label in eligible:
        paired = {
            m: panels[label, m].mean(1)
            for m in mice
            if min(report[label][m]) >= MIN_FLASHES
        }
        if len(paired) >= 2:
            by_mouse[label + " ms"] = paired

    def draw(ax, traces):
        ax.axvline(0, color=".55", lw=0.8, ls="--")
        for trace, c in zip(traces, colors, strict=True):
            mean = trace.mean(0)
            sem = trace.std(0, ddof=1) / np.sqrt(len(trace))
            ax.fill_between(
                CENTERS_MS, mean - sem, mean + sem, color=c, alpha=0.16, lw=0
            )
            ax.plot(CENTERS_MS, mean, color=c, lw=1.5)
        ax.set(xlim=(-40, 120), xticks=[-40, 0, 40, 80, 120])

    def key(fig, include_port=False):
        for x, label, c in zip(
            [0.29, 0.54, 0.81] if include_port else [0.36, 0.65],
            ["First after exit", "Later after exit"]
            + (["In port"] if include_port else []),
            colors + (("#16806a",) if include_port else ()),
            strict=True,
        ):
            fig.text(
                x,
                0.985,
                label,
                color=c,
                weight="bold",
                ha="center",
                va="top",
                fontsize=11,
            )

    def draw_mouse_means(groups, stem, include_port=False):
        palette = colors + (("#16806a",) if include_port else ())
        fig, axes = plt.subplots(
            len(groups),
            2,
            figsize=(8.8, 2.2 * len(groups) + 0.9),
            sharex=True,
            sharey="col",
        )
        fig.subplots_adjust(
            left=0.17, right=0.98, top=0.89, bottom=0.085, hspace=0.43, wspace=0.25
        )
        key(fig, include_port)
        axes[0, 0].set_title("Rate / unit mean", pad=13)
        axes[0, 1].set_title("Check: change from 40 ms before each flash", pad=13)
        response = RESPONSE
        for row, (label, paired) in enumerate(groups.items()):
            rates = np.stack(list(paired.values()), axis=1)
            local = rates - rates[:, :, BASELINE].mean(-1, keepdims=True)
            axes[row, 0].text(
                -0.22,
                0.5,
                f"{label}\n{len(paired)} mice",
                ha="right",
                va="center",
                transform=axes[row, 0].transAxes,
            )
            axes[row, 1].axhline(0, color=".75", lw=0.8)
            for ax, values in zip(axes[row], (rates, local), strict=True):
                ax.axvline(0, color=".55", ls="--", lw=0.8)
                ax.set(xlim=(-40, 120), xticks=[-40, 0, 40, 80, 120])
                for series, c in zip(values, palette, strict=True):
                    ax.plot(CENTERS_MS, series.T, color=c, lw=0.8, alpha=0.3)
                    ax.plot(CENTERS_MS, series.mean(0), color=c, lw=2)
                means = values[:, :, response].mean(2)
                print(
                    label,
                    list(paired),
                    means.mean(1),
                    "paired differences",
                    means[0] - means[1],
                )
        for ax in axes[-1]:
            ax.set_xlabel("Time from flash onset (ms)")
        label_panels(axes.flat, x=-0.13, y=1.04)
        fig.savefig(f"figures/{stem}.svg")
        plt.close(fig)

    with plt.rc_context(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    ):
        draw_mouse_means(by_mouse, "flash_order_mouse_mean")
        intervals = ("40 ms", "80 ms", "120 ms")
        # Include every recorded mouse, even below 15 flashes. Resample
        # whole trials jointly across conditions, holding unit scales fixed.
        all_mice = {label: {} for label in intervals}
        rng = np.random.default_rng(431)
        response = RESPONSE
        uncertainty = {}
        for mouse in mice:
            trial, rank, gap = data[mouse + "_events"].T
            rates = (data[mouse] * 100.0 / data[mouse + "_rate"][None, :, None]).mean(1)
            n = trial.max() + 1
            draws = rng.multinomial(n, np.full(n, 1 / n), size=3000)
            for slot, label in enumerate(intervals, 1):
                traces, boot = [], []
                for order in (1, 2, 0):
                    mask = (gap == slot) & (np.minimum(rank, 2) == order)
                    assert mask.any()
                    traces.append(rates[mask].mean(0))
                    # the pre-stimulus rate of the unit cancels in first - later
                    change = rates[mask][:, response].mean(1)
                    w = draws[:, trial[mask]]
                    with np.errstate(invalid="ignore"):
                        boot.append((w @ change) / w.sum(1))
                all_mice[label][mouse] = np.array(traces)
                np.testing.assert_allclose(
                    traces[:2], panels[str(slot * 40), mouse].mean(1)
                )
                uncertainty[label, mouse] = boot[0] - boot[1]
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.85), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.135, right=0.97, top=0.83, bottom=0.24, wspace=0.21)
        for ax, label in zip(axes, intervals, strict=True):
            ax.set_title(label, fontsize=11)
            ax.axvline(0, color=".6", ls="--", lw=0.9)
            ax.set_yticks(range(len(mice) + 1), [*mice, "Mean"])
            ax.set_ylim(len(mice) + 0.5, -0.5)
            x = np.stack(list(all_mice[label].values()))
            diff = x[:, 0] - x[:, 1]
            effect = diff[:, response].mean(1)
            check = effect - diff[:, BASELINE].mean(1)
            print(
                label,
                "first - later",
                effect.round(3),
                "check, 40 ms before each flash",
                check.round(3),
            )
            sims = np.stack([uncertainty[label, m] for m in mice])
            for i, (point, samples) in enumerate(
                zip(
                    np.r_[effect, effect.mean()],
                    np.vstack([sims, sims.mean(0)]),
                    strict=True,
                )
            ):
                lo, hi = np.nanpercentile(samples, [2.5, 97.5])
                color = "#163858" if i == len(mice) else "#447a9b"
                ax.hlines(i, lo, hi, color=color, lw=1.5)
                ax.scatter(
                    point, i, marker="D" if i == len(mice) else "o", color=color, s=28
                )
                print(label, i, point, lo, hi)
        label_panels(axes, x=-0.1, y=1.06)
        fig.text(
            0.53, 0.04, "First minus later post-exit rise / unit mean rate", ha="center"
        )
        fig.savefig("figures/flash_order_trials.svg")
        plt.close(fig)
        common = [m for m in mice if all(m in by_mouse[k] for k in intervals)]
        if len(common) >= 2:
            matched = {k: {m: by_mouse[k][m] for m in common} for k in intervals}
            for label, paired in matched.items():
                slot = int(label.split()[0]) // 40
                for mouse in common:
                    _, rank, gap = data[mouse + "_events"].T
                    port = (rank == 0) & (gap == slot)
                    assert port.sum() >= MIN_FLASHES
                    rate = (
                        data[mouse][port].mean(0) * 100 / data[mouse + "_rate"][:, None]
                    )
                    paired[mouse] = np.vstack((paired[mouse], rate.mean(0)))
                    print(label, mouse, "in port", port.sum())
            draw_mouse_means(matched, "flash_order_matched", include_port=True)

        fig, axes = plt.subplots(
            len(eligible), 2, figsize=(8.8, 11.6), sharex=True, sharey="col"
        )
        fig.subplots_adjust(
            left=0.179, right=0.98, top=0.924, bottom=0.057, hspace=0.46, wspace=0.25
        )
        key(fig)
        axes[0, 0].set_title("Rate / unit mean", pad=13)
        axes[0, 1].set_title("Check: change from 40 ms before each flash", pad=13)
        for row, (label, traces) in enumerate(eligible.items()):
            local = traces - traces[:, :, BASELINE].mean(-1, keepdims=True)
            ax, bx = axes[row]
            bx.axhline(0, color=".7", lw=0.8)
            draw(ax, traces)
            draw(bx, local)
            n = sum(min(pair) >= MIN_FLASHES for pair in report[label].values())
            ax.text(
                -0.24,
                0.5,
                f"{label} ms\n{n} {'mice' if n > 1 else 'mouse'}\n{traces.shape[1]} units",
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=9,
            )
            response = RESPONSE
            print(
                label,
                f"first and later, {WINDOW_TEXT}",
                traces[:, :, response].mean((1, 2)),
                "local",
                local[:, :, response].mean((1, 2)),
            )
        for ax in axes[-1]:
            ax.set_xlabel("Time from flash onset (ms)")
        label_panels(axes.flat, x=-0.13, y=1.04)
        fig.savefig("figures/flash_order_ifi.svg")
        plt.close(fig)
        fig, axes = plt.subplots(
            len(IFIS), len(mice), figsize=(11, 12.8), sharex=True, sharey="row"
        )
        fig.subplots_adjust(
            left=0.115, right=0.985, top=0.92, bottom=0.055, hspace=0.53, wspace=0.2
        )
        key(fig)
        for col, m in enumerate(mice):
            axes[0, col].set_title(m, pad=23)
        for row, label in enumerate(IFIS.values()):
            axes[row, 0].set_ylabel(
                label + " ms", rotation=0, ha="right", va="center", labelpad=13
            )
            for ax, m in zip(axes[row], mice, strict=True):
                a, b = report[label][m]
                if min(a, b):
                    draw(ax, panels[label, m])
                    ax.text(
                        0.5,
                        1.04,
                        f"{a} first  /  {b} later"
                        + ("  *" if min(a, b) < MIN_FLASHES else ""),
                        ha="center",
                        transform=ax.transAxes,
                        fontsize=9,
                    )
                else:
                    ax.text(
                        0.5, 0.5, "No matched pair", ha="center", transform=ax.transAxes
                    )
                ax.tick_params(labelsize=8)
        fig.text(
            0.54,
            0.015,
            "Time from flash onset (ms)     ·     * Fewer than 15 flashes in one or both groups",
            ha="center",
        )
        label_panels(axes[:, 0], x=-0.20, y=1.04)
        fig.savefig("figures/flash_order_ifi_mice.svg")
        plt.close(fig)
    Path("results/flash_order_ifi_counts.json").write_text(json.dumps(report, indent=2))


def plot_order_four(data, mice):
    """Plot in-port, first and later post-exit flashes for each IFI.

    Mean and SEM over the units of all mice. Every mouse is included, even
    below `MIN_FLASHES`.
    """
    import matplotlib.pyplot as plt

    from thesis.plotting import (
        FIRST_EXIT_COLOR,
        PERIOD_COLORS,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        save_figure,
        unit_curves,
    )

    inside, after = PERIOD_COLORS.values()
    series = [
        ("in-port", inside),
        ("first post-exit", FIRST_EXIT_COLOR),
        ("later post-exit", after),
    ]
    response = RESPONSE
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), sharex=True, sharey="row")
        fig.subplots_adjust(hspace=0.22, wspace=0.14)
        for col, slot in enumerate((1, 2, 3)):
            groups = [[], [], []]
            counts = np.zeros((3, len(mice)), int)
            for m, mouse in enumerate(mice):
                _, rank, gap = data[mouse + "_events"].T
                for order, group in enumerate(groups):
                    mask = (gap == slot) & (np.minimum(rank, 2) == order)
                    counts[order, m] = mask.sum()
                    group.append(
                        data[mouse][mask].mean(0) * 100 / data[mouse + "_rate"][:, None]
                    )
            local = [
                [y - y[:, BASELINE].mean(1, keepdims=True) for y in group]
                for group in groups
            ]
            for ax, rows in zip(axes[:, col], (groups, local), strict=True):
                ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
                for group, (_, color) in zip(rows, series, strict=True):
                    unit_curves(ax, CENTERS_MS, group, color)
            rise = [[y[:, response].mean() for y in group] for group in local]
            pooled = [np.vstack(group)[:, response].mean() for group in local]
            print(
                slot * 40,
                "ms: check, rise from 40 ms before each flash, pooled",
                np.round(pooled, 3),
                "flashes",
                counts,
            )
            print(
                "  first minus later, each mouse", np.round(np.subtract(*rise[1:]), 3)
            )
            axes[0, col].set_title(f"IFI {slot * 40} ms", pad=10)
            axes[1, col].axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            axes[1, col].set(
                xlim=(-40, 120), xticks=[0, 50, 100], xlabel="time from flash (ms)"
            )
        axes[0, 0].set_ylabel("firing rate (÷ mean rate)")
        axes[1, 0].set_ylabel(
            "check: change from 40 ms\nbefore each flash (÷ mean rate)"
        )
        for k, (name, color) in enumerate(series):
            axes[1, 0].text(
                0.04,
                0.95 - 0.11 * k,
                name,
                color=color,
                va="top",
                transform=axes[1, 0].transAxes,
            )
        label_panels(axes.flat, x=-0.12, y=1.02, size=17)
        save_figure(fig, Path("figures/flash_order_four"))


def plot_index(results, labels):
    """Plot signed against absolute modulation index for each baseline."""
    import matplotlib.pyplot as plt

    from thesis.plotting import (
        FIRST_EXIT_COLOR,
        OBSERVED_COLOR,
        PERIOD_COLORS,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        save_figure,
    )

    colors = {"First": FIRST_EXIT_COLOR, "Later": PERIOD_COLORS["after exit"]}
    names = {"First": "first post-exit", "Later": "later post-exit"}
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11, 9.6), sharex=True, sharey=True)
        fig.subplots_adjust(hspace=0.24, wspace=0.16)
        for row, base in enumerate(("Shared", "Local")):
            for col, group in enumerate((labels[:-2], labels[-2:])):
                ax = axes[row, col]
                ax.plot([0, 1], [0, 1], color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
                ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
                for label in group:
                    est, ci, *_ = results[base, label]
                    x, y = est[:2]
                    c = colors.get(label, OBSERVED_COLOR)
                    ax.errorbar(
                        x,
                        y,
                        xerr=[[x - ci[0, 0]], [ci[1, 0] - x]],
                        yerr=[[y - ci[0, 1]], [ci[1, 1] - y]],
                        fmt="o",
                        ms=7,
                        color=c,
                        lw=1.2,
                    )
                    ax.annotate(
                        names.get(label, label + " ms"),
                        (x, y),
                        positions[row, label],
                        color=c,
                        ha="center",
                        va="center",
                        arrowprops=dict(arrowstyle="-", color=c, lw=0.7, shrinkB=6),
                    )
                ax.set(xlim=(0, 1.03), ylim=(-0.46, 0.96))
            axes[row, 0].set_ylabel(
                "mean signed modulation index\n"
                + (
                    "(pre-stimulus baseline)"
                    if not row
                    else "(check: 40 ms before each flash)"
                )
            )
        for ax in axes[1]:
            ax.set_xlabel("mean absolute modulation index")
        label_panels(axes.flat, x=-0.1, y=1.02, size=17)
        save_figure(fig, Path("figures/flash_modulation"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extract", action="store_true")
    if parser.parse_args().extract:
        CACHE.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHE, **extract())
    data = np.load(CACHE)
    rng = np.random.default_rng(310)
    mice = [m for m in data.files if "_" not in m]
    summaries = [
        summarize(data[m + "_events"], data[m], data[m + "_rate"], rng) for m in mice
    ]
    for summary in summaries:
        for baseline in ("Shared", "Local"):
            summary[baseline, "First minus later"] = (
                summary[baseline, "First"] - summary[baseline, "Later"]
            )
        first = summary["Shared", "First minus later"][:, 3]
        rise = summary["Local", "First minus later"][:, 3]
        summary["Order", "Windows"] = np.column_stack((first - rise, first, rise))
    results = {}
    for key in summaries[0]:
        if not all(key in s for s in summaries):
            continue
        rows = [s[key] for s in summaries]
        pooled = np.vstack(rows)
        estimate = np.nanmean(pooled, 0)
        # Use the same mouse and unit resamples for every paired contrast.
        rng = np.random.default_rng(311)
        draws = np.array(
            [
                np.nanmean(
                    np.vstack(
                        [
                            rows[i][rng.integers(len(rows[i]), size=len(rows[i]))]
                            for i in rng.integers(len(rows), size=len(rows))
                        ]
                    ),
                    0,
                )
                for _ in range(2000)
            ]
        )
        results[key] = (
            estimate,
            np.percentile(draws, [2.5, 97.5], axis=0),
            np.array([np.nanmean(x, 0) for x in rows]),
            pooled,
        )
        print(key, np.round(estimate, 4))
    Path("figures").mkdir(exist_ok=True)
    plot_order_ifi(data, mice)
    plot_order_four(data, mice)
    plot_order_psth(data, mice, results["Order", "Windows"][0])
    plot(results, mice)


def plot(results, mice):
    import matplotlib.pyplot as plt

    from thesis.plotting import label_panels

    Path("figures").mkdir(exist_ok=True)
    fields = [
        "absolute_mi",
        "signed_mi",
        "peak_change",
        "fixed_change",
        "agreement",
        "chance",
    ]
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    )
    est, ci, individual, _ = results.pop(("Order", "Windows"))
    report = {
        "First minus later by window": {
            "columns": ["pre", "post", "post minus pre"],
            "means": est.tolist(),
            "interval": ci.T.tolist(),
            "mice": dict(zip(mice, individual.tolist(), strict=True)),
        }
    }
    fig, ax = plt.subplots(figsize=(7.8, 2.65), layout="constrained")
    ax.axvline(0, color=".65", lw=0.9)
    for j, (x, low, high) in enumerate(zip(est, *ci, strict=True)):
        ax.hlines(j, low, high, lw=2, color="#245575")
        ax.scatter(
            individual[:, j], j + np.linspace(-0.13, 0.13, 4), s=24, color="#609d9c"
        )
        ax.scatter(x, j, marker="D", s=55, color="#163858", edgecolor="white", zorder=4)
        ax.text(0.61, j, f"{x:+.3f}", va="center", color="#163858", weight="bold")
    ax.set_yticks(
        range(3),
        [
            "Before flash  (−40 to 0 ms)",
            f"After flash  ({WINDOW_TEXT})",
            "Rise from before to after",
        ],
    )
    ax.set(
        xlim=(-0.7, 0.82),
        ylim=(2.45, -0.5),
        xlabel="First minus later post-exit flashes / unit mean rate",
    )
    label_panels([ax], x=-0.04, y=1.04)
    fig.savefig("figures/flash_order.svg")

    for (base, label), (est, ci, individual, units) in results.items():
        report[base + " " + label] = {
            "mean": dict(zip(fields, est.tolist())),
            "interval": dict(zip(fields, ci.T.tolist())),
            "mice": {
                m: dict(zip(fields, v.tolist()))
                for m, v in zip(mice, individual, strict=True)
            },
            "n": len(units),
            "positive": int((units[:, 1] > 0).sum()),
            "saturated": int((np.abs(units[:, 1]) >= 1 - 1e-10).sum()),
        }
    for base in ("Shared", "Local"):
        contrast = report[base + " First minus later"]
        for k in ("positive", "saturated"):
            del contrast[k]
        for values in [
            contrast["mean"],
            contrast["interval"],
            *contrast["mice"].values(),
        ]:
            for k in ("absolute_mi", "agreement", "chance"):
                del values[k]
    Path("results/flash_modulation.json").write_text(json.dumps(report, indent=2))
    with np.load(CACHE) as data:
        unit_ids = np.concatenate(
            [[f"{m}_{u}" for u in data[m + "_ids"]] for m in mice]
        )
    np.savez_compressed(
        "results/flash_modulation.npz",
        unit_ids=unit_ids,
        columns=fields,
        **{
            b + "_" + label: v[3]
            for (b, label), v in results.items()
            if label != "First minus later"
        },
    )
    labels = [
        label for b, label in results if b == "Shared" and label != "First minus later"
    ]
    plot_index(results, labels)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    for ax, idx, title in zip(
        axes,
        [3, 4],
        ["Post-exit minus in-port", "Same direction in both trial halves"],
        strict=True,
    ):
        ax.set_title(title, fontsize=10, pad=12)
        ax.set_yticks(
            range(len(labels)),
            [
                label + " ms" if label not in ("First", "Later") else label
                for label in labels
            ],
        )
        ax.set_ylim(len(labels) - 0.5, -1.25)
        ax.axhline(len(labels) - 2.5, color=".8", lw=0.8)
        if idx == 3:
            ax.axvline(0, color=".7", lw=0.8)
            ax.set_xlabel("Rate change / unit mean rate")
        else:
            ax.set_xlabel("Sign agreement (%)")
        for offset, base, c in [
            (-0.17, "Shared", "#226397"),
            (0.17, "Local", "#b04921"),
        ]:
            ax.text(
                0.04 if offset < 0 else 0.59,
                0.94,
                "Trial-first" if offset < 0 else "Local",
                transform=ax.transAxes,
                color=c,
                weight="bold",
            )
            for j, label in enumerate(labels):
                est, ci, individual, _ = results[base, label]
                scale = 100 if idx == 4 else 1
                y = j + offset
                ax.hlines(y, *(ci[:, idx] * scale), color=c, lw=1.6)
                ax.scatter(
                    individual[:, idx] * scale,
                    y + np.linspace(-0.09, 0.09, 4),
                    s=14,
                    color=c,
                    alpha=0.55,
                    lw=0,
                )
                ax.scatter(
                    est[idx] * scale,
                    y,
                    s=39,
                    color=c,
                    marker="D",
                    edgecolor="white",
                    lw=0.7,
                    zorder=4,
                )
                if idx == 4:
                    ax.scatter(est[5] * 100, y, marker="|", s=64, color=c, lw=1.6)
    label_panels(axes, x=-0.16, y=1.03)
    fig.savefig("figures/flash_reliability.svg")


positions = {
    (0, "40"): (0.94, 0.27),
    (0, "80"): (0.9, 0.71),
    (0, "120"): (0.32, 0.63),
    (0, "160"): (0.17, 0.30),
    (0, "≥280"): (0.34, 0.09),
    (1, "40"): (0.94, 0.12),
    (1, "80"): (0.9, 0.51),
    (1, "120"): (0.24, 0.43),
    (1, "160"): (0.32, -0.32),
    (1, "≥280"): (0.28, -0.12),
    (0, "First"): (0.24, 0.67),
    (0, "Later"): (0.91, 0.61),
    (1, "First"): (0.91, 0.61),
    (1, "Later"): (0.42, -0.17),
}

if __name__ == "__main__":
    main()
