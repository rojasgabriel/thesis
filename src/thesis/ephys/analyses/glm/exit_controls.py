"""Is the early post-exit flash peak an artifact of overlap or of the fit?

Comparison: shape of the flash response for flashes before and after center
exit, as the early-minus-late index (20-40 ms minus 60-80 ms after onset).
Data: exit_flash.jsonl (10 ms, model) and exit_flash_1ms.jsonl.gz (the same
extraction with 1 ms EDGES, isolated flashes), all 30 sessions, stable units of both signs >=2 Hz,
normalized to the unit mean and averaged over units. Flash times are measured
pulses on the ephys clock.

Isolated flashes (no model): train-first flashes are excluded. The gaps to
the flash before and to the flash after are >=GAP ms, so the 60-80 ms peak of
a neighbor cannot fall in the window. In-port flashes are at -560 to -120 ms
from exit (response ends before exit), post-exit flashes at 0 to +180 ms.
Baseline: for each flash, subtract the mean of trials of the same session with
no flash within GAP ms of that same time from exit. This removes exit-locked
firing. A check gives both periods the same mix of gaps before the flash
(flashes pooled over the sessions of a mouse). Bins after the choice are excluded. Negative control: the late half
minus the early half of the in-port flashes.

Simulated null (model): additive fit (one kernel for both periods) plus
residuals shuffled between whole trials, then the exit_models fit.

Sampling unit: the mouse (sessions averaged within mouse). Intervals per mouse
resample trials within session.
"""

import gzip
import json
from pathlib import Path

import numpy as np

from thesis.ephys.analyses.glm.exit_models import USE, design, fit_session
from thesis.ephys.analyses.glm.flash_speed import summary
from thesis.plotting import PERIOD_COLORS, mouse_marker

ROOT = Path("results")
LAGS = np.arange(-20, 120)  # 1 ms bins
PORT, EXIT = PERIOD_COLORS.values()
GAPS = (100, 140)  # flashes are on a 40 ms grid: gaps of >=120 and >=160 ms
PERIODS = dict(
    port=(-560, -120),
    exit=(0, 180),
    port_first=(-560, -340),
    port_second=(-340, -120),
    exit_0_60=(0, 60),
    exit_60_120=(60, 120),
    exit_120_180=(120, 180),
)


def window(curve, start):
    return np.asarray(curve)[..., (LAGS >= start) & (LAGS < start + 20)].mean(-1)


def index(curve):
    """Early (20-40 ms) minus late (60-80 ms) response of a response curve."""
    return window(curve, 20) - window(curve, 60)


def isolated(trials, y, gap, crossing=False):
    """Return onset, trial, gap before and baseline-subtracted response.

    `crossing` keeps the flashes in the last 120 ms before the exit.
    """
    y = np.asarray(y, float) * 10  # exit_flash.extract divides by a 10 ms bin
    edges = np.arange(y.shape[1]) - 650
    choice = np.array([r["choice"] for r in trials])
    y[edges[None] + 1 > choice[:, None]] = np.nan
    flashes = [np.array(r["flashes"]) for r in trials]
    onset, trial, gaps, rows = [], [], [], []
    for i, f in enumerate(flashes):
        for j in range(1, len(f)):
            x = f[j]
            after = f[j + 1] - x if j + 1 < len(f) else np.inf
            if min(x - f[j - 1], after) < gap:
                continue
            if not -560 <= x < 180 or (not crossing and -120 <= x < 0):
                continue
            # Trials with no flash within gap of the same time from exit.
            sham = [g[0] < x and np.abs(g - x).min() >= gap for g in flashes]
            if sum(sham) < 5:
                continue
            cols = int(np.rint(x)) + 650 + LAGS
            resp = y[i, cols] - np.nanmean(y[sham][:, cols], axis=0)
            if np.isfinite(resp).all():
                onset.append(x)
                trial.append(i)
                gaps.append(x - f[j - 1])
                rows.append(resp)
    return (
        np.array(onset, float),
        np.array(trial, int),
        np.array(gaps, float),
        np.reshape(rows, (-1, len(LAGS))),
    )


def matched(a, b):
    """Mean difference a - b with the same mix of gaps before the flash."""
    total, weight = 0, 0
    for slot in {s for s, _ in a} & {s for s, _ in b}:
        one = [v for s, v in a if s == slot]
        two = [v for s, v in b if s == slot]
        n = min(len(one), len(two))
        total = total + n * (np.mean(one, 0) - np.mean(two, 0))
        weight += n
    return total / weight


def rise_time(curve):
    """First time after onset at half of the largest 0-60 ms response."""
    k = np.ones(5) / 5
    smooth = np.apply_along_axis(np.convolve, -1, np.asarray(curve), k, "same")
    post = smooth[..., (LAGS >= 0) & (LAGS < 60)]
    return (post >= post.max(-1, keepdims=True) / 2).argmax(-1)


def null_rates(trials, y, rng):
    """Simulate identical in-port and post-exit kernels, real trial noise."""
    x, _ = design(trials, 20, [50])
    keep = np.r_[0 : 3 * 10, x.shape[2] - 2, x.shape[2] - 1]
    x = x[:, :, keep]
    z = np.asarray(y)[:, USE]
    xm, zm = x.mean(0), z.mean(0)
    a = (x - xm).reshape(-1, x.shape[2])
    beta = np.linalg.solve(a.T @ a + 10 * np.eye(a.shape[1]), a.T @ (z - zm).ravel())
    fit = zm + (x - xm) @ beta
    out = np.asarray(y).copy()
    out[:, USE] = fit + (z - fit)[rng.permutation(len(z))]
    return out


def main(n_boot=2000, n_null=40):
    data = list(map(json.loads, (ROOT / "exit_flash.jsonl").read_text().splitlines()))
    with gzip.open(ROOT / "exit_flash_1ms.jsonl.gz", "rt") as file:
        fine = list(map(json.loads, file))
    for a, b in zip(data, fine, strict=True):
        assert a[:3] == b[:3]
        binned = 10 * np.reshape(b[3], (len(b[2]), -1, 10)).mean(2)
        np.testing.assert_allclose(binned, a[3], atol=1e-6)
    mice = sorted({r[0] for r in data})
    rng = np.random.default_rng(417)
    report = dict(mice=mice, lags=LAGS.tolist(), isolated={}, null={})
    for gap in GAPS:
        curves = {m: {p: [] for p in PERIODS} for m in mice}
        counts = {m: {p: [] for p in PERIODS} for m in mice}
        prior = {m: {p: [] for p in PERIODS} for m in mice}
        boot = {m: {p: [] for p in PERIODS} for m in mice}
        pool = {m: {"port": [], "exit": []} for m in mice}
        for m, _, trials, y in fine:
            onset, trial, before, resp = isolated(trials, y, gap)
            slot = np.minimum(np.rint(before / 40), 9)
            for p, k in (("port", onset < 0), ("exit", onset >= 0)):
                pool[m][p].extend(zip(slot[k], resp[k], strict=True))
            w = np.array(
                [
                    np.bincount(
                        rng.integers(len(trials), size=len(trials)),
                        minlength=len(trials),
                    )
                    for _ in range(n_boot)
                ]
            )[:, trial]
            for p, (lo, hi) in PERIODS.items():
                k = (onset >= lo) & (onset < hi)
                counts[m][p].append(int(k.sum()))
                if k.sum() < 3:
                    continue
                curves[m][p].append(resp[k].mean(0))
                prior[m][p].append(float(np.median(before[k])))
                with np.errstate(invalid="ignore"):
                    boot[m][p].append(w[:, k] @ resp[k] / w[:, k].sum(1)[:, None])
        mean = {p: np.array([np.mean(curves[m][p], 0) for m in mice]) for p in PERIODS}
        bs = {p: np.array([np.nanmean(boot[m][p], 0) for m in mice]) for p in PERIODS}
        shift = index(mean["exit"]) - index(mean["port"])
        bshift = index(bs["exit"]) - index(bs["port"])
        report["isolated"][str(gap)] = dict(
            counts=counts,
            prior_gap=prior,
            curves={p: v.tolist() for p, v in mean.items()},
            curve_ci={
                p: np.percentile(v, [2.5, 97.5], 1).tolist() for p, v in bs.items()
            },
            rise_ms={p: rise_time(v).tolist() for p, v in mean.items()},
            rise_ci={
                p: np.percentile(rise_time(v), [2.5, 97.5], 1).T.tolist()
                for p, v in bs.items()
            },
            shift=summary(shift.tolist()),
            rise_change=summary(
                (rise_time(mean["exit"]) - rise_time(mean["port"])).tolist()
            ),
            rise_change_ci=np.percentile(
                rise_time(bs["exit"]) - rise_time(bs["port"]), [2.5, 97.5], 1
            ).T.tolist(),
            control_ci=np.percentile(
                index(bs["port_second"]) - index(bs["port_first"]), [2.5, 97.5], 1
            ).T.tolist(),
            shift_ci=np.percentile(bshift, [2.5, 97.5], 1).T.tolist(),
            early=summary(window(mean["exit"] - mean["port"], 20).tolist()),
            late=summary(window(mean["exit"] - mean["port"], 60).tolist()),
            gap_matched=summary(
                [index(matched(pool[m]["exit"], pool[m]["port"])) for m in mice]
            ),
            by_time={
                p: summary((index(mean[p]) - index(mean["port"])).tolist())
                for p in PERIODS
                if p.startswith("exit_")
            },
            control=summary(
                (index(mean["port_second"]) - index(mean["port_first"])).tolist()
            ),
        )

    def kernels(rates):
        out = [
            fit_session(m, d, t, r)["kernel"]
            for (m, d, t, _), r in zip(data, rates, strict=True)
        ]
        return np.array(
            [np.mean([k for k, r in zip(out, data) if r[0] == m], 0) for m in mice]
        )

    # Kernels have 20 ms bins: bin 1 is 20-40 ms and bin 3 is 60-80 ms.
    real = kernels([r[3] for r in data])
    real = real[:, 1] - real[:, 3]
    null = [
        kernels([null_rates(t, y, rng) for _, _, t, y in data]) for _ in range(n_null)
    ]
    null = np.array(null)[:, :, 1] - np.array(null)[:, :, 3]
    report["null"] = dict(
        model=summary(real.tolist()), simulated=null.tolist(), n=n_null
    )
    (ROOT / "exit_controls.json").write_text(
        json.dumps(report, default=lambda v: np.asarray(v).tolist())
    )
    show(report)
    plot(report)


def show(report):
    for gap, r in report["isolated"].items():
        print(
            "gap",
            gap,
            {m: {p: sum(c) for p, c in v.items()} for m, v in r["counts"].items()},
        )
        for k in ("shift", "early", "late", "control", "rise_change", "gap_matched"):
            print(
                "  ",
                k,
                np.round(r[k]["mice"], 3),
                round(r[k]["mean"], 3),
                np.round(r[k]["ci"], 3),
                round(r[k]["p"], 4),
            )
        for p, v in r["by_time"].items():
            print("  ", p, np.round(v["mice"], 3), round(v["p"], 4))
        print("   shift ci", np.round(r["shift_ci"], 3).tolist())
        for p in ("port", "exit"):
            print("  ", p, "rise", r["rise_ms"][p], r["rise_ci"][p])
            print(np.round(np.reshape(r["curves"][p], (4, -1, 5)).mean(2), 2))
    null = np.array(report["null"]["simulated"])
    print("model", np.round(report["null"]["model"]["mice"], 3))
    print("null 95%", np.percentile(null, [2.5, 97.5], 0).round(3).tolist())


def plot(report):
    import matplotlib.pyplot as plt

    from thesis.plotting import (
        OBSERVED_COLOR,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        save_figure,
    )

    colors = dict(port=PORT, exit=EXIT)
    res, wide = report["isolated"]["100"], report["isolated"]["140"]
    smooth = np.ones(5) / 5

    def points(ax, x, values, ci, color):
        for j, (m, v) in enumerate(zip(report["mice"], values, strict=True)):
            at = x + (j - 1.5) * 0.15
            if ci is not None:
                ax.vlines(at, *ci[j], color=color, lw=1.5)
            ax.plot(at, v, mouse_marker(m), mfc="white", mec=color, mew=1.6, ms=8)

    with plt.rc_context(SLIDE_STYLE):
        fig = plt.figure(figsize=(13, 7.8))
        top = fig.add_gridspec(1, 4, top=0.94, bottom=0.6, left=0.07, right=0.99)
        low = fig.add_gridspec(
            1,
            3,
            top=0.42,
            bottom=0.1,
            left=0.07,
            right=0.99,
            wspace=0.45,
            width_ratios=[1, 1.5, 1.1],
        )
        traces = top.subplots(sharex=True, sharey=True)
        for j, (ax, mouse) in enumerate(zip(traces, report["mice"], strict=True)):
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.axvline(0, color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
            for p, color in colors.items():
                y, lo, hi = (
                    np.convolve(v, smooth, "same")[2:-2]
                    for v in (res["curves"][p][j], *np.array(res["curve_ci"][p])[:, j])
                )
                ax.fill_between(LAGS[2:-2], lo, hi, color=color, alpha=0.2, lw=0)
                ax.plot(LAGS[2:-2], y, color=color, lw=2.2)
            ax.set_title(mouse, pad=8)
            ax.set(xlim=(-20, 120), xticks=[0, 50, 100], xlabel="time from flash (ms)")
        traces[0].set_ylabel("firing above no-flash\ntrials (÷ mean rate)")
        for k, (label, color) in enumerate(
            zip(["in-port", "post-exit"], colors.values())
        ):
            traces[0].text(
                0.97,
                0.97 - 0.12 * k,
                label,
                color=color,
                ha="right",
                va="top",
                transform=traces[0].transAxes,
            )
        b, c, d = low.subplots()
        for j in range(4):
            b.plot(
                np.arange(2) + (j - 1.5) * 0.15,
                [res["rise_ms"][p][j] for p in colors],
                color=REFERENCE_COLOR,
                lw=0.9,
                zorder=0,
            )
        for x, (p, color) in enumerate(colors.items()):
            points(b, x, res["rise_ms"][p], res["rise_ci"][p], color)
        b.set_xticks([0, 1], ["in-port", "post-exit"])
        b.set(
            xlim=(-0.45, 1.45), ylim=(0, None), ylabel="time to half of the peak (ms)"
        )
        for ax in (c, d):
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        points(c, 0, res["control"]["mice"], res["control_ci"], OBSERVED_COLOR)
        points(c, 1, res["shift"]["mice"], res["shift_ci"], OBSERVED_COLOR)
        points(c, 2, wide["shift"]["mice"], wide["shift_ci"], OBSERVED_COLOR)
        c.set_xticks(
            range(3),
            [
                "late minus early\nin-port flashes",
                "post-exit\nminus in-port",
                "the same,\ngaps ≥ 160 ms",
            ],
        )
        c.set(
            xlim=(-0.45, 2.45),
            ylabel="change of early minus late\nresponse (÷ mean rate)",
        )
        null = np.array(report["null"]["simulated"])
        points(d, 0, null.mean(0), np.percentile(null, [2.5, 97.5], 0).T, "0.5")
        points(d, 1, report["null"]["model"]["mice"], None, OBSERVED_COLOR)
        d.set_xticks([0, 1], ["simulated,\none kernel", "recorded"])
        d.set(
            xlim=(-0.45, 1.45),
            ylabel="change of early minus late\nkernel (÷ mean rate)",
        )
        label_panels([traces[0], b, c, d], x=-0.27, y=1.04, size=17)
        save_figure(fig, Path("figures/exit_controls"))


if __name__ == "__main__":
    main()
