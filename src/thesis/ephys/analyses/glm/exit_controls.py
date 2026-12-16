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
from thesis.plotting import mouse_marker

ROOT = Path("results")
LAGS = np.arange(-20, 120)  # 1 ms bins
PORT, EXIT = "#D55E00", "#009E73"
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

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 11,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    markers = [mouse_marker(m) for m in report["mice"]]
    colors = dict(port=PORT, exit=EXIT)
    names = dict(port="in-port", exit="post-exit")
    res = report["isolated"]["100"]
    fig = plt.figure(figsize=(11, 6.6))
    top = fig.add_gridspec(1, 4, left=0.075, right=0.985, top=0.93, bottom=0.59)
    low = fig.add_gridspec(
        1,
        3,
        left=0.075,
        right=0.985,
        top=0.43,
        bottom=0.12,
        wspace=0.42,
        width_ratios=[1, 1.35, 1],
    )
    keep = LAGS >= -20
    first = None
    for j, mouse in enumerate(report["mice"]):
        ax = fig.add_subplot(top[j], sharex=first, sharey=first)
        first = first or ax
        ax.axhline(0, color=".75", lw=0.8)
        ax.axvline(0, color=".4", lw=0.9, ls="--")
        for p in ("port", "exit"):
            y, lo, hi = (
                np.convolve(v, np.ones(5) / 5, "same")[keep]
                for v in (res["curves"][p][j], *np.array(res["curve_ci"][p])[:, j])
            )
            ax.fill_between(
                LAGS[keep][2:-2], lo[2:-2], hi[2:-2], color=colors[p], alpha=0.2, lw=0
            )
            ax.plot(LAGS[keep][2:-2], y[2:-2], color=colors[p], lw=1.8)
        n = [sum(res["counts"][mouse][p]) for p in ("port", "exit")]
        ax.set_title(mouse, loc="left", size=11, weight="bold")
        ax.text(
            0.98,
            0.93,
            f"{n[0]} flashes",
            color=PORT,
            transform=ax.transAxes,
            ha="right",
            size=9.5,
        )
        ax.text(
            0.98,
            0.84,
            f"{n[1]} flashes",
            color=EXIT,
            transform=ax.transAxes,
            ha="right",
            size=9.5,
        )
        ax.set(xlim=(-20, 120), xticks=[0, 40, 80, 120], xlabel="time from flash (ms)")
        if j:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("response above no-flash trials\n(÷ unit mean rate)")
            ax.text(
                0.42, 0.66, "in-port", color=PORT, transform=ax.transAxes, weight="bold"
            )
            ax.text(
                0.42,
                0.56,
                "post-exit",
                color=EXIT,
                transform=ax.transAxes,
                weight="bold",
            )
            ax.text(-0.3, 1.08, "a", transform=ax.transAxes, weight="bold", size=15)

    def points(ax, x, values, ci, color):
        for j, v in enumerate(values):
            at = x + (j - 1.5) * 0.13
            if ci is not None:
                ax.plot([at, at], ci[j], color=color, lw=1.2)
            ax.plot(at, v, markers[j], color=color, ms=6)

    ax = fig.add_subplot(low[0])
    for x, p in enumerate(("port", "exit")):
        points(ax, x, res["rise_ms"][p], res["rise_ci"][p], colors[p])
    for j in range(4):
        ax.plot(
            np.arange(2) + (j - 1.5) * 0.13,
            [res["rise_ms"][p][j] for p in ("port", "exit")],
            color=".7",
            lw=0.8,
            zorder=0,
        )
    ax.set(
        xticks=[0, 1],
        xlim=(-0.45, 1.45),
        ylim=(0, None),
        ylabel="time to half of peak (ms)",
    )
    ax.set_xticklabels(names.values())
    for tick, c in zip(ax.get_xticklabels(), colors.values(), strict=True):
        tick.set_color(c)
    for j, mouse in enumerate(report["mice"]):
        ax.plot(
            0.06 + 0.5 * (j % 2),
            0.16 - 0.1 * (j // 2),
            markers[j],
            color=".3",
            ms=5,
            transform=ax.transAxes,
        )
        ax.text(
            0.11 + 0.5 * (j % 2),
            0.16 - 0.1 * (j // 2),
            mouse,
            color=".3",
            size=9,
            va="center",
            transform=ax.transAxes,
        )
    ax.text(-0.3, 1.08, "b", transform=ax.transAxes, weight="bold", size=15)

    ax = fig.add_subplot(low[1])
    ax.axhline(0, color=".75", lw=0.8)
    wide = report["isolated"]["140"]
    points(ax, 0, res["control"]["mice"], res["control_ci"], ".55")
    points(ax, 1, res["shift"]["mice"], res["shift_ci"], "k")
    points(ax, 2, wide["shift"]["mice"], wide["shift_ci"], "k")
    ax.set(
        xticks=range(3),
        xlim=(-0.45, 2.45),
        ylabel="change in early − late response\n(÷ unit mean rate)",
    )
    ax.set_xticklabels(
        [
            "second − first half\nin-port",
            "post-exit − in-port\ngaps ≥ 120 ms",
            "post-exit − in-port\ngaps ≥ 160 ms",
        ],
        size=9.5,
    )
    ax.text(-0.22, 1.08, "c", transform=ax.transAxes, weight="bold", size=15)

    ax = fig.add_subplot(low[2])
    ax.axhline(0, color=".75", lw=0.8)
    null = np.array(report["null"]["simulated"])
    points(ax, 0, null.mean(0), np.percentile(null, [2.5, 97.5], 0).T, ".55")
    points(ax, 1, report["null"]["model"]["mice"], None, "k")
    ax.set(xticks=[0, 1], xlim=(-0.45, 1.45), ylabel="change in early − late kernel")
    ax.set_xticklabels(
        ["simulation with\none flash kernel", "recorded\ndata"], size=9.5
    )
    ax.text(-0.3, 1.08, "d", transform=ax.transAxes, weight="bold", size=15)
    fig.savefig("figures/exit_controls.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
