"""When does the early flash response appear: before or after the center exit?

If a new view of the LED panel causes the early post-exit peak, flashes before
the exit must not show it. Comparison: the response 20-40 ms after isolated
flashes (rule and no-flash baseline of exit_controls, gaps of >=120 ms on both
sides, train-first flashes excluded) against the time of the flash from the
exit, now with the flashes in the last 120 ms before the exit. The reference is
the in-port flashes at -560 to -120 ms. All 30 sessions, stable units of both
signs, >=2 Hz, divided by the unit mean rate.

A flash at -80 to -40 ms has its 20-40 ms response before the port sensor sees
the exit. The head can leave before that, so a second test keeps only flashes
whose response ends before the movement onset found in the bottom-view video
(21 sessions of 3 mice, all trials, the detection of flash_onset, which differs
from the trunk onset of a pose model by about 50 ms).

The time of the change is the midpoint of a sigmoid fit to the single flashes
of a mouse. Intervals resample trials within session; tests use the 4 mice.
Inputs in results/: exit_flash_1ms.jsonl.gz, and emergence_frames.jsonl and
emergence_motion.jsonl (movement_video frames, decode and motion for every
trial of exit_flash, not only those of flash_onset).
"""

import gzip
import json
from pathlib import Path

import numpy as np

from thesis.ephys.analyses.glm.exit_controls import (
    EXIT,
    GAPS,
    LAGS,
    PORT,
    isolated,
    window,
)
from thesis.ephys.analyses.glm.flash_onset import detect
from thesis.ephys.analyses.glm.flash_speed import summary
from thesis.plotting import (
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    mouse_marker,
    save_figure,
)

ROOT = Path("results")
BINS = np.arange(-400, 161, 40)
WINDOWS = {
    "reference": (-560, -120),
    "-120 to -80": (-120, -80),
    "-80 to -40": (-80, -40),
    "-40 to 0": (-40, 0),
    "0 to 40": (0, 40),
    "40 to 180": (40, 180),
}
MIDPOINTS = np.arange(-120, 101, 5)
WIDTHS = np.array([2, 5, 10, 20, 40])


def midpoint(x, y, w):
    """Weighted least-squares sigmoid; return the midpoint and the width."""
    best = (np.inf, np.nan, np.nan)
    for width in WIDTHS:
        for mid in MIDPOINTS:
            s = 1 / (1 + np.exp(-np.clip((x - mid) / width, -50, 50)))
            ms, my = np.average(s, weights=w), np.average(y, weights=w)
            cov = np.sum(w * (s - ms) * (y - my))
            var = np.sum(w * (s - ms) ** 2)
            if var <= 0 or cov <= 0:
                continue
            loss = np.sum(w * (y - my) ** 2) - cov**2 / var
            if loss < best[0]:
                best = (loss, mid, width)
    return best[1:]


def movement_onsets(trials):
    """Return the movement onset from exit (ms) per trial, and mean speed."""
    out, speed = {}, {}
    with (
        (ROOT / "emergence_frames.jsonl").open() as frames,
        (ROOT / "emergence_motion.jsonl").open() as motion,
    ):
        for a, b in zip(map(json.loads, frames), map(json.loads, motion), strict=True):
            assert a[:2] == b[:2]
            t, v = np.array(a[5])[:, 1:-1] * 1000, np.array(b[2], float)
            numbers = [str(r["trial"]) for r in trials[a[0], a[1]]]
            assert t.shape == v.shape[:2] and len(numbers) == len(t)
            onset, _ = detect(t, v[:, :, 1])
            out[a[0], a[1]] = dict(zip(numbers, onset, strict=True))
            scale = np.nanmedian(v[:, (t.mean(0) > 25), 1])
            speed.setdefault(a[0], []).append(np.nanmean(v[:, :, 1], 0) / scale)
    return out, {
        m: (t.mean(0).tolist(), np.mean(v, 0).tolist()) for m, v in speed.items()
    }


def main(n_boot=1000):
    with gzip.open(ROOT / "exit_flash_1ms.jsonl.gz", "rt") as file:
        data = list(map(json.loads, file))
    onsets, movement = movement_onsets({(r[0], r[1]): r[2] for r in data})
    rng = np.random.default_rng(417)
    mice = sorted({r[0] for r in data})
    parts = {m: [] for m in mice}
    for m, d, trials, y in data:
        x, trial, _, resp = isolated(trials, y, GAPS[0], crossing=True)
        if not len(x):
            continue
        move = onsets.get((m, d), {})
        move = np.array([move.get(str(trials[i]["trial"]), np.nan) for i in trial])
        draws = rng.multinomial(
            len(trials), np.full(len(trials), 1 / len(trials)), n_boot
        )
        parts[m].append((x, resp, move, draws[:, trial]))
    report = dict(mice=mice, bins=BINS.tolist(), results={})
    for m in mice:
        x, resp, move = (np.concatenate([p[i] for p in parts[m]]) for i in range(3))
        w = np.concatenate([p[3] for p in parts[m]], axis=1)
        early, late = window(resp, 20), window(resp, 60)

        def stat(mask, v, w=w):
            """Return count, mean and its bootstrap samples."""
            with np.errstate(invalid="ignore"):
                boot = w[:, mask] @ v[mask] / w[:, mask].sum(1)
            return (
                int(mask.sum()),
                float(v[mask].mean()) if mask.any() else np.nan,
                boot,
            )

        def row(s):
            return [s[0], s[1], *np.nanpercentile(s[2], [2.5, 97.5])]

        r = report["results"][m] = dict(
            curve=[], windows={}, change={}, late={}, moving={}
        )
        for a, b in zip(BINS[:-1], BINS[1:], strict=True):
            r["curve"].append(row(stat((x >= a) & (x < b), early)))
        masks = {k: (x >= a) & (x < b) for k, (a, b) in WINDOWS.items()}
        ref = stat(masks["reference"], early)
        for k, mask in masks.items():
            s = stat(mask, early)
            r["windows"][k] = row(s)
            r["late"][k] = row(stat(mask, late))
            r["change"][k] = row((s[0], s[1] - ref[1], s[2] - ref[2]))
        near = (x >= -120) & (x < 0) & np.isfinite(move)
        for k, mask in {
            "response ends before movement": near & (x + 40 <= move),
            "movement starts during": near & (x + 40 > move) & (x < move),
            "movement before the flash": near & (x >= move),
        }.items():
            s = stat(mask, early)
            if s[0] >= 5:
                r["moving"][k] = [
                    *row(s),
                    *row((s[0], s[1] - ref[1], s[2] - ref[2]))[1:],
                    float(np.median(x[mask])),
                ]
        # Joint fit over the same flashes: time from exit, and movement started
        # before the flash. Each coefficient holds the other one constant.
        if near.sum() >= 20:
            started = (x[near] >= move[near]).astype(float)
            design = np.column_stack([np.ones(near.sum()), x[near] / 40, started])

            def fit(v, design=design, near=near, early=early):
                a = design * v[:, None]
                return np.linalg.lstsq(a.T @ design, a.T @ early[near], rcond=None)[0]

            beta = fit(np.ones(near.sum()))
            boot = np.array([fit(v) for v in w[:, near]])
            for i, k in ((1, "per 40 ms closer to exit"), (2, "movement started")):
                r.setdefault("joint", {})[k] = [
                    float(beta[i]),
                    *np.percentile(boot[:, i], [2.5, 97.5]),
                ]
        own = np.array([v for k, o in onsets.items() if k[0] == m for v in o.values()])
        r["onset"] = (
            np.nanpercentile(own, [10, 25, 50, 75, 90]).tolist() if len(own) else []
        )
        r["speed"] = movement.get(m)
        for k, (a, b) in {
            "port": (-560, -120),
            "before": (-40, 0),
            "exit": (0, 180),
        }.items():
            mask = (x >= a) & (x < b)
            boot = w[:, mask] @ resp[mask] / w[:, mask].sum(1)[:, None]
            r.setdefault("trace", {})[k] = [
                resp[mask].mean(0).tolist(),
                *np.percentile(boot, [2.5, 97.5], 0).tolist(),
            ]
        mid, width = midpoint(x, early, np.ones(len(x)))
        boot = [midpoint(x, early, v)[0] for v in w[:300]]
        r["midpoint"] = [float(mid), *np.nanpercentile(boot, [2.5, 97.5]), float(width)]
    res = report["results"]
    report["tests"] = {
        k: summary([res[m]["change"][k][1] for m in mice])
        for k in WINDOWS
        if k != "reference"
    }
    report["midpoint"] = summary([res[m]["midpoint"][0] for m in mice])
    (ROOT / "exit_emergence.json").write_text(
        json.dumps(report, default=lambda v: np.asarray(v).tolist())
    )
    for m in mice:
        print(
            m,
            "midpoint",
            np.round(res[m]["midpoint"], 1),
            "onset",
            np.round(res[m]["onset"]),
        )
        for part in ("windows", "change", "late", "moving", "joint"):
            for k, v in res[m].get(part, {}).items():
                print("  ", part, k, np.round(v, 2))
        print(
            "   curve",
            [(int(b), c[0], round(c[1], 2)) for b, c in zip(BINS, res[m]["curve"])],
        )
    for k, v in report["tests"].items():
        print(
            k,
            np.round(v["mice"], 2),
            round(v["mean"], 2),
            np.round(v["ci"], 2),
            round(v["p"], 4),
        )
    v = report["midpoint"]
    print("midpoint", v["mice"], v["mean"], np.round(v["ci"], 1))
    plot(report)


def plot(report):
    import matplotlib.pyplot as plt

    centers = BINS[:-1] + 20
    smooth = np.ones(5) / 5
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(3, 4, figsize=(14, 11), sharey="row")
        fig.subplots_adjust(hspace=0.42, wspace=0.14)
        for j, m in enumerate(report["mice"]):
            r, ax = report["results"][m], axes[0, j]
            marker = mouse_marker(m)
            ref = r["windows"]["reference"]
            ax.axhspan(ref[2], ref[3], color=OBSERVED_COLOR, alpha=0.12, lw=0)
            ax.axvline(0, color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
            for x, (n, v, a, b) in zip(centers, r["curve"], strict=True):
                ax.vlines(x, a, b, color=OBSERVED_COLOR, lw=1.4)
                ax.plot(x, v, marker, mfc="white", mec=OBSERVED_COLOR, mew=1.5, ms=6.5)
            if r["onset"]:
                ax.hlines(-0.3, *r["onset"][1:4:2], color=OBSERVED_COLOR, lw=2)
                ax.plot(r["onset"][2], -0.3, "|", color=OBSERVED_COLOR, ms=10, mew=2)
            ax.set_title(m, pad=8)
            ax.set(
                xlim=(-400, 170),
                xticks=[-400, -200, 0],
                xlabel="flash time from exit (ms)",
            )

            ax = axes[1, j]
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            ax.axvline(0, color=REFERENCE_COLOR, lw=1, ls="--", zorder=0)
            for k, c, ls in [
                ("port", PORT, "-"),
                ("before", PORT, (0, (2, 1))),
                ("exit", EXIT, "-"),
            ]:
                y, a, b = (np.convolve(v, smooth, "same")[2:-2] for v in r["trace"][k])
                ax.fill_between(LAGS[2:-2], a, b, color=c, alpha=0.18, lw=0)
                ax.plot(LAGS[2:-2], y, color=c, lw=2.2, ls=ls)
            ax.set(xlim=(-20, 120), xticks=[0, 50, 100], xlabel="time from flash (ms)")

            ax = axes[2, j]
            names = [
                "in-port",
                "response ends before movement",
                "movement starts during",
                "movement before the flash",
            ]
            ax.set_xticks(
                range(4), ["earlier\nin-port", "before", "across", "after"], fontsize=11
            )
            ax.set_xlim(-0.5, 3.5)
            if not r["moving"]:
                ax.text(0.5, 0.5, "no video", transform=ax.transAxes, ha="center")
                continue
            ax.axhspan(ref[2], ref[3], color=OBSERVED_COLOR, alpha=0.12, lw=0)
            for i, k in enumerate(names):
                if i and k not in r["moving"]:
                    continue
                n, v, a, b = ref if not i else r["moving"][k][:4]
                ax.vlines(i, a, b, color=OBSERVED_COLOR, lw=1.8)
                ax.plot(i, v, marker, mfc="white", mec=OBSERVED_COLOR, mew=1.6, ms=9)
                ax.text(i, b + 0.05, n, ha="center", fontsize=12)
            ax.set_xlabel("response relative to\nmovement onset")
        axes[2, 0].margins(y=0.1)
        label = "response 20-40 ms\nafter flash (÷ mean rate)"
        axes[0, 0].set_ylabel(label)
        axes[1, 0].set_ylabel("firing above no-flash\ntrials (÷ mean rate)")
        axes[2, 0].set_ylabel(label)
        axes[0, 1].text(
            -95, -0.3, "movement onset", ha="right", va="center", fontsize=12
        )
        for k, c, y in [
            ("in-port: solid", PORT, 0.97),
            ("last 40 ms before\nexit: dashed", PORT, 0.86),
            ("post-exit", EXIT, 0.64),
        ]:
            axes[1, 0].text(
                0.98,
                y,
                k,
                color=c,
                ha="right",
                va="top",
                transform=axes[1, 0].transAxes,
            )
        axes[0, 0].text(
            0.04,
            0.95,
            "band: earlier\nin-port flashes",
            va="top",
            fontsize=12,
            transform=axes[0, 0].transAxes,
        )
        label_panels(axes[:, 0], x=-0.3, y=1.03, size=17)
        save_figure(fig, Path("figures/exit_emergence"))


if __name__ == "__main__":
    main()
