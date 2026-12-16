"""Does V1 flash response track bottom-view movement speed or time from exit?

As flash_overlap: completed, nonoverlapping trials, quality-1 stable units of
both signs >=2 Hz after fit exclusions. Post-exit flashes with preceding IFI
40/80/120 ms, recorded flash pulses, full window before choice.
Response is mean unit-normalized firing at 30–120 ms minus local −40–0 ms.
Require validated bottom video and reliable foreground feature tracks.
Within session, condition on the exact surrounding flash pattern from −160
through +80 ms. Fit continuous time and feature speed (−40 to +40 ms) jointly
and separately on identical observations. Report per 100 ms and per session
SD of speed. Check pre-flash speed, centroid speed, and nonlinear time.
Average sessions per mouse, then mice. Two-sided t intervals use mouse means.
No inference assumes independent flashes, units, or sessions within mouse.
Cross-validation holds out trials in five folds with ten random partitions.
Error reduction uses the pattern-only test squared error as denominator.
Input: flash_video speed output in results/speed_roi.jsonl plus flash_overlap inputs.
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

from thesis.ephys.analyses.glm.flash_exit_time import (
    ROOT,
    load_sessions,
    regress,
    within,
)
from thesis.ephys.analyses.glm.flash_overlap import neighbors


def held_out(x, idx, t, z, y):
    """Predict trials held out together. Use only patterns seen in training."""
    trials, inv = np.unique(x[:, 0], return_inverse=True)
    design = np.column_stack([t, z, y, t**2, z**2])
    rng = np.random.default_rng(417)
    errors = np.zeros(7)
    n = 0
    for _ in range(10):
        folds = (rng.permutation(len(trials)) % 5)[inv]
        for k in range(5):
            train = folds != k
            count = np.bincount(idx[train], minlength=idx.max() + 1)
            test = (~train) & (count[idx] > 0)
            sums = np.zeros((len(count), design.shape[1]))
            np.add.at(sums, idx[train], design[train])
            centered = design - (sums / np.maximum(count[:, None], 1))[idx]
            n += test.sum()
            errors[0] += np.sum(centered[test, 2] ** 2)
            for j, cols in enumerate(
                ([0], [1], [0, 1], [0, 3], [1, 4], [0, 1, 3, 4]), 1
            ):
                beta = regress(centered[train][:, cols], centered[train, 2])
                errors[j] += np.sum(
                    (centered[test, 2] - centered[test][:, cols] @ beta) ** 2
                )
    return dict(
        cv_advantage_time=100 * (errors[2] - errors[1]) / errors[0],
        cv_time=100 * (1 - errors[1] / errors[0]),
        cv_speed=100 * (1 - errors[2] / errors[0]),
        cv_joint=100 * (1 - errors[3] / errors[0]),
        cv_add_speed=100 * (errors[1] - errors[3]) / errors[0],
        cv_add_time=100 * (errors[2] - errors[3]) / errors[0],
        cv_quad_add_speed=100 * (errors[4] - errors[6]) / errors[0],
        cv_quad_add_time=100 * (errors[5] - errors[6]) / errors[0],
        cv_fraction=n / (10 * len(t)),
    )


def fit(e, pattern, speed):
    valid = np.isfinite(speed)
    s = speed[valid]
    x = e[valid]
    t = x[:, 3] / 100
    z = (s - s.mean()) / s.std()
    y = x[:, 7] - x[:, 6]
    _, idx, n = np.unique(
        pattern[valid], axis=0, return_inverse=True, return_counts=True
    )
    data = within(
        np.column_stack(
            (t, z, y, x[:, 6:8], np.maximum(t[:, None] - [0.8, 1.6, 2.4], 0), z**2)
        ),
        idx,
    )
    predictors = data[:, :2]
    b = regress(predictors, data[:, 2:5])
    time_only = regress(data[:, [0]], data[:, 2])[0]
    speed_only = regress(data[:, [1]], data[:, 2])[0]
    flex = regress(data[:, [0, 1, 5, 6, 7]], data[:, 2])[1]
    quad = regress(data[:, [0, 1, 8]], data[:, 2])
    # SDs before matching give both partial coefficients common units.
    return dict(
        **held_out(x, idx, t, z, y),
        n=len(s),
        repeated=int((n[idx] > 1).sum()),
        speed_mean=s.mean(),
        speed_sd=s.std(),
        corr=np.corrcoef(predictors.T)[0, 1],
        time_only=time_only,
        speed_only=speed_only,
        time=b[0, 0],
        speed=b[1, 0],
        change=b[0, 0] - time_only,
        time_std=b[0, 0] * t.std(),
        time_only_std=time_only * t.std(),
        speed_flex=flex,
        time_quad=quad[0],
        speed_quad=quad[2],
        time_pre=b[0, 1],
        time_post=b[0, 2],
        speed_pre=b[1, 1],
        speed_post=b[1, 2],
    )


def summary(values):
    mean = np.mean(values)
    se = stats.sem(values)
    return dict(
        mice=values,
        mean=mean,
        ci=stats.t.interval(0.95, len(values) - 1, loc=mean, scale=se),
        p=stats.ttest_1samp(values, 0).pvalue,
    )


def main():
    sessions = load_sessions()
    trains = {
        (m, d): t
        for m, d, t in map(
            json.loads, (ROOT / "flash_trains.jsonl").read_text().splitlines()
        )
    }
    videos = {
        (r[0], r[1])
        for r in map(json.loads, (ROOT / "speed_frames.jsonl").read_text().splitlines())
        if len(r) == 6
    }
    rows = []
    checks = {}
    for m, d, motion, dlc in map(
        json.loads, (ROOT / "speed_roi.jsonl").read_text().splitlines()
    ):
        videos.remove((m, d))
        e = sessions[m, d]
        v = np.array(motion)
        assert v.shape == (len(e), 4, 2)
        features = v[:, 1:3, 0].mean(1)
        for part, pose in dlc.items():
            good = np.isfinite(features) & np.isfinite(pose)
            if good.sum() < 20:
                continue
            checks[part] = dict(
                n=int(good.sum()),
                rho=stats.spearmanr(features[good], np.array(pose)[good]).statistic,
            )
            # Association within 40-ms time bins checks shared exit timing.
            a = within(
                np.column_stack([features[good], np.array(pose)[good]]),
                e[good, 3] // 40,
            )
            checks[part]["within_bin_rho"] = stats.spearmanr(*a.T).statistic
        pattern = neighbors(e, trains[m, d])[:, 2:]
        methods = dict(
            center=features, before=v[:, :2, 0].mean(1), centroid=v[:, 1:3, 1].mean(1)
        )
        rows.append(
            dict(
                mouse=m,
                date=d,
                total=len(e),
                fits={k: fit(e, pattern, s) for k, s in methods.items()},
            )
        )
    if videos:
        raise ValueError(videos)
    mice = sorted({r["mouse"] for r in rows})
    results = {
        k: {
            name: summary(
                [
                    np.mean([r["fits"][k][name] for r in rows if r["mouse"] == m])
                    for m in mice
                ]
            )
            for name in rows[0]["fits"][k]
            if name not in ("n", "repeated")
        }
        for k in rows[0]["fits"]
    }
    report = dict(mice=mice, validation=checks, results=results, sessions=rows)
    (ROOT / "flash_speed.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    plot(report)


def plot(report):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 10,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.75))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.84, wspace=0.43)
    s = report["results"]["center"]
    for ax, letter, title, keys, ticks, ylabel in zip(
        axes,
        "abc",
        ["Time since exit", "Video speed", "Held-out trials"],
        [
            ("time_only", "time"),
            ("speed_only", "speed"),
            ("cv_add_time", "cv_add_speed"),
        ],
        [
            ["Time alone", "+ speed"],
            ["Speed alone", "+ time"],
            ["Add time", "Add speed"],
        ],
        [
            "Response change per 100 ms",
            "Response change per SD",
            "Error reduction (percentage points)",
        ],
        strict=True,
    ):
        ax.text(-0.20, 1.1, letter, weight="bold", fontsize=15, transform=ax.transAxes)
        ax.text(0, 1.1, title, weight="bold", transform=ax.transAxes)
        ax.axhline(0, color=".7", lw=0.8)
        for i, marker in enumerate(["s", "^", "D"]):
            y = [s[k]["mice"][i] for k in keys]
            ax.plot(
                np.array([0, 1]) + (i - 1) * 0.067,
                y,
                color="#0072B2",
                lw=1,
                marker=marker,
                ms=5,
                alpha=0.85,
            )
        for i, k in enumerate(keys):
            ax.plot([i + 0.21] * 2, s[k]["ci"], color="black", lw=1.3)
            ax.plot(i + 0.21, s[k]["mean"], "ko", ms=5)
        ax.set(
            xticks=[0.075, 1.075], xticklabels=ticks, xlim=(-0.23, 1.4), ylabel=ylabel
        )
        ax.margins(y=0.11)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/flash_speed.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
