"""Do flash responses align better to video movement onset or center exit?

Take the camera-valid flash_speed sessions and completed nonoverlapping trials
with eligible post-exit flashes. Include preceding flashes, even when their
response crosses exit. Require preceding IFI 40/80/120 ms, recorded flash
pulses, and a complete pre-choice window. Use stable quality-1 units >=2 Hz
of both signs after fit exclusions. Each response averages 30–120 ms firing
minus −40–0 ms firing divided by each unit's mean.
Detect sustained center-port motion in bottom video without neural activity.
Exit locates the search window. Drop trials without a qualifying crossing.
Compare identical flashes from −300 to +300 ms of exit using piecewise linear
curves and exact −160 through +80 ms flash patterns. Hold out whole trials.
Average sessions within mouse, then mice. Paired t intervals use mouse means.
Inputs from movement_video and flash_context --onset-extract, in results/.
"""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from thesis.ephys.analyses.glm.flash_exit_time import ROOT, load_sessions, within
from thesis.ephys.analyses.glm.flash_overlap import neighbors
from thesis.ephys.analyses.glm.flash_speed import summary


def detect(t, v, fraction=0.4):
    """First sustained rise above a session threshold after a quiet interval."""
    signal = median_filter(v, size=(1, 3), mode="nearest")
    low = np.nanmedian(signal[(t >= -250) & (t < -100)])
    high = np.nanmedian(signal[(t >= 25) & (t < 175)])
    if high <= low:
        raise ValueError((low, high))
    threshold = low + fraction * (high - low)
    above = signal > threshold
    # At least 5 of 6 samples below, then at least 5 of 6 above (75 ms).
    runs = np.lib.stride_tricks.sliding_window_view(above, 6, axis=1).sum(-1)
    ok = (runs[:, :-6] <= 1) & (runs[:, 6:] >= 5) & above[:, 6:-5] & ~above[:, 5:-6]
    ok &= (t[:, 6:-5] >= -250) & (t[:, 6:-5] <= 175)
    ok &= np.isfinite(np.lib.stride_tricks.sliding_window_view(v, 12, axis=1)).all(-1)
    j = ok.argmax(1) + 6
    return np.where(ok.any(1), t[np.arange(len(t)), j], np.nan), threshold


def read(name):
    return list(map(json.loads, (ROOT / f"{name}.jsonl").read_text().splitlines()))


def video_data():
    targets = json.loads((ROOT / "onset_targets.json").read_text())
    frames = {
        (m, d): np.array(t)[:, 1:-1] * 1000 for m, d, _, _, _, t in read("onset_frames")
    }
    motion = {(m, d): (np.asarray(v), pose) for m, d, v, pose in read("onset_motion")}
    for m, d, trials in targets:
        t = frames[m, d]
        v, pose = motion[m, d]
        assert t.shape == v.shape[:2] and len(trials) == len(t)
        yield (m, d), np.array(list(trials), int), t, v, pose


GRID = np.arange(-225, 226, 75)


def basis(t):
    # Piecewise-linear interpolation, flat tails. Drop one basis column
    # because pattern intercepts already span the constant.
    return np.maximum(1 - abs(np.clip(t, -225, 225)[:, None] - GRID) / 75, 0)[:, 1:]


def compare(e, p, ids, onsets, both=False):
    lookup = dict(zip(ids, onsets, strict=True))
    lag = np.array([lookup[i] for i in e[:, 0]])
    select = np.isfinite(lag) & (abs(e[:, 3]) <= 300)
    if both:
        select &= abs(e[:, 3] - lag) <= 300
    x = e[select]
    offsets = lag[select]
    _, group = np.unique(p[select], axis=0, return_inverse=True)
    trials, inv = np.unique(x[:, 0], return_inverse=True)
    t = x[:, 3]
    y = x[:, 7] - x[:, 6]
    models = [basis(t), basis(t - offsets)]
    design = np.column_stack([y, *models])
    centered = within(design, group)

    def fit(a, b):
        return np.linalg.lstsq(a, b, rcond=1e-8)[0]

    # Center fitted curves on the same observed mean response.
    curves = []
    for a in models:
        beta = fit(within(a, group), centered[:, 0])
        curves.append(y.mean() + (basis(GRID) - a.mean(0)) @ beta)
    rng = np.random.default_rng(417)
    err = np.zeros(3)
    n = 0
    for _ in range(10):
        folds = (rng.permutation(len(trials)) % 5)[inv]
        for k in range(5):
            train = folds != k
            count = np.bincount(group[train], minlength=group.max() + 1)
            test = (~train) & (count[group] > 0)
            sums = np.zeros((len(count), design.shape[1]))
            np.add.at(sums, group[train], design[train])
            z = design - (sums / np.maximum(count[:, None], 1))[group]
            n += test.sum()
            err[0] += np.sum(z[test, 0] ** 2)
            for j, a in enumerate(np.split(z[:, 1:], 2, axis=1), 1):
                b = fit(a[train], z[train, 0])
                err[j] += np.sum((z[test, 0] - a[test] @ b) ** 2)
    return dict(
        n=len(y),
        trials=len(trials),
        fraction=n / (10 * len(y)),
        curves=np.array(curves).tolist(),
        exit=100 * (1 - err[1] / err[0]),
        onset=100 * (1 - err[2] / err[0]),
        difference=100 * (err[1] - err[2]) / err[0],
    )


def main():
    sessions = load_sessions()
    trains = {(m, d): t for m, d, t in read("flash_trains")}
    events = {(m, d): np.asarray(e) for m, d, e in read("onset_events")}
    rows = []
    validation = {}
    body = {(m, d): np.array(v) for m, d, v in read("onset_body")}
    for key, ids, t, v, pose in video_data():
        m, d = key
        e = events[key]
        np.testing.assert_allclose(e[e[:, 1] > 0], sessions[key], atol=1e-8)
        p = neighbors(e, trains[key])[:, 2:]
        onset, threshold = detect(t, v[:, :, 1])
        for part, a in pose.items():
            other, _ = detect(t, np.array(a))
            validation[part] = dict(
                n=int(np.isfinite(other + onset).sum()),
                median_absolute_ms=np.nanmedian(abs(other - onset)),
            )
        strong, _ = detect(t, v[:, :, 1], 0.6)
        diff, _ = detect(t, v[:, :, 2])
        trunk, _ = detect(t, body[key])
        agreed = np.where(abs(diff - onset) <= 50, onset, np.nan)
        models = dict(
            primary=onset,
            body=trunk,
            strong=strong,
            difference_signal=diff,
            agreement=agreed,
        )
        models["both_windows"] = onset
        fits = {
            k: compare(e, p, ids, a, both=k == "both_windows")
            for k, a in models.items()
        }
        valid = onset[np.isfinite(onset)]
        rows.append(
            dict(
                mouse=m,
                date=d,
                threshold=threshold,
                total=len(ids),
                onsets={
                    str(i): float(a) if np.isfinite(a) else None
                    for i, a in zip(ids, onset, strict=True)
                },
                median=np.median(valid),
                before=np.mean(valid < 0),
                fits=fits,
            )
        )
    mice = sorted({r["mouse"] for r in rows})

    def means(f):
        return [np.mean([f(r) for r in rows if r["mouse"] == m], axis=0) for m in mice]

    results = {
        k: {
            name: summary(means(lambda r: r["fits"][k][name]))
            for name in ["exit", "onset", "difference", "fraction"]
        }
        for k in models
    }
    curves = np.stack(means(lambda r: r["fits"]["primary"]["curves"]))
    report = dict(
        mice=mice,
        grid=GRID.tolist(),
        curves=curves.tolist(),
        validation=validation,
        before=means(lambda r: r["before"]),
        medians=means(lambda r: r["median"]),
        results=results,
        sessions=rows,
    )
    (ROOT / "flash_onset.json").write_text(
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
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.55))
    fig.subplots_adjust(left=0.064, right=0.985, bottom=0.225, top=0.82, wspace=0.5)
    blue, green = "#0072B2", "#009E73"
    colors = [green, blue, green, "black"]
    titles = ["Movement onset", "Exit alignment", "Onset alignment", "Held-out trials"]
    for ax, letter, c, title in zip(axes, "abcd", colors, titles, strict=True):
        ax.text(-0.21, 1.12, letter, weight="bold", fontsize=15, transform=ax.transAxes)
        ax.text(0, 1.10, title, weight="bold", color=c, transform=ax.transAxes)
    a, b, c, d = axes
    edges = np.arange(-250, 201, 25)
    hist = []
    curves = np.array(report["curves"])
    results = report["results"]["primary"]
    a.axvline(0, color=".7", lw=0.8)
    d.axhline(0, color=".7", lw=0.8)
    for i, (m, marker, ls) in enumerate(
        zip(report["mice"], "s^D", [":", "--", "-."], strict=True)
    ):
        h = []
        for row in report["sessions"]:
            if row["mouse"] == m:
                x = [v for v in row["onsets"].values() if v is not None]
                h.append(np.histogram(x, edges)[0] * 100 / len(x))
        hist.append(np.mean(h, axis=0))
        a.plot(edges[:-1] + 12.5, hist[-1], color=green, lw=1, ls=ls, alpha=0.75)
        for j, ax in enumerate([b, c]):
            ax.plot(
                GRID,
                curves[i, j],
                marker=marker,
                ls=ls,
                ms=3,
                color=colors[j + 1],
                alpha=0.65,
                lw=1,
            )
        d.plot(
            np.array([0, 1]) + (i - 1) * 0.075,
            [results[k]["mice"][i] for k in ("exit", "onset")],
            color="black",
            marker=marker,
            ls=ls,
            ms=5,
            lw=1,
        )
    a.plot(edges[:-1] + 12.5, np.mean(hist, axis=0), lw=2.5, color=green)
    a.set(
        xlabel="Time from exit (ms)",
        ylabel="Detected trials (%)",
        xticks=[-200, -100, 0, 100, 200],
        ylim=(0, None),
    )
    for j, ax in enumerate([b, c]):
        ax.axvline(0, color=".7", lw=0.8)
        ax.plot(GRID, curves.mean(0)[j], color=colors[j + 1], lw=2.5)
        ax.set(
            xticks=[-200, -100, 0, 100, 200],
            ylim=(curves.min() - 0.025, curves.max() + 0.025),
            xlabel=["Flash time from exit (ms)", "Flash time from onset (ms)"][j],
            ylabel="Post − pre (normalized rate)",
        )
    for i, k in enumerate(["exit", "onset"]):
        d.plot([i + 0.21] * 2, results[k]["ci"], lw=1.4, color=colors[i + 1])
        d.plot(i + 0.21, results[k]["mean"], "o", color=colors[i + 1])
    d.set(
        xticks=[0.08, 1.08],
        xticklabels=["Exit", "Onset"],
        xlim=(-0.25, 1.43),
        ylabel="Error reduction (%)",
    )
    for tick, col in zip(d.get_xticklabels(), colors[1:3], strict=True):
        tick.set_color(col)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/flash_onset.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
