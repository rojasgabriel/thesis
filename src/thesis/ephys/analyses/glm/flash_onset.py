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

    from thesis.plotting import (
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        mouse_effects,
        mouse_lines,
        save_figure,
    )

    edges = np.arange(-250, 176, 25)
    curves = np.array(report["curves"])
    hist = []
    for m in report["mice"]:
        h = []
        for row in report["sessions"]:
            if row["mouse"] == m:
                x = [v for v in row["onsets"].values() if v is not None]
                h.append(np.histogram(x, edges)[0] * 100 / len(x))
        hist.append(np.mean(h, axis=0))
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
        fig.subplots_adjust(hspace=0.42, wspace=0.34)
        a, b, c, d = axes.flat
        c.sharey(b)
        mouse_lines(a, edges[:-1] + 12.5, hist, report["mice"])
        a.set(
            xlabel="movement onset from exit (ms)", ylabel="trials (%)", ylim=(0, None)
        )
        for j, ax in enumerate((b, c)):
            mouse_lines(ax, GRID, curves[:, j], report["mice"])
            ax.set(
                xlabel=f"flash time from {['exit', 'movement onset'][j]} (ms)",
                ylabel="post- minus pre-flash firing\n(÷ mean rate)",
            )
        for ax in (a, b, c):
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            ax.set_xticks([-200, -100, 0, 100, 200])
        s = report["results"]["primary"]
        keys = ["exit", "onset"]
        d.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        mouse_effects(
            d,
            [s[k]["mice"] for k in keys],
            report["mice"],
            intervals=[s[k]["ci"] for k in keys],
        )
        d.set_xticks([0.1, 1.1], ["time from\nexit", "time from\nmovement onset"])
        d.set_ylabel("reduction of held-out error (%)")
        label_panels(axes.flat, x=-0.2, y=1.03, size=17)
        save_figure(fig, Path("figures/flash_onset"))


if __name__ == "__main__":
    main()
