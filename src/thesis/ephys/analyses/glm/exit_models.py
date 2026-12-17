"""Does a flash near exit improve prediction beyond additive flash and exit kernels?

All completed nonoverlapping visual trials from exit_flash, stable quality-1
units of both signs >=2 Hz after fit exclusions. Each trial is the mean of
unit rates divided by valid-window means. Model absolute normalized firing
(no local subtraction) in 10 ms bins from -400 to +200 ms of center exit.
Require full pre-choice coverage. Fit Gaussian identity GLMs by session.
Exit has one unpenalized coefficient per time bin. Causal 0-200 ms flash
kernels use recorded flash pulses and 20 ms lag bins. Allow separate
first, short (<=50 ms) and longer preceding IFI kernels, plus task rate
and choice. Interaction adds a kernel for flashes -120 to -30 ms from exit.
Check a separate after-exit interaction and the two interactions together.
Hold out whole trials. Select ridge penalties by inner trial folds. The
primary score is squared-error reduction over -40 to +50 ms, with the full
window and the local rise (minus -120 to -80 ms) as checks. Average sessions
within mouse, then mice. Two-sided paired t inference uses mouse differences.
"""

import json
from pathlib import Path

import numpy as np

from thesis.ephys.analyses.glm.exit_flash import EDGES
from thesis.ephys.analyses.glm.flash_speed import summary

T = EDGES[:-1] + 5
USE = (T >= -400) & (T < 200)
T = T[USE]
NEAR = (T >= -40) & (T < 50)
PRE = (T >= -120) & (T < -80)
PENALTIES = np.array([0.1, 1, 10, 100, 1000])
MODELS = ("additive", "near", "after", "both")


def design(trials, width, cuts):
    count = len(cuts) + 2
    bins = 200 // width
    x = np.zeros((len(trials), len(T), (count + 2) * bins + 2))
    hit = []
    for i, row in enumerate(trials):
        f = np.array(row["flashes"])
        near = (f >= -120) & (f < -30)
        hit.append(near.any())
        kind = np.r_[0, 1 + np.searchsorted(cuts, np.diff(f))]
        lag = T[:, None] - f
        a, b = np.where((lag >= 0) & (lag < 200))
        block = (lag[a, b] // width).astype(int)
        for k, mask in [
            (kind[b], np.ones(len(b), bool)),
            (count, near[b]),
            (count + 1, f[b] >= 0),
        ]:
            col = np.broadcast_to(k, b.shape) * bins + block
            np.add.at(x[i], (a[mask], col[mask]), 1)
        x[i, :, -2] = row["side"]
        x[i, :, -1] = row["rate"] / 10
    return x, np.array(hit)


def fit_session(mouse, date, trials, rates, seed=417, fine=False):
    assert min(r["choice"] for r in trials) >= 200
    width, cuts = (10, [60, 100, 140]) if fine else (20, [50])
    bins = 200 // width
    x, hit = design(trials, width, cuts)
    base = (len(cuts) + 2) * bins
    end = base + 2 * bins
    y = np.asarray(rates)[:, USE]
    assert hit.any() and (~hit).any()
    n = len(y)
    folds = np.random.default_rng(seed).permutation(n) % 5
    # Sufficient statistics per fold. Removing each training time-bin mean
    # exactly fits the shared exit curve without using any test responses.
    z = np.concatenate((x, y[:, :, None]), axis=2)
    sums = np.stack([z[folds == k].sum(0) for k in range(5)])
    sizes = np.bincount(folds)
    grams = []
    for k in range(5):
        flat = z[folds == k].reshape(-1, z.shape[-1])
        grams.append(flat.T @ flat)
    grams = np.stack(grams)

    def train(ids):
        mean = sums[ids].sum(0) / sizes[ids].sum()
        return grams[ids].sum(0) - sizes[ids].sum() * (mean.T @ mean), mean

    def betas(g, cols, penalty):
        a = g[np.ix_(cols, cols)]
        return np.linalg.solve(
            a + penalty[:, None, None] * np.eye(len(cols)),
            np.broadcast_to(g[cols, -1], (len(penalty), len(cols)))[:, :, None],
        )[:, :, 0]

    preds = [y]
    penalties = {}
    kernels = []
    pre_by_ifi = []
    for name, extra in zip(
        MODELS,
        [[], range(base, base + bins), range(base + bins, end), range(base, end)],
        strict=True,
    ):
        cols = np.array([*range(base), end, end + 1, *extra])
        out = np.zeros_like(y)
        penalties[name] = []
        for k in range(5):
            ids = np.arange(5) != k
            loss = np.zeros(len(PENALTIES))
            for j in np.flatnonzero(ids):
                g, mu = train(ids & (np.arange(5) != j))
                # Validation residual cross-product around training means.
                val = (
                    grams[j] - sums[j].T @ mu - mu.T @ sums[j] + sizes[j] * (mu.T @ mu)
                )
                b = betas(g, cols, PENALTIES)
                loss += (
                    np.sum((b @ val[np.ix_(cols, cols)]) * b, axis=1)
                    - 2 * b @ val[cols, -1]
                )
            penalty = PENALTIES[loss.argmin()]
            penalties[name].append(float(penalty))
            g, mu = train(ids)
            beta = betas(g, cols, np.array([penalty]))[0]
            if name == "after":
                kernels.append(beta[-bins:])
                pre_by_ifi.append(beta[bins:base].reshape(-1, bins))
            out[folds == k] = (
                mu[:, -1] + (x[folds == k][:, :, cols] - mu[:, cols]) @ beta
            )
        preds.append(out)
    curves = np.stack([[a[hit].mean(0), a[~hit].mean(0)] for a in preds])
    err = (np.stack(preds[1:]) - y) ** 2
    scores = {}
    for window, mask in [
        ("exit", NEAR),
        ("full", np.ones_like(NEAR)),
        ("post", T >= 0),
    ]:
        mse = err[:, :, mask].mean((1, 2))
        for i in range(1, len(MODELS)):
            scores[MODELS[i] + "_" + window] = 100 * (1 - mse[i] / mse[0])
    kernel = np.mean(kernels, 0)
    for label, lo, hi in [("early", 20, 60), ("late", 60, 120), ("average", 30, 120)]:
        scores["kernel_" + label] = np.repeat(kernel, width)[lo:hi].mean()
    gaps = curves[:, 0] - curves[:, 1]
    rise = gaps[:, NEAR].mean(1) - gaps[:, PRE].mean(1)
    for name, value in zip(("observed", *MODELS), rise, strict=True):
        scores[name + "_gap"] = value
    scores["gap_change"] = rise[2] - rise[1]
    scores["gap_miss"] = rise[0] - rise[1]
    return dict(
        kernel=kernel.tolist(),
        pre_by_ifi=np.mean(pre_by_ifi, axis=0).tolist(),
        mouse=mouse,
        date=date,
        n=n,
        flash=int(hit.sum()),
        curves=curves.tolist(),
        scores=scores,
        penalties=penalties,
    )


def main():
    root = Path("results")
    rows = [
        fit_session(*r)
        for r in map(json.loads, (root / "exit_flash.jsonl").read_text().splitlines())
    ]
    ref = json.loads((root / "exit_flash.json").read_text())
    for a, b in zip(rows, ref["sessions"], strict=True):
        assert (a["mouse"], a["date"], a["n"], a["flash"]) == (
            b["mouse"],
            b["date"],
            b["total"],
            b["n"][0],
        )
        np.testing.assert_allclose(
            a["scores"]["observed_gap"], b["effects"]["difference"], atol=1e-10
        )
    mice = ref["mice"]

    def means(fn):
        return [np.mean([fn(r) for r in rows if r["mouse"] == m], 0) for m in mice]

    checks = {}
    for seed in [418, 419, 420, 421, 417]:
        alt = [
            fit_session(*r, seed=seed, fine=seed == 417)
            for r in map(
                json.loads, (root / "exit_flash.jsonl").read_text().splitlines()
            )
        ]
        checks["fine" if seed == 417 else str(seed)] = {
            k: summary(
                [
                    np.mean([r["scores"][k] for r in alt if r["mouse"] == m])
                    for m in mice
                ]
            )
            for k in ["near_exit", "after_post", "after_full"]
        }
    report = dict(
        checks=checks,
        kernels=np.array(means(lambda r: r["kernel"])).tolist(),
        mice=mice,
        time=T.tolist(),
        sessions=rows,
        curves=np.array(means(lambda r: r["curves"])).tolist(),
        scores={k: summary(means(lambda r: r["scores"][k])) for k in rows[0]["scores"]},
    )
    (root / "exit_models.json").write_text(json.dumps(report, allow_nan=False))
    plot(report)


def plot(report):
    import matplotlib.pyplot as plt

    from thesis.plotting import (
        MODEL_COLOR,
        OBSERVED_COLOR,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        median_marker,
        mouse_marker,
        save_figure,
    )

    series = [
        ("observed", OBSERVED_COLOR, "-"),
        ("flash + exit", MODEL_COLOR, (0, (2, 1))),
        ("flash + exit,\nown pre-exit kernel", MODEL_COLOR, "-"),
    ]
    avg = np.mean(report["curves"], 0)
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8.6))
        fig.subplots_adjust(hspace=0.42, wspace=0.32)
        a, b, c, d = axes.flat
        b.sharey(a)
        for ax, curves, label in zip(
            (a, b, c),
            (avg[:, 0], avg[:, 1], avg[:, 0] - avg[:, 1]),
            (
                "firing, flash 30-120 ms\nbefore exit (÷ mean rate)",
                "firing, no flash 30-120 ms\nbefore exit (÷ mean rate)",
                "flash minus no flash\n(÷ mean rate)",
            ),
            strict=True,
        ):
            ax.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
            for j, (_, color, ls) in enumerate(series):
                ax.plot(T, curves[j], color=color, ls=ls, lw=2.2)
            ax.set(
                xlim=(-400, 200),
                xticks=[-400, -200, 0, 200],
                xlabel="time from exit (ms)",
                ylabel=label,
            )
        c.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        for (name, color, ls), y in zip(series, (0.95, 0.85, 0.75), strict=True):
            a.plot(
                [0.03, 0.1], [y, y], color=color, ls=ls, lw=2.2, transform=a.transAxes
            )
            a.text(0.12, y + 0.03, name, color=color, va="top", transform=a.transAxes)
        d.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        for i, key in enumerate(["near_exit", "after_post"]):
            s = report["scores"][key]
            for j, (m, v) in enumerate(zip(report["mice"], s["mice"], strict=True)):
                x = i + (j - 2) * 0.16
                values = [
                    r["scores"][key] for r in report["sessions"] if r["mouse"] == m
                ]
                at = x + np.linspace(-0.04, 0.04, len(values))
                d.scatter(at, values, s=18, color=MODEL_COLOR, alpha=0.35, lw=0)
                median_marker(d, x, v, mouse_marker(m), MODEL_COLOR, 8)
            d.vlines(i + 0.34, *s["ci"], color=MODEL_COLOR, lw=1.8)
            d.plot(i + 0.34, s["mean"], "o", ms=7, color=MODEL_COLOR)
        d.set_xticks(
            [0, 1], ["own kernel,\npre-exit flashes", "own kernel,\npost-exit flashes"]
        )
        d.set(xlim=(-0.5, 1.5), ylabel="reduction of held-out\nerror (%)")
        label_panels(axes.flat, x=-0.2, y=1.03, size=17)
        save_figure(fig, Path("figures/exit_models"))


if __name__ == "__main__":
    main()
