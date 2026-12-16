"""Does the first versus later post-exit difference depend on preceding IFI?

Use flash_modulation's observed valid flash windows and fitted units >=2 Hz,
no response classification, no trial-first flashes or in-port comparator.
Average normalized rates 30–120 ms from flash onset, with and without the
−40 to 0 ms local baseline. Keep all nonempty cells, including sparse 120 ms
cells. Average units within each mouse. Mice are independent paired observations.

The two-order interaction is the repeated-measures IFI effect on differences.
Check the sphericity-dependent F test by enumerating IFI permutations within
mouse (requires exchangeable differences). The 120 minus 40 ms contrast and
power calculation are exploratory, assuming normal mouse contrasts.
"""

import itertools
import json
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from thesis.ephys.analyses.glm.flash_modulation import BASELINE, CACHE, CENTERS_MS

IFIS = np.array([40, 80, 120])


def measure(data, mouse):
    _, rank, gap = data[mouse + "_events"].T
    rate = data[mouse + "_rate"]
    assert np.all(rate >= 2)
    traces = []
    for slot in IFIS // 40:
        pair = []
        for order in (1, 2):
            mask = (gap == slot) & (rank.clip(max=2) == order)
            assert mask.any()
            pair.append((data[mouse][mask].mean(0) * 100 / rate[:, None]).mean(0))
        traces.append(pair)
    traces = np.asarray(traces)
    post = traces[:, :, (CENTERS_MS >= 30) & (CENTERS_MS < 120)].mean(-1)
    pre = traces[:, :, BASELINE].mean(-1)
    return post - pre, post


def interaction(d):
    n, k = d.shape
    centered = d - d.mean(1, keepdims=True)
    signal = centered.mean(0)
    err = centered - signal
    f = n * (n - 1) * (signal @ signal) / np.sum(err**2)
    df = (k - 1, (k - 1) * (n - 1))
    perms = np.array(list(itertools.permutations(range(k))))
    indices = np.array(list(itertools.product(range(len(perms)), repeat=n)))
    shuffled = centered[np.arange(n)[None, :, None], perms[indices]].mean(1)
    p = np.mean(np.sum(shuffled**2, axis=1) >= signal @ signal - 1e-12)
    delta = d[:, -1] - d[:, 0]
    sd = delta.std(ddof=1)
    crit = stats.t.ppf(0.975, n - 1)

    def power(effect):
        nc = effect * np.sqrt(n) / sd
        return 1 - stats.nct.cdf(crit, n - 1, nc) + stats.nct.cdf(-crit, n - 1, nc)

    return dict(
        means=d.mean(0).tolist(),
        F=f,
        df=df,
        p_F=stats.f.sf(f, *df),
        p_permutation=p,
        permutations=len(indices),
        change=delta.mean(),
        interval=stats.t.interval(0.95, n - 1, loc=delta.mean(), scale=sd / np.sqrt(n)),
        mouse_changes=delta.tolist(),
        sd=sd,
        detectable_80=optimize.brentq(lambda x: power(x) - 0.8, 0, 3 * sd),
    )


def plot(mice, values):
    import matplotlib.pyplot as plt

    from thesis.plotting import label_panels

    with plt.rc_context(
        {
            "font.family": "Arial",
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.3), sharey=True)
        fig.subplots_adjust(left=0.12, right=0.96, bottom=0.22, top=0.84, wspace=0.18)
        for ax, d, title in zip(
            axes, values, ["rise from pre-flash rate", "post-flash rate"], strict=True
        ):
            ax.axhline(0, color="#A6A6A6", ls="--", lw=1)
            for m, y in zip(mice, d, strict=True):
                marker, style = {
                    "GRB006": ("o", "-"),
                    "GRB064": ("^", "--"),
                    "GRB061": ("s", ":"),
                    "GRB068": ("D", "-."),
                }[m]
                ax.plot(
                    IFIS,
                    y,
                    color="#009E73",
                    lw=1.25,
                    ls=style,
                    marker=marker,
                    ms=5,
                    mfc="white",
                )
            ax.plot(IFIS, d.mean(0), color="black", lw=2.4, marker="o", ms=5)
            ax.set(
                xlim=(33, 157),
                xticks=IFIS,
                xlabel="preceding IFI (ms)",
                ylim=(-0.34, 0.93),
            )
            ax.set_title(title, weight="bold", pad=14)
            last = np.r_[d[:, -1], d[:, -1].mean()]
            prev = -0.31
            for j in np.argsort(last):
                pos = max(last[j], prev + 0.09)
                prev = pos
                c = "#005A43" if j < len(mice) else "black"
                ax.annotate(
                    mice[j] if j < len(mice) else "mean",
                    (120, last[j]),
                    (130, pos),
                    va="center",
                    fontsize=10,
                    color=c,
                    weight="bold" if j == len(mice) else "normal",
                    arrowprops=dict(arrowstyle="-", lw=0.7, color=c),
                )
        axes[0].set_ylabel("first minus later / unit mean rate")
        label_panels(axes, x=-0.1, y=1.06)
        fig.savefig("figures/flash_interaction.svg")
        plt.close(fig)


def main():
    with np.load(CACHE) as data:
        mice = [m for m in data.files if "_" not in m]
        rates = np.array([measure(data, m) for m in mice])
    d = (rates[..., 0] - rates[..., 1]).transpose(1, 0, 2)
    report = {
        "mice": mice,
        "ifi_ms": IFIS.tolist(),
        "rise": interaction(d[0]),
        "post": interaction(d[1]),
    }
    report["differences"] = d.tolist()
    Path("results/flash_interaction.json").write_text(json.dumps(report, indent=2))
    Path("figures").mkdir(exist_ok=True)
    plot(mice, d)
    print(report)


if __name__ == "__main__":
    main()
