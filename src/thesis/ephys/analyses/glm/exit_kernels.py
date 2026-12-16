"""Compare pre- and post-center-exit flash kernels within each mouse.

Reuse exit_models' post-exit interaction on completed nonoverlapping visual
trials covered through +200 ms before choice, stable quality-1 units of both
signs >=2 Hz after fit exclusions. The response is the unit-average normalized
rate with no local subtraction. Zero denotes no fitted flash contribution.
Align to recorded flash pulses and classify by onset relative to exit.
Exclude train-first flashes from display, retain them in the model. Use the
same pooled 0-200 ms post-exit IFI distribution for both curves in every
session. Average training-fold coefficients, then sessions within mouse.
Ribbons are descriptive session SEMs. Folds and neurons are not replicates.
Run after exit_models.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path("results")
    report = json.loads((root / "exit_models.json").read_text())
    intervals = []
    for row, (mouse, date, trials, _) in zip(
        report["sessions"],
        map(json.loads, (root / "exit_flash.jsonl").read_text().splitlines()),
        strict=True,
    ):
        assert (mouse, date) == (row["mouse"], row["date"])
        for trial in trials:
            f = np.asarray(trial["flashes"])
            assert f[0] < 0
            intervals.extend(np.diff(f)[(f[1:] >= 0) & (f[1:] < 200)])
    short = np.mean(np.asarray(intervals) <= 50)
    weights = np.array([short, 1 - short])
    result = dict(short_fraction=short, edges_ms=list(range(0, 201, 20)), mice={})
    for mouse, delta in zip(report["mice"], report["kernels"], strict=True):
        sessions = [r for r in report["sessions"] if r["mouse"] == mouse]
        pre = np.array([weights @ r["pre_by_ifi"] for r in sessions])
        post = pre + np.array([r["kernel"] for r in sessions])
        np.testing.assert_allclose((post - pre).mean(0), delta, atol=1e-12)
        result["mice"][mouse] = dict(
            dates=[r["date"] for r in sessions], pre=pre.tolist(), post=post.tolist()
        )
        print(mouse, len(pre), np.round(np.stack([pre, post]).mean(1), 3))
    (root / "exit_kernels.json").write_text(json.dumps(result, allow_nan=False))
    plot(result)


def plot(result):
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 12,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.115, right=0.97, top=0.85, bottom=0.13, hspace=0.36, wspace=0.18
    )
    colors = ["#0072B2", "#D55E00"]
    fig.text(
        0.22, 0.947, "Flash before exit", color=colors[0], weight="bold", fontsize=15
    )
    fig.text(
        0.59, 0.947, "Flash after exit", color=colors[1], weight="bold", fontsize=15
    )
    edges = result["edges_ms"]
    for letter, ax, (m, data) in zip(
        "abcd", axes.flat, result["mice"].items(), strict=True
    ):
        ax.text(-0.16, 1.055, letter, transform=ax.transAxes, weight="bold", size=16)
        ax.set_title(
            f"{m}   ·   {len(data['dates'])} sessions", loc="left", pad=10, size=13
        )
        ax.axhline(0, color=".55", lw=0.9, ls=":")
        for key, color in zip(["pre", "post"], colors, strict=True):
            values = np.array(data[key])
            mean = values.mean(0)
            sem = values.std(0, ddof=1) / np.sqrt(len(values))
            for v in values:
                ax.stairs(v, edges, baseline=None, color=color, alpha=0.16, lw=0.75)
            ax.stairs(
                mean + sem,
                edges,
                baseline=mean - sem,
                color=color,
                alpha=0.18,
                fill=True,
            )
            ax.stairs(mean, edges, baseline=None, color=color, lw=2.4)
        ax.set(xlim=(0, 200), xticks=range(0, 201, 40))
    fig.supxlabel("Time from flash onset (ms)", y=0.025, fontsize=13)
    fig.supylabel("Flash contribution to normalized firing rate", x=0.012, fontsize=13)
    fig.savefig("figures/exit_kernels.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
