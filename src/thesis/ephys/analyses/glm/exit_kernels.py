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

from thesis.plotting import (
    CONCEPT_COLORS,
    REFERENCE_COLOR,
    SLIDE_STYLE,
    label_panels,
    save_figure,
)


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
    blue = CONCEPT_COLORS["visual"]
    edges = result["edges_ms"]
    with plt.rc_context(SLIDE_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True)
        fig.subplots_adjust(hspace=0.28, wspace=0.14)
        for ax, (mouse, data) in zip(axes.flat, result["mice"].items(), strict=True):
            ax.set_title(f"{mouse}, {len(data['dates'])} sessions", pad=8)
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            for key, ls in [("pre", "-"), ("post", (0, (2, 1)))]:
                values = np.array(data[key])
                mean = values.mean(0)
                sem = values.std(0, ddof=1) / np.sqrt(len(values))
                ax.stairs(
                    mean + sem,
                    edges,
                    baseline=mean - sem,
                    color=blue,
                    alpha=0.2,
                    fill=True,
                )
                ax.stairs(mean, edges, baseline=None, color=blue, lw=2.4, ls=ls)
            ax.set(xlim=(0, 200), xticks=range(0, 201, 40), ylim=(-0.38, 0.64))
        for ax in axes[1]:
            ax.set_xlabel("time from flash (ms)")
        for ax in axes[:, 0]:
            ax.set_ylabel("flash kernel (÷ mean rate)")
        first = axes[0, 0]
        for y, name, ls in [(0.93, "in-port", "-"), (0.83, "post-exit", (0, (2, 1)))]:
            first.plot(
                [0.6, 0.7], [y, y], color=blue, ls=ls, lw=2.4, transform=first.transAxes
            )
            first.text(
                0.73, y, name, color=blue, va="center", transform=first.transAxes
            )
        label_panels(axes.flat, x=-0.1, y=1.03, size=17)
        save_figure(fig, Path("figures/exit_kernels"))


if __name__ == "__main__":
    main()
