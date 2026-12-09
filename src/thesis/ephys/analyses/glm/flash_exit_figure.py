"""Does the flash response change after center exit beyond the pre-flash firing?

All units of all mice pooled (M5 units, scored-trial rate ≥2 spikes/s; one
session per mouse), from paired_flash_epochs at equal flash counts per epoch.
Grouped by the preceding flash interval.

a, b: within-unit change, after exit − in port, of the pre-flash firing (−40 to
0 ms before each flash) and of the flash response relative to that local
baseline (signed peak/dip, ±20 ms around the extreme bin from 30 to 120 ms),
divided by the unit's mean rate. Pooled median with the hierarchical-bootstrap
95% interval (mice, then units). At 40 ms the preceding flash can fall in both
windows. Display limit ±3: values past it are open at the edge and stay in the
statistics; the figure gives the count.

Inputs: results/paired_flash_epochs/units.csv (paired_flash_epochs) and
mean_rates.csv (mouse, unit, mean_rate_hz of the same units, from
results/glm_lean/M5/lean_checks_units.pkl). Run paired_flash_epochs first, then `uv run python -m
thesis.ephys.analyses.glm.flash_exit_figure`.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from thesis.plotting import FIGURE_STYLE, label_panels, save_figure, unit_strip

ROOT = Path("results/paired_flash_epochs")
GAPS = [40, 80, 120, 160, 200]
GAP_LABELS = ["40", "80", "120", "160", "≥200"]
LIMIT = 3  # display only


def main():
    rates = pd.read_csv(ROOT / "mean_rates.csv")
    units = pd.read_csv(ROOT / "units.csv").merge(
        rates, on=["mouse", "unit"], validate="m:1"
    )
    assert units.mean_rate_hz.notna().all()
    for k in ("pre", "evoked"):
        units[k] = (
            units[f"matched_exit_{k}"] - units[f"matched_port_{k}"]
        ) / units.mean_rate_hz
    n_units, n_mice = units.query("gap_ms == 40").shape[0], units.mouse.nunique()

    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.7))
        fig.subplots_adjust(wspace=0.4)
        outside = 0
        for axis, key, title in zip(
            axes, ("pre", "evoked"), ("pre-flash firing", "flash response"), strict=True
        ):
            axis.axhline(0, color="0.65", ls="--", lw=0.8, zorder=1)
            for i, gap in enumerate(GAPS):
                group = units[units.gap_ms == gap]
                stats = unit_strip(
                    axis,
                    i,
                    [d for _, d in group[key].groupby(group.mouse)],
                    limits=(-LIMIT, LIMIT),
                    seed=i,
                )
                outside += stats["outside"]
            axis.set_title(title)
            axis.set_ylim(-LIMIT * 1.05, LIMIT * 1.05)
            axis.set_yticks(range(-LIMIT, LIMIT + 1))
            axis.set_xticks(range(len(GAPS)), GAP_LABELS)
            axis.set_xlim(-0.5, 4.5)
            axis.set_xlabel("preceding flash interval (ms)")
        axes[0].set_ylabel("after exit − in port\n(÷ unit mean rate)")
        fig.text(
            0.02,
            -0.1,
            f"{n_units} units, {n_mice} mice. Open circles: {outside} values "
            f"past ±{LIMIT}, drawn at the edge, kept in the statistics.",
            fontsize=7,
        )
        label_panels(axes, x=-0.25, y=1.06)
        print(save_figure(fig, ROOT / "flash_exit"))


if __name__ == "__main__":
    main()
