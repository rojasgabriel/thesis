"""How many mice are enough for the post-exit minus in-port flash response?

Question (thesis committee, 2026-12-11): does the main result hold without
any one mouse, and after how many mice does one more mouse make its 95%
interval less than `ENOUGH` (10%) narrower?

Measure, units, baseline, alignment and exclusions: those of
`in_port_vs_exit` (observed values only). For each unit and each IFI group,
the post-exit minus the in-port flash response (the mean in the shared window
of each period, `peaks.shared_window`: 15 to 35 ms post-exit, 25 to 45 ms
in-port; one baseline for both periods, so it cancels in the difference;
firing rate ÷ unit mean rate); units with a mean firing rate of
`in_port_vs_exit.MIN_RATE_HZ` or more and a value in both periods. The pairing
is by unit. The units of all mice are pooled. Sampling unit: the mouse, then
the unit (`plotting.hierarchical_interval`: hierarchical bootstrap, mice with
replacement, then units; median of all units and its 95% interval).

- (a) Leave one mouse out: the hierarchical median and 95% interval with all
  mice and with each mouse left out, in each IFI group.
- (b) Interval width against the number of mice (4 to 7). Expected: today's
  width × √(4/n), the narrowing if the spread between mice sets the width
  (5th mouse about −11%, 6th −9%, 7th −7%). Resampled: `REPEATS` times,
  draw that many mice with replacement from today's mice and, for each, its
  units with replacement (a new mouse like one of today's); then take the 95%
  interval of `hierarchical_interval` and its width. The median width over
  repeats, and its 25-75% range.

Limits of (b): the resampled sets of few mice often hold the same mouse
twice, so their spread between mice is too small and their interval too
narrow (n = 4: median 0.44 against 0.52 today, IFI 40 ms); this fades as n
grows and hides most of the narrowing, so the resampled curve understates
it. The new mice can only be copies of today's 4 mice, so the
between-mouse spread is that of 4 mice, which 4 mice estimate poorly. A fifth
mouse that differs more than these 4 would widen the interval, not narrow it.
(b) shows the expected narrowing if the next mice are like these 4, not a
guarantee.

Writes results/glm/models/<model>/mouse_count.json and
figures/glm/models/<model>/mouse_count.svg; run `checks` first:

    uv run python -m thesis.ephys.analyses.glm.mouse_count
"""

from __future__ import annotations

import argparse
import json
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.ephys.analyses.glm.checks import OUT
from thesis.ephys.analyses.glm.in_port_vs_exit import MIN_RATE_HZ, PANELS, response
from thesis.ephys.analyses.glm.peaks import window_label
from thesis.plotting import (
    FIGURE_STYLE,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    hierarchical_interval,
    label_panels,
    mouse_marker,
    save_figure,
)

MICE_COUNTS = (4, 5, 6, 7)
REPEATS = 200
ENOUGH = 0.10  # one more mouse is not worth it if the interval narrows less


def differences(data) -> dict[str, list[np.ndarray]]:
    """Return, for each IFI group, the post-exit minus in-port value of the units
    of each mouse."""
    out = {}
    for panel, keys in PANELS.items():
        out[panel] = []
        for d in data:
            pairs = np.array(
                [
                    [response(u, k, 0, keys[0]) for k in keys]
                    for u in d["units"]
                    if u["mean_rate_hz"] >= MIN_RATE_HZ
                ]
            ).reshape(-1, 2)
            pairs = pairs[np.isfinite(pairs).all(1)]
            out[panel].append(pairs[:, 1] - pairs[:, 0])
    return out


def widths(groups, n_mice: int, seed: int) -> np.ndarray:
    """Return the 95% interval widths of `REPEATS` made-up sets of `n_mice` mice."""
    rng = np.random.default_rng(seed)
    out = np.empty(REPEATS)
    for r in range(REPEATS):
        mice = [groups[i] for i in rng.integers(0, len(groups), n_mice)]
        made_up = [m[rng.integers(0, len(m), len(m))] for m in mice]
        low, high = hierarchical_interval(made_up, seed=r)["interval_95"]
        out[r] = high - low
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="M5")
    model = parser.parse_args().model
    data = pickle.loads((OUT / model / "checks_units.pkl").read_bytes())
    mice = [d["subject"] for d in data]
    values = differences(data)

    stats = {"model": model, "mice": mice, "repeats": REPEATS, "panels": {}}
    for k, (panel, groups) in enumerate(values.items()):
        result = {
            "units": dict(zip(mice, map(len, groups), strict=True)),
            "all mice": hierarchical_interval(groups),
            "mean_difference_all_mice": float(np.concatenate(groups).mean()),
        }
        for i, mouse in enumerate(mice):
            rest = groups[:i] + groups[i + 1 :]
            result[f"without {mouse}"] = {
                **hierarchical_interval(rest),
                "mean_difference": float(np.concatenate(rest).mean()),
            }
        width = {n: widths(groups, n, seed=100 * k + n) for n in MICE_COUNTS}
        medians = {n: float(np.median(w)) for n, w in width.items()}
        result["interval_width"] = {
            str(n): {
                "median": medians[n],
                "quartiles": [float(q) for q in np.percentile(w, [25, 75])],
                "narrower_than_one_mouse_fewer": (
                    1 - medians[n] / medians[n - 1] if n - 1 in medians else None
                ),
            }
            for n, w in width.items()
        }
        low, high = result["all mice"]["interval_95"]
        result["interval_width_today"] = high - low
        result["expected_width_sqrt"] = {  # today's width × √(4/n)
            str(n): (high - low) * np.sqrt(MICE_COUNTS[0] / n) for n in MICE_COUNTS
        }
        stats["panels"][panel] = result
        print(panel, json.dumps(result["interval_width"]), flush=True)
    stats["limit"] = (
        "(b) resamples today's mice: the between-mouse spread is that of 4 mice. "
        "It shows the narrowing if new mice are like these 4."
    )
    out = OUT / model / "mouse_count.json"
    out.write_text(json.dumps(stats, indent=2))
    print(out)
    plot(stats, mice, model)


def plot(stats: dict, mice: list[str], model: str) -> None:
    panels = list(stats["panels"])
    series = ["all mice", *(f"without {m}" for m in mice)]
    with plt.rc_context({**FIGURE_STYLE, "font.size": 9}):
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(10, 4.2), layout="constrained",
            gridspec_kw={"width_ratios": (1.7, 1)},
        )  # fmt: skip
        offsets = np.linspace(-0.3, 0.3, len(series))
        for j, name in enumerate(series):
            for x, panel in enumerate(panels):
                value = stats["panels"][panel][name]
                low, high = value["interval_95"]
                filled = j == 0
                left.plot([x + offsets[j]] * 2, [low, high], color=OBSERVED_COLOR, lw=1)
                left.plot(
                    x + offsets[j], value["median"],
                    "D" if filled else mouse_marker(mice[j - 1]),
                    ms=6, color=OBSERVED_COLOR,
                    mfc=OBSERVED_COLOR if filled else "white", mew=1.2,
                    label=name if x == 0 else None,
                )  # fmt: skip
        left.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
        left.set_xticks(range(len(panels)), [p.removesuffix(" ms") for p in panels])
        units = stats["panels"][panels[0]]["units"]
        left.set_xlabel(
            "IFI (ms)\n"
            + ", ".join(f"{m} {n}" for m, n in units.items())
            + " units; hierarchical median, 95% interval"
        )
        left.set_ylabel(
            f"post-exit ({window_label('post-exit')}) − "
            f"in-port ({window_label('in-port')})\n"
            "flash response (firing rate ÷ mean)"
        )
        left.set_ylim(bottom=min(0, left.get_ylim()[0]) - 0.05)
        left.legend(
            frameon=False, ncol=len(series), loc="upper center",
            bbox_to_anchor=(0.5, -0.3), handletextpad=0.2, columnspacing=1.0,
        )  # fmt: skip

        counts = np.array(MICE_COUNTS)
        resampled, today = [], []
        for panel in panels:
            w = stats["panels"][panel]["interval_width"]
            resampled.append([w[str(n)]["median"] for n in counts])
            today.append(stats["panels"][panel]["interval_width_today"])
            right.plot(counts, resampled[-1], color=REFERENCE_COLOR, lw=0.8)
        right.plot(counts, np.median(resampled, axis=0), "o-", color=OBSERVED_COLOR,
                   lw=1.6, ms=4)  # fmt: skip
        expected = np.median(today) * np.sqrt(counts[0] / counts)
        right.plot(
            counts, expected, "o--", color=OBSERVED_COLOR, lw=1.2, ms=4, mfc="white"
        )
        for n, a, b in zip(counts[1:], expected[:-1], expected[1:], strict=True):
            right.text(
                n + 0.05, b + 0.02, f"−{100 * (1 - b / a):.0f}%", ha="left", va="bottom",
                fontsize=8,
            )  # fmt: skip
        right.text(
            counts[-1] + 0.1, expected[-1], "today's width × √(4/n)", ha="left",
            va="center", fontsize=8,
        )  # fmt: skip
        right.text(
            counts[-1] + 0.1, np.median(resampled, axis=0)[-1],
            "resampled mice\n(median of groups)", ha="left", va="center", fontsize=8,
        )  # fmt: skip
        right.text(
            counts[-1] + 0.1, np.min(resampled, axis=0)[-1] - 0.02, "each IFI group",
            color="0.45", ha="left", va="top", fontsize=8,
        )  # fmt: skip
        right.set_ylim(bottom=0)
        right.set_xticks(counts)
        right.set_xlabel("number of mice")
        right.set_ylabel("width of the 95% interval\n(firing rate ÷ mean)")
        label_panels((left, right), x=-0.12, y=1.08)
        print(save_figure(figure, OUT / model / "mouse_count"))


if __name__ == "__main__":
    main()
