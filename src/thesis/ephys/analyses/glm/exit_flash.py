"""Compare exit-aligned V1 firing with and without a flash before center exit.

Use all flash_context sessions and completed nonoverlapping visual trials.
Stable quality-1 units of either sign after fit exclusions and >=2 Hz in
valid bins. Use recorded flash pulses (ephys clock) and direct 10 ms exit bins.
Normalize each unit by its valid-window mean, then average units per trial.
Use trials with the full plotted window before choice. Compare firing near
exit (−40 to +50 ms) to the same trial’s −120 to −80 ms baseline. Flash
means at least one flash 30–120 ms before exit. For the in-port control
shift both windows and the flash definition 320 ms earlier. Compare both
anchors on trials where the train had started by −440 ms. Adjust for
rate, choice side and counts of flanking flashes. As a secondary check,
compare +30 to +100 ms with the same baseline on trials without a flash
from −160 to +100 ms, omitting sessions without such trials. Average sessions within mouse then
mice, preserving all paired comparisons. Run --extract on the data host
with flash_context.jsonl on stdin and save stdout as results/exit_flash.jsonl.
"""

import contextlib
import json
import sys
from pathlib import Path

import numpy as np

EDGES = np.arange(-650, 301, 10)


def extract(trial_data):
    from thesis.ephys.analyses.glm import dmat, fit

    for ref in map(json.loads, sys.stdin):
        m, d = ref["mouse"], ref["date"]
        with contextlib.redirect_stdout(sys.stderr):
            t, align, _, valid, _ = trial_data(m, d)
            assert len(t) == ref["trials"]
            exit_s = t.center_exit_s.to_numpy()
            edges = exit_s[:, None] + EDGES / 1000
            units = fit.analysis_units(
                dict(metadata=dict(subject_name=m, session_name=d)), "all"
            )
            total = np.zeros((len(t), len(EDGES) - 1))
            n = 0
            for u in units:
                spikes = np.sort(np.asarray(u["spike_times"]).ravel())
                scale = (
                    fit.build_unit_counts(align, spikes)[valid.ravel()].mean()
                    / dmat.BINWIDTH_S
                )
                if scale < 2:
                    continue
                total += np.diff(np.searchsorted(spikes, edges), axis=1) / (
                    0.01 * scale
                )
                n += 1
            assert n == ref["units"], (m, d, n, ref["units"])
            trials = [
                dict(
                    trial=int(r.trial_num),
                    flashes=(
                        (np.asarray(r.stim_pulse_times_s) - r.center_exit_s) * 1000
                    ).tolist(),
                    rate=float(r.visual_stim_rate_hz),
                    side=int(r.response),
                    choice=(r.response_port_entry_s - r.center_exit_s) * 1000,
                )
                for r in t.itertuples()
            ]
        print(json.dumps([m, d, trials, (total / n).tolist()]), flush=True)


def analyze(m, d, trials, y):
    keep = np.array([r["choice"] >= 200 for r in trials])
    rows = [r for r in trials if r["choice"] >= 200]
    t = EDGES[:-1] + 5
    y = np.asarray(y)[keep]

    def counts(lo, hi):
        return np.array([sum(lo <= x < hi for x in r["flashes"]) for r in rows])

    def rise(anchor):
        return y[:, (t >= anchor - 40) & (t < anchor + 50)].mean(1) - y[
            :, (t >= anchor - 120) & (t < anchor - 80)
        ].mean(1)

    def adjusted(anchor, per_flash=False, paired=True):
        # Hold observed flash counts on each flank, task rate and choice fixed.
        rate = np.array([r["rate"] for r in rows])
        cov = [
            np.ones(len(y)),
            [r["side"] for r in rows],
            *[(rate == v) for v in np.unique(rate)[1:]],
        ]
        cov.extend(
            counts(anchor + x, anchor + x + 40) for x in (-240, -200, -160, -30, 10)
        )
        z = np.column_stack(cov)
        hit = counts(anchor - 120, anchor - 30)
        if not per_flash:
            hit = (hit > 0).astype(float)
        mask = started if paired else np.ones(len(y), bool)
        hit, z = hit[mask], z[mask]
        residual = hit - z @ np.linalg.lstsq(z, hit, rcond=None)[0]
        if residual @ residual < 1e-6:
            raise ValueError((m, d, anchor))
        return residual @ rise(anchor)[mask] / (residual @ residual)

    hit = counts(-120, -30) > 0
    quiet = counts(-160, 20) == 0
    groups = [hit, ~hit, quiet]
    if min(x.sum() for x in groups) == 0:
        raise ValueError((m, d, "empty condition"))
    silent = counts(-160, 100) == 0
    late = y[:, (t >= 30) & (t < 100)].mean(1) - y[:, (t >= -120) & (t < -80)].mean(1)
    delta = rise(0)
    yes, no, wide = [delta[x].mean() for x in groups]
    started = np.array([r["flashes"][0] <= -440 for r in rows])
    diff = adjusted(0)
    earlier = adjusted(-320)
    return dict(
        mouse=m,
        date=d,
        total=len(trials),
        silent=int(silent.sum()),
        late=late[silent].mean() if silent.any() else None,
        paired=int(started.sum()),
        n=[int(x.sum()) for x in groups],
        traces=[y[x][:, (t >= -250) & (t < 200)].mean(0).tolist() for x in groups],
        effects=dict(
            flash=yes,
            no_flash=no,
            wide=wide,
            difference=yes - no,
            adjusted=diff,
            adjusted_all=adjusted(0, paired=False),
            in_port=earlier,
            interaction=diff - earlier,
            per_flash_interaction=adjusted(0, True) - adjusted(-320, True),
            at_exit=(y[hit][:, abs(t) < 40].mean() - y[~hit][:, abs(t) < 40].mean()),
        ),
    )


def main():
    from thesis.ephys.analyses.glm.flash_speed import summary

    root = Path("results")
    ref = {
        (r["mouse"], r["date"]): r["trials"]
        for r in map(
            json.loads, (root / "flash_context.jsonl").read_text().splitlines()
        )
    }
    rows = [
        analyze(*r)
        for r in map(json.loads, (root / "exit_flash.jsonl").read_text().splitlines())
    ]
    if (
        len(rows) != len(ref)
        or {(r["mouse"], r["date"]): r["total"] for r in rows} != ref
    ):
        raise ValueError("Session mismatch")
    mice = sorted({r["mouse"] for r in rows})

    def means(fn):
        return [np.mean([fn(r) for r in rows if r["mouse"] == m], axis=0) for m in mice]

    report = dict(
        mice=mice,
        silent_rise=summary(
            [
                np.mean([r["late"] for r in rows if r["mouse"] == m and r["silent"]])
                for m in mice
            ]
        ),
        traces=np.array(means(lambda r: r["traces"])).tolist(),
        sessions=rows,
        effects={
            k: summary(means(lambda r: r["effects"][k])) for k in rows[0]["effects"]
        },
    )
    (root / "exit_flash.json").write_text(json.dumps(report, allow_nan=False, indent=2))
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
    blue, green = "#0072B2", "#009E73"
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(11, 3.85), gridspec_kw={"width_ratios": [1.65, 1, 1]}
    )
    fig.subplots_adjust(left=0.074, right=0.982, bottom=0.215, top=0.8, wspace=0.42)
    for ax, letter, title in zip(
        [a, b, c],
        "abc",
        ["Exit-aligned activity", "Rise around exit", "Adjusted flash effect"],
        strict=True,
    ):
        ax.text(-0.18, 1.15, letter, transform=ax.transAxes, weight="bold", fontsize=15)
        ax.text(0, 1.15, title, transform=ax.transAxes, weight="bold")
    traces = np.array(report["traces"])
    t = np.arange(-245, 200, 10)
    a.axvspan(-120, -30, color=blue, alpha=0.08, lw=0)
    a.axvline(0, color=".55", lw=1)
    for i, (name, color) in enumerate([("Flash", blue), ("No flash", green)]):
        a.text(
            0.53 + i * 0.22,
            1.035,
            name,
            color=color,
            transform=a.transAxes,
            weight="bold",
        )
        for j, ls in enumerate(["-", ":", "--", "-."]):
            a.plot(t, traces[j, i], color=color, alpha=0.4, lw=0.8, ls=ls)
        a.plot(t, traces[:, i].mean(0), color=color, lw=2.2)
    a.set(
        xlim=(-250, 200),
        xticks=[-200, -100, 0, 100, 200],
        xlabel="Time from center exit (ms)",
        ylabel="Normalized firing rate",
    )
    for ax, keys, labels, colors, ylabel in [
        (
            b,
            ["no_flash", "flash"],
            ["No flash", "Flash"],
            [green, blue],
            "Post − baseline",
        ),
        (
            c,
            ["in_port", "adjusted"],
            ["In port", "At exit"],
            ["black", "black"],
            "Flash − no flash (rise)",
        ),
    ]:
        ax.axhline(0, color=".65", lw=0.9)
        for j, (marker, ls) in enumerate(
            zip("os^D", ["-", ":", "--", "-."], strict=True)
        ):
            x = np.arange(2) + (j - 1.5) * 0.052
            y = [report["effects"][k]["mice"][j] for k in keys]
            ax.plot(x, y, ls=ls, color=".4", lw=1)
            ax.scatter(x, y, c=colors, s=23, marker=marker, zorder=3)
        for i, k in enumerate(keys):
            value = report["effects"][k]
            ax.plot([i + 0.21] * 2, value["ci"], color=colors[i], lw=1.8)
            ax.plot(i + 0.21, value["mean"], "o", color=colors[i], ms=6)
        ax.set(
            xticks=[0.07, 1.07], xticklabels=labels, xlim=(-0.25, 1.44), ylabel=ylabel
        )
        for tick, color in zip(ax.get_xticklabels(), colors, strict=True):
            tick.set_color(color)
    Path("figures").mkdir(exist_ok=True)
    fig.savefig("figures/exit_flash.svg")
    plt.close(fig)


if __name__ == "__main__":
    if "--extract" in sys.argv:
        from thesis.ephys.analyses.glm.flash_context import trial_data

        extract(trial_data)
    else:
        main()
