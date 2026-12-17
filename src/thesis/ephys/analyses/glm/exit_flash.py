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

    from thesis.plotting import (
        CONCEPT_COLORS,
        OBSERVED_COLOR,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        mouse_curves,
        mouse_effects,
        save_figure,
    )

    blue = CONCEPT_COLORS["visual"]
    traces = np.array(report["traces"])
    t = np.arange(-245, 200, 10)
    with plt.rc_context(SLIDE_STYLE):
        fig, (a, b, c) = plt.subplots(
            1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.6, 1, 1]}
        )
        fig.subplots_adjust(wspace=0.5)
        a.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        for i, color in enumerate([blue, OBSERVED_COLOR]):
            mouse_curves(a, t, traces[:, i], color)
        top = a.get_ylim()[1]
        a.plot([-120, -30], [top, top], color=blue, lw=5, solid_capstyle="butt")
        a.text(-245, top, "flash here", color=blue, va="center")
        a.text(-245, top * 0.93, "no flash here", va="center")
        a.set(
            xlim=(-250, 200),
            xticks=[-200, -100, 0, 100, 200],
            xlabel="time from exit (ms)",
            ylabel="firing rate (÷ mean rate)",
        )
        e = report["effects"]
        for ax, keys, ticks, label in [
            (
                b,
                ["no_flash", "flash"],
                ["no flash", "flash"],
                "rise around the exit\n(÷ mean rate)",
            ),
            (
                c,
                ["in_port", "adjusted"],
                ["320 ms\nearlier", "at the\nexit"],
                "rise, flash minus no flash\n(÷ mean rate)",
            ),
        ]:
            ax.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
            mouse_effects(
                ax,
                [e[k]["mice"] for k in keys],
                report["mice"],
                intervals=[e[k]["ci"] for k in keys],
            )
            ax.set_xticks([0.1, 1.1], ticks)
            ax.set_ylabel(label)
        b.get_xticklabels()[1].set_color(blue)
        label_panels([a], x=-0.17, y=1.03, size=17)
        label_panels([None, b, c], x=-0.34, y=1.03, size=17)
        save_figure(fig, Path("figures/exit_flash"))


if __name__ == "__main__":
    if "--extract" in sys.argv:
        from thesis.ephys.analyses.glm.flash_context import trial_data

        extract(trial_data)
    else:
        main()
