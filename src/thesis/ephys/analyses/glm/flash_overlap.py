"""Is the post-exit time slope explained by overlapping flash responses?

Same completed, nonoverlapping trials, stable quality-1 units >=2 Hz of either
sign with fit exclusions, recorded flash pulses and valid pre-choice
windows as flash_exit_time. Exclude in-port and train-first targets. Regress
normalized firing 30–120 ms minus local −40–0 ms on time since exit per 100 ms,
within identical neighboring flash patterns in each session. Include all
neighbors even if ineligible as targets. Average sessions within mouse, then
use paired mouse estimates for inference. Matching controls flash timing,
not changes in the size or duration of neighboring responses.

Run after flash_exit_time. On the data host pipe the mouse/date pairs as a
JSON array into this module with --extract and save stdout as
results/flash_trains.jsonl. Run locally without arguments.
"""

import json
import sys
from pathlib import Path

import numpy as np

from thesis.ephys.analyses.glm.flash_exit_time import (
    ROOT,
    load_sessions,
    summarize,
    within,
)


def extract():
    import contextlib

    with contextlib.redirect_stdout(sys.stderr):
        from thesis.ephys.trials import build_trial_table
    for m, d in json.load(sys.stdin):
        with contextlib.redirect_stdout(sys.stderr):
            t = build_trial_table(m, d, include_frames=False)
            trains = {
                int(r.trial_num): list(map(float, r.stim_pulse_times_s))
                for r in t.itertuples()
                if hasattr(r.stim_pulse_times_s, "__len__")
            }
        print(json.dumps([m, d, trains]), flush=True)


def neighbors(e, trains):
    rows = []
    for trial, rank, gap, ms, onset, *_ in e:
        times = np.asarray(trains[str(int(trial))])
        rel = (times - times[0]) * 1000 - onset
        j = np.argmin(abs(rel))
        slots = np.rint(rel / 40).astype(int)
        if abs(rel[j]) > 1e-4 or not j or slots[j - 1] * -40 != gap:
            raise ValueError("Target or preceding interval mismatch")
        if np.any(np.diff(slots) <= 0) or np.max(abs(rel - slots * 40)) > 10:
            raise ValueError("Unexpected flash grid")
        rows.append(np.isin([-6, -5, -4, -3, -2, -1, 1, 2], slots))
    return np.array(rows)


def fit(e, pattern):
    # Eliminate one intercept per observed pattern. Singletons and groups
    # without time variation provide no information about the slope.
    _, idx, n = np.unique(pattern, axis=0, return_inverse=True, return_counts=True)
    pre, post = e[:, 6:].T
    z = within(np.column_stack((e[:, 3] / 100, post - pre, pre, post)), idx)
    x = z[:, 0]
    if x @ x < 1e-9:
        raise ValueError("No within-pattern timing variation")
    return dict(
        beta=(x @ z[:, 1:] / (x @ x)).tolist(),
        n=len(x),
        repeated=int((n[idx] > 1).sum()),
        ss=float(x @ x),
    )


def analyze(e, trains):
    p = neighbors(e, trains)
    quiet = ~p[:, -2:].any(1)
    models = {
        "previous": fit(e, e[:, 2]),
        "matched": fit(e, p[:, 2:]),
        "long": fit(e, p),
        "spaced": fit(
            e[quiet & (e[:, 2] == 120)], np.ones(int((quiet & (e[:, 2] == 120)).sum()))
        ),
        "quiet": fit(e[quiet], p[quiet, 2:6]),
    }
    return models, int((quiet & (e[:, 2] == 120)).sum())


def main():
    sessions = load_sessions()
    trains = {
        (m, d): t
        for m, d, t in map(
            json.loads, (ROOT / "flash_trains.jsonl").read_text().splitlines()
        )
    }
    assert sessions.keys() == trains.keys()
    mice = sorted({m for m, d in sessions})
    rows = []
    for (m, d), e in sessions.items():
        fits, sparse = analyze(e, trains[m, d])
        rows.append(dict(mouse=m, date=d, fits=fits, sparse=sparse))
    values = {
        k: np.array(
            [
                np.mean([r["fits"][k]["beta"] for r in rows if r["mouse"] == m], 0)
                for m in mice
            ]
        )
        for k in rows[0]["fits"]
    }
    values["change"] = values["matched"] - values["previous"]
    summary = {k: summarize(v) for k, v in values.items()}
    old = json.loads((ROOT / "flash_exit_time.json").read_text())
    np.testing.assert_allclose(
        values["previous"][:, 0], old["slopes"]["all"]["rise"]["mice"]
    )
    report = dict(mice=mice, summary=summary, sessions=rows)
    (ROOT / "flash_overlap.json").write_text(json.dumps(report, indent=2))
    plot(report)


def plot(report):
    import matplotlib.pyplot as plt

    from thesis.plotting import (
        OBSERVED_COLOR,
        REFERENCE_COLOR,
        SLIDE_STYLE,
        label_panels,
        mouse_effects,
        save_figure,
    )

    s = {k: v["rise"] for k, v in report["summary"].items()}
    with plt.rc_context(SLIDE_STYLE):
        fig, (a, b) = plt.subplots(
            1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1, 1.15]}
        )
        fig.subplots_adjust(wspace=0.75)
        keys = ["previous", "matched"]
        mouse_effects(
            a,
            [s[k]["mice"] for k in keys],
            report["mice"],
            intervals=[s[k]["ci"] for k in keys],
        )
        a.axhline(0, color=REFERENCE_COLOR, lw=1, zorder=0)
        a.set_xticks([0.1, 1.1], ["same previous\nIFI", "same flashes\naround it"])
        a.set_ylabel("change of the response\nper 100 ms (÷ mean rate)")
        b.axvline(0, color=REFERENCE_COLOR, ls="--", lw=1, zorder=0)
        labels = {
            "previous": "same previous IFI",
            "matched": "same flashes around it",
            "long": "same, longer history",
            "quiet": "no next flash < 120 ms",
            "spaced": "both gaps ≥ 120 ms",
        }
        for i, k in enumerate(labels):
            b.hlines(i, *s[k]["ci"], color=OBSERVED_COLOR, lw=1.8)
            b.plot(s[k]["mean"], i, "o", ms=7, color=OBSERVED_COLOR)
        b.set(
            ylim=(4.5, -0.5),
            yticks=range(5),
            yticklabels=labels.values(),
            xlabel="change of the response per 100 ms\n(÷ mean rate)",
        )
        label_panels([a], x=-0.3, y=1.03, size=17)
        label_panels([None, b], x=-0.52, y=1.03, size=17)
        save_figure(fig, Path("figures/flash_overlap"))


if __name__ == "__main__":
    extract() if "--extract" in sys.argv else main()
