"""Do sharp transitions in V1 rate tuning concentrate at the 12 Hz category boundary?

Units, trials, window, response scale and controls match rate_tuning_step: all
non-noise single and multi-units, 0–1 s from the first flash, 2 sqrt(count + 3/8),
no baseline subtraction, non-boundary choice trials with exit time and video
motion. Controls (intercept, choice, post-exit fraction, their product, motion
in both half-seconds, linear trial drift) are profiled out by weighted least
squares. Rates have equal weight; trials within a rate have equal weight.

Each unit gets a sigmoid in flash rate, a + b / (1 + exp(-(rate - m) / s)),
by grid search over midpoint m (0–24 Hz) and 10–90% width; b is free in sign.
No trials lie between tested rates, so a steep midpoint inside a gap is not
identified. The fit is therefore classified only by its values at tested
rates: "step in gap g" if at least 80% of its change falls between two
adjacent tested rates, otherwise "graded". GRB006 gaps 4–5/5–6 and 18–19/19–20
are pooled to the 4–6 and 18–20 Hz gaps of the other sessions.

Included units: mean firing >= 2 spikes/s (flash rates weighted equally), rate
tuning beyond controls by an unweighted OLS F-test of one-hot rate (BH q < 0.05
over those units of all mice), and a sigmoid that captures at least half the
rate-related weighted sum of squares of one-hot rate.

Null: each included unit's smooth penalized spline (2 Hz knots, curvature by
leave-one-rate-out error on all trials, no category term) plus residuals
resampled across trials after removing per-rate residual means. The null keeps
center bias, unequal gaps, trial counts and the inclusion rule. The fitted
null passes more units than the data, so compare percentages of included units. A natural
spline can still bend steeply between 10 and 14 Hz, so the null is generous to
smooth tuning. Stability: share of within-rate trial bootstraps whose
classification stays in the observed gap. Sampling unit: units pooled over
four mice; a leave-GRB006-out check is reported. Choice is correlated with
category, so a choice control can absorb a category step. The whole analysis,
null included, is therefore repeated without the choice and choice x exit
controls. Example curves are back-transformed to spikes and divided by the
unit's mean firing rate.

Run: uv run python -m thesis.ephys.analyses.category_sigmoid --video-root DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import f as f_dist
from scipy.stats import false_discovery_control

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.behavior.trials import SESSIONS
from thesis.ephys.analyses import rate_tuning_step as tuning
from thesis.plotting import (
    CONCEPT_COLORS,
    FIGURE_STYLE,
    figure_path,
    label_panels,
    save_figure,
)

OUT = Path("results/category_sigmoid")
MIDPOINTS = np.arange(0.0, 24.01, 0.25)
WIDTHS = np.geomspace(0.2, 80, 36)  # 10–90% width (Hz)
GAPS = [(4, 6), (6, 8), (8, 10), (10, 14), (14, 16), (16, 18), (18, 20)]
STEP_SHARE = 0.8
MIN_RATE = 2.0  # spikes/s, rate-weighted mean over 0–1 s
# nuisance columns: choice, post-exit, choice x post-exit, motion 1st/2nd half, trial
CONTROL_SETS = {
    "choice_controlled": [0, 1, 2, 3, 4, 5],
    "no_choice_control": [1, 3, 4, 5],
}
NULL_REPS = 100
BOOTS = 200


def shapes(rate):
    scale = WIDTHS / (2 * np.log(9))
    m, s = np.meshgrid(MIDPOINTS, scale, indexing="ij")
    return 1 / (1 + np.exp(-(rate[:, None] - m.ravel()) / s.ravel()))


def gap_class(rate_values, curve):
    """Gap index (into GAPS) holding >= STEP_SHARE of the change, else -1."""
    jumps = np.abs(np.diff(curve))
    total = jumps.sum()
    k = int(jumps.argmax())
    if total <= 0 or jumps[k] < STEP_SHARE * total:
        return -1
    lo, hi = rate_values[k], rate_values[k + 1]
    return next(i for i, (a, b) in enumerate(GAPS) if a <= lo and hi <= b)


def _residualize(controls, w, *arrays):
    sw = np.sqrt(w)[:, None]
    q, _ = np.linalg.qr(controls * sw)
    out = []
    for x in arrays:
        xs = x * sw
        out.append(xs - q @ (q.T @ xs))  # weighted-scale residuals
    return out


def fit(rate, controls, w, y, g, onehot):
    """Best sigmoid per unit; returns shape index, share of one-hot rate SS."""
    gr, yr, hr = _residualize(controls, w, g, y, onehot)
    den = (gr**2).sum(0)
    ok = den > 1e-10
    score = np.full((g.shape[1], y.shape[1]), -np.inf)
    score[ok] = (gr[:, ok].T @ yr) ** 2 / den[ok, None]
    best = score.argmax(0)
    coef, *_ = np.linalg.lstsq(hr, yr, rcond=None)
    rate_ss = ((hr @ coef) ** 2).sum(0)
    return best, np.divide(
        score.max(0), rate_ss, out=np.zeros_like(rate_ss), where=rate_ss > 0
    )


def classify(rate_values, g_tested, best):
    return np.array([gap_class(rate_values, g_tested[:, b]) for b in best])


def f_test(rate, nuisance, y):
    controls = np.column_stack([np.ones(len(rate)), nuisance])
    rates = np.unique(rate)
    onehot = (rate[:, None] == rates[1:]).astype(float)
    sse = []
    for design in (controls, np.column_stack([controls, onehot])):
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        sse.append(((y - design @ coef) ** 2).sum(0))
    df1 = len(rates) - 1
    df2 = len(rate) - controls.shape[1] - df1
    stat = (sse[0] - sse[1]) / df1 / (sse[1] / df2)
    return f_dist.sf(stat, df1, df2)


def smooth_baseline(rate, nuisance, y):
    """Step-free penalized spline fit on all trials, curvature by leave-one-rate-out."""
    basis, rough = tuning.spline_terms(rate, 2)
    n_smooth = len(tuning.CURVATURE)
    loss = np.zeros((n_smooth, y.shape[1]))
    everything = np.ones(len(rate), bool)
    for hz in np.unique(rate):
        val = rate == hz
        pred, _ = tuning._path_predictions(
            everything & ~val, val, rate, nuisance, basis, rough, y
        )
        loss += ((pred[:n_smooth] - y[val]) ** 2).mean(1)
    pred, _ = tuning._path_predictions(
        everything, everything, rate, nuisance, basis, rough, y
    )
    return pred[loss.argmin(0), :, np.arange(y.shape[1])].T


def analyze(rate, nuisance, y, seed):
    rates, group, count = np.unique(rate, return_inverse=True, return_counts=True)
    w = 1 / (len(rates) * count[group])
    controls = np.column_stack([np.ones(len(rate)), nuisance])
    onehot = (rate[:, None] == rates[1:]).astype(float)
    g = shapes(rate)
    g_tested = shapes(rates)
    best, share = fit(rate, controls, w, y, g, onehot)
    gap = classify(rates, g_tested, best)
    p = f_test(rate, nuisance, y)

    rng = np.random.default_rng(seed)
    # Null: smooth tuning, resampled residuals, same fit and inclusion share.
    base = smooth_baseline(rate, nuisance, y)
    resid = y - base
    for i in range(len(rates)):
        resid[group == i] -= resid[group == i].mean(0)
    null_gap = np.empty((NULL_REPS, y.shape[1]), int)
    null_share = np.empty((NULL_REPS, y.shape[1]))
    null_p = np.empty((NULL_REPS, y.shape[1]))
    for r in range(NULL_REPS):
        sim = base + resid[rng.integers(len(rate), size=len(rate))]
        b, null_share[r] = fit(rate, controls, w, sim, g, onehot)
        null_gap[r] = classify(rates, g_tested, b)
        null_p[r] = f_test(rate, nuisance, sim)

    # Stability of observed steps under within-rate trial bootstrap.
    stepped = np.flatnonzero(gap >= 0)
    same = np.zeros(len(stepped))
    for _ in range(BOOTS):
        idx = np.concatenate(
            [rng.choice(np.flatnonzero(group == i), n) for i, n in enumerate(count)]
        )
        b, _ = fit(
            rate[idx], controls[idx], w[idx], y[idx][:, stepped], g[idx], onehot[idx]
        )
        same += classify(rates, g_tested, b) == gap[stepped]
    stability = np.full(len(gap), np.nan)
    stability[stepped] = same / BOOTS

    m_idx, w_idx = np.unravel_index(best, (len(MIDPOINTS), len(WIDTHS)))
    return dict(
        p_rate=p,
        share=share,
        gap=gap,
        midpoint=MIDPOINTS[m_idx],
        width=WIDTHS[w_idx],
        stability=stability,
        null_gap=null_gap,
        null_share=null_share,
        null_p=null_p,
        example_data=dict(rate=rate, nuisance=nuisance, y=y, w=w),
    )


def session_results(session, video_root):
    """One result per control set; the no-choice set drops choice and choice x exit."""
    units, rate, nuisance, spikes, info = tuning.session_inputs(session, video_root)
    y = 2 * np.sqrt(spikes + 3 / 8)
    rates = np.unique(rate)
    # 0–1 s window: mean count is spikes/s. Rates weighted equally.
    mean_rate = np.mean([spikes[rate == hz].mean(0) for hz in rates], axis=0)
    seed = 20261209 + SESSIONS.index(session)
    out = {}
    for name, cols in CONTROL_SETS.items():
        out[name] = dict(
            session=session,
            subject=info["subject"],
            units=units[["probe_num", "unit_id"]].astype(int).to_dict("records"),
            mean_rate=mean_rate,
            **analyze(rate, nuisance[:, cols], y, seed),
        )
    print(session, len(units), flush=True)
    return out


def gap_counts(gap, keep):
    return np.array([np.count_nonzero(keep & (gap == i)) for i in range(-1, len(GAPS))])


def _cat(rows, key, r=None):
    return np.concatenate([row[key] if r is None else row[key][r] for row in rows])


def _included(rows, p, share):
    firing = _cat(rows, "mean_rate") >= MIN_RATE
    q = np.ones_like(p)
    q[firing] = false_discovery_control(p[firing], method="bh")
    return (q < 0.05) & (share >= 0.5), firing


def _null_counts(rows):
    """Per null replicate, pooled counts using the same inclusion rule."""
    reps = []
    for r in range(NULL_REPS):
        keep, _ = _included(rows, _cat(rows, "null_p", r), _cat(rows, "null_share", r))
        reps.append(gap_counts(_cat(rows, "null_gap", r), keep))
    return np.array(reps)


def pooled(rows):
    keep, firing = _included(rows, _cat(rows, "p_rate"), _cat(rows, "share"))
    observed = gap_counts(_cat(rows, "gap"), keep)
    null = _null_counts(rows)
    pct_null = 100 * null / null.sum(1, keepdims=True)
    pct = 100 * observed / observed.sum()
    return dict(
        keep=keep,
        firing=firing,
        observed=observed,
        pct=pct,
        pct_null=pct_null,
        p_boundary=float((1 + (pct_null[:, 4] >= pct[4]).sum()) / (1 + NULL_REPS)),
    )


def _example_curve(row, unit):
    """Sigmoid and rate means at mean controls (rate-weighted), for display."""
    d = row["example_data"]
    rate, y, w = d["rate"], d["y"][:, unit], d["w"]
    controls = np.column_stack([np.ones(len(rate)), d["nuisance"]])
    s = row["width"][unit] / (2 * np.log(9))
    g = 1 / (1 + np.exp(-(rate - row["midpoint"][unit]) / s))
    design = np.column_stack([controls, g])
    coef = np.linalg.lstsq(design * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    ref = w @ controls
    adjusted = y - (controls - ref) @ coef[:-1]
    grid = np.linspace(3.5, 20.5, 400)
    curve = ref @ coef[:-1] + coef[-1] / (
        1 + np.exp(-(grid - row["midpoint"][unit]) / s)
    )
    rates = np.unique(rate)
    means = np.array([adjusted[rate == hz].mean() for hz in rates])
    sems = np.array(
        [adjusted[rate == hz].std(ddof=1) / np.sqrt((rate == hz).sum()) for hz in rates]
    )
    # Back-transform curve and rate means the same way: spike counts (= spikes/s
    # over 1 s) divided by the unit mean. SEM by the delta method.
    norm = row["mean_rate"][unit]
    curve = ((curve / 2) ** 2 - 3 / 8) / norm
    sems = means / 2 * sems / norm
    means = ((means / 2) ** 2 - 3 / 8) / norm
    return grid, curve, rates, means, sems


def _gap_panel(ax, res, color, top, labels, title):
    x = np.arange(len(GAPS))
    lo, hi = np.percentile(res["pct_null"][:, 1:], [2.5, 97.5], axis=0)
    ax.bar(x, hi - lo, bottom=lo, width=0.6, color="0.85")
    ax.plot(x, res["pct"][1:], "o", color=color, ms=6)
    ax.axvspan(2.5, 3.5, color=color, alpha=0.08, lw=0)
    ax.set_xticks(x, [f"{a}–{b}" for a, b in GAPS], fontsize=6.5, rotation=45)
    ax.set(xlabel="gap between tested flash rates (Hz)", ylim=(0, top))
    ax.set_title(
        f"{title}\n{res['keep'].sum()} tuned units, {res['pct'][0]:.0f}% graded",
        fontsize=8,
    )
    if labels:
        ax.text(
            3,
            top * 0.97,
            "category\nboundary",
            ha="center",
            va="top",
            fontsize=7,
            color=color,
        )
        ax.text(
            5.6,
            top * 0.97,
            "smooth tuning,\nno step\n(null 95%)",
            ha="center",
            va="top",
            fontsize=7,
            color="0.45",
        )
        ax.text(
            4.35,
            res["pct"][4],
            "observed",
            ha="left",
            va="center",
            fontsize=7,
            color=color,
        )


def plot(results):
    color = CONCEPT_COLORS["visual"]
    rows, res = results["choice_controlled"]
    gap_all, stab, share = (
        _cat(rows, "gap"),
        _cat(rows, "stability"),
        _cat(rows, "share"),
    )
    keep = res["keep"]
    offsets = np.cumsum([0] + [len(r["gap"]) for r in rows])
    graded = np.flatnonzero(keep & (gap_all == -1))
    boundary = np.flatnonzero(keep & (gap_all == 3))
    picks = [graded[share[graded].argmax()], boundary[np.nanargmax(stab[boundary])]]
    titles = ["graded", f"best boundary step\n(stable in {stab[picks[1]]:.0%})"]
    top = 1.3 * max(
        np.percentile(r["pct_null"][:, 1:], 97.5, axis=0).max()
        for _, r in results.values()
    )
    with plt.rc_context(FIGURE_STYLE):
        fig = plt.figure(figsize=(7.4, 2.9), layout="constrained")
        sub = fig.subfigures(1, 2, width_ratios=[1.1, 1.9])
        ex = sub[0].subplots(1, 2, sharex=True)
        for ax, idx, title in zip(ex, picks, titles, strict=True):
            s = np.searchsorted(offsets, idx, side="right") - 1
            grid, curve, rates, means, sems = _example_curve(rows[s], idx - offsets[s])
            ax.axvline(tuning.CATEGORY_BOUNDARY_HZ, ls="--", lw=0.8, color="0.6")
            ax.plot(grid, curve, color=color, lw=1.6)
            ax.errorbar(
                rates,
                means,
                sems,
                fmt="o",
                ms=3,
                color="0.15",
                elinewidth=0.8,
                capsize=0,
            )
            ax.set_title(title, fontsize=8)
            ax.set(xticks=[4, 12, 20], xlabel="flash rate (Hz)")
        ex[0].set_ylabel("firing rate ÷ unit mean")
        bx, cx = sub[1].subplots(1, 2, sharey=True)
        _gap_panel(bx, res, color, top, True, "choice controlled")
        _gap_panel(
            cx,
            results["no_choice_control"][1],
            color,
            top,
            False,
            "choice not controlled",
        )
        bx.set_ylabel("tuned units with a step there (%)")
        label_panels([ex[0], bx, cx], x=-0.2)
        output = OUT / "category_sigmoid"
        fig.savefig(figure_path(output).with_suffix(".pdf"), bbox_inches="tight")
        return save_figure(fig, output)


def summarize(rows, res):
    labels = ["graded"] + [f"{a}-{b}" for a, b in GAPS]
    keep, stab, gap = res["keep"], _cat(rows, "stability"), _cat(rows, "gap")
    tuned_all = _included(rows, _cat(rows, "p_rate"), np.ones(len(keep)))[0]
    boundary = keep & (gap == 3)
    sizes = np.cumsum([len(r["gap"]) for r in rows])[:-1]
    per_mouse = {}
    for r, k, gp in zip(rows, np.split(keep, sizes), np.split(gap, sizes), strict=True):
        per_mouse[r["subject"]] = dict(
            included=int(k.sum()), boundary=int((k & (gp == 3)).sum())
        )
    without_006 = pooled([r for r in rows if r["subject"] != "GRB006"])
    return dict(
        n_units=len(keep),
        n_firing_ge_2=int(res["firing"].sum()),
        n_rate_tuned=int(tuned_all.sum()),
        n_included=int(keep.sum()),
        per_mouse=per_mouse,
        observed={k: int(v) for k, v in zip(labels, res["observed"], strict=True)},
        observed_pct={k: float(v) for k, v in zip(labels, res["pct"], strict=True)},
        null_pct_median={
            k: float(v)
            for k, v in zip(labels, np.median(res["pct_null"], 0), strict=True)
        },
        null_pct_95={
            k: np.percentile(res["pct_null"][:, i], [2.5, 97.5]).tolist()
            for i, k in enumerate(labels)
        },
        boundary_p_one_sided=res["p_boundary"],
        boundary_stability_median=float(np.nanmedian(stab[boundary]))
        if boundary.any()
        else None,
        boundary_stable_80=int((stab[boundary] >= 0.8).sum()),
        without_grb006=dict(
            n_included=int(without_006["keep"].sum()),
            boundary_pct=float(without_006["pct"][4]),
            null_pct_95=np.percentile(
                without_006["pct_null"][:, 4], [2.5, 97.5]
            ).tolist(),
            boundary_p_one_sided=without_006["p_boundary"],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--video-root", type=Path, default=Path("results/glm"))
    args = parser.parse_args()
    per_session = [session_results(s, args.video_root) for s in SESSIONS]
    results = {}
    for name in CONTROL_SETS:
        rows = [r[name] for r in per_session]
        results[name] = (rows, pooled(rows))
    summary = {name: summarize(*results[name]) for name in CONTROL_SETS}
    summary.update(min_rate_spikes_s=MIN_RATE, null_reps=NULL_REPS, bootstraps=BOOTS)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "category_sigmoid.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(plot(results))


if __name__ == "__main__":
    main()
