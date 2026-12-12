"""The post-exit minus in-port flash response with the mouse as the sampling unit.

Question (2026-12-11): the units of one mouse are not independent samples (one
probe site, one session, one behavior). Is the post-exit flash response larger
than the in-port flash response when the mouse is the sampling unit, and how
many mice give a test with enough power?

Measure, units, baseline, alignment and exclusions: those of `mouse_count`
(`in_port_vs_exit`, observed values only). For each unit and each IFI group,
the post-exit minus the in-port flash response (window peak of each condition
minus the -40 to 0 ms baseline of the in-port flashes of the same IFI group;
firing rate ÷ unit mean firing rate); units with a mean firing rate of
`in_port_vs_exit.MIN_RATE_HZ` or more and a value in both periods. The pairing
is by unit.

Comparison: the mean difference against 0, in each IFI group, with a mixed
model: value = mean + mouse + unit, the mouse a random effect (normal, SD
"between mice"), the unit the residual (SD "between units"). REML fit. The
test of the mean is a t-test with (mice - 1) degrees of freedom: with few
mice a normal test is too optimistic. The JSON also has the t-test over the
mouse means (the same test when the mice have equal unit counts) and the
likelihood-ratio test of the mouse term (do the mice differ from each other?).
Sampling unit: the mouse.

Power simulation, `REPS` made-up experiments for each condition, two-sided
test at `ALPHA`:

- A mouse is the mean + a normal draw with the SD between mice; its units are
  draws, with replacement, from the unit residuals of today's mice (each unit
  minus the mean of its mouse, all mice pooled, so the tails of the real units
  stay). The test is the t-test over the mouse means.
- b: the power of a new experiment against its number of mice, if the mean
  and the two SDs are exactly those of today's fit; the units for each mouse
  are the median of today's mice.
- c: the same question with today's mice kept and with the uncertainty of an
  estimate from few mice: the SD between mice and the mean are drawn from
  their uncertainty given today's mouse means (variance × (mice - 1) / χ²,
  then a normal mean), new mice are made up to reach the number of mice, and
  the test is on today's and the new mice together. It starts at one mouse
  more than today. It does not go to 1 with more mice: in a part of the draws
  the true mean is near 0.
- d: the power of b at `UNITS_AT_MICE` mice against the units for each mouse.

Limits: the SD between mice is an estimate from 4 mice; c shows how much this
matters. A new mouse is assumed to be like today's mice (same mean, same
spread, one session). The unit residuals of all mice are pooled.

Panels: a, the mean ± SEM of each mouse (marker = mouse) and the mixed-model
mean with its 95% interval, each IFI group; b, c, d as above.

Writes results/glm/models/<model>/mouse_power.json and
figures/glm/models/<model>/mouse_power.svg; run `checks` first:

    uv run python -m thesis.ephys.analyses.glm.mouse_power
"""

from __future__ import annotations

import argparse
import json
import pickle

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import optimize, stats

from thesis.ephys.analyses.glm.checks import OUT
from thesis.ephys.analyses.glm.mouse_count import differences
from thesis.plotting import (
    FIGURE_STYLE,
    OBSERVED_COLOR,
    REFERENCE_COLOR,
    label_panels,
    mouse_marker,
    save_figure,
)

ALPHA = 0.05
POWER = 0.8  # the JSON gives the fewest mice with this power
MICE = tuple(range(4, 11))
UNITS = (25, 50, 100, 200, 400)
UNITS_AT_MICE = 6
REPS = 5000


def mixed_model(groups: list[np.ndarray]) -> dict:
    """REML fit of value = mean + mouse + unit; `groups` holds the units of each mouse."""
    n = np.array([len(g) for g in groups], float)
    means = np.array([g.mean() for g in groups])
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)

    def parts(log_variances):
        mouse, unit = np.exp(log_variances)
        w = n / (unit + n * mouse)  # 1 / variance of each mouse mean
        mean = (w * means).sum() / w.sum()
        loss = (  # -2 × the restricted log likelihood, without its constant
            ((n - 1) * np.log(unit)).sum()
            - np.log(w / n).sum()
            + np.log(w.sum())
            + ssw / unit
            + (w * (means - mean) ** 2).sum()
        )
        return loss, mean, w.sum()

    start = np.log([means.var(ddof=1), ssw / (n.sum() - len(n))])
    best = optimize.minimize(lambda v: parts(v)[0], start, method="Nelder-Mead")
    loss, mean, weight = parts(best.x)
    mouse, unit = np.exp(best.x)
    se, df = 1 / np.sqrt(weight), len(n) - 1
    half = stats.t.ppf(1 - ALPHA / 2, df) * se
    # The same model without the mouse term: one variance, in closed form.
    total = ((np.concatenate(groups) - np.concatenate(groups).mean()) ** 2).sum()
    loss_no_mouse = (n.sum() - 1) * (np.log(total / (n.sum() - 1)) + 1) + np.log(
        n.sum()
    )
    return {
        "mean": float(mean),
        "se": float(se),
        "interval_95": [float(mean - half), float(mean + half)],
        "p": float(2 * stats.t.sf(abs(mean / se), df)),
        "sd_between_mice": float(np.sqrt(mouse)),
        "sd_between_units": float(np.sqrt(unit)),
        "fraction_of_variance_between_mice": float(mouse / (mouse + unit)),
        # A variance cannot be below 0, so the null is half χ²(0), half χ²(1).
        "p_mouse_term": float(0.5 * stats.chi2.sf(max(loss_no_mouse - loss, 0), 1)),
        "mouse_means": means.tolist(),
        "mouse_sems": [float(g.std(ddof=1) / np.sqrt(len(g))) for g in groups],
        "p_t_test_over_mouse_means": float(stats.ttest_1samp(means, 0).pvalue),
    }


def p_values(means: np.ndarray) -> np.ndarray:
    """Two-sided t-test over the mouse means of each made-up experiment (row)."""
    m = means.shape[1]
    t = means.mean(1) / (means.std(1, ddof=1) / np.sqrt(m))
    return 2 * stats.t.sf(np.abs(t), m - 1)


def made_up_mice(rng, mean, sd_mouse, residuals, n_mice: int, n_units: int):
    """Return the mouse means of `REPS` made-up experiments (experiment, mouse)."""
    noise = np.empty((REPS, n_mice))
    for i in range(n_mice):  # one mouse at a time: the full index array is large
        draws = rng.integers(0, len(residuals), (REPS, n_units))
        noise[:, i] = residuals[draws].mean(1)
    return mean + sd_mouse * rng.standard_normal((REPS, n_mice)) + noise


def fewest(power_by_mice: dict) -> int | None:
    """Return the fewest mice from which the power stays at `POWER` or more."""
    enough = None
    for m, p in sorted(power_by_mice.items(), reverse=True):
        if p < POWER:
            break
        enough = m
    return enough


def power(groups: list[np.ndarray], fit: dict, seed: int) -> dict:
    """Return the power values of panels b, c and d for one IFI group."""
    rng = np.random.default_rng(seed)
    residuals = np.concatenate([g - g.mean() for g in groups])
    n_units = int(np.median([len(g) for g in groups]))
    mean, sd_mouse = fit["mean"], fit["sd_between_mice"]

    def significant(means) -> float:
        return float((p_values(means) < ALPHA).mean())

    new = {
        m: significant(made_up_mice(rng, mean, sd_mouse, residuals, m, n_units))
        for m in MICE
    }
    by_units = {
        u: significant(made_up_mice(rng, mean, sd_mouse, residuals, UNITS_AT_MICE, u))
        for u in UNITS
    }
    # c: today's mice stay; the mean and the SD between mice are uncertain.
    today = np.array(fit["mouse_means"])
    k = len(today)
    variance = today.var(ddof=1) * (k - 1) / rng.chisquare(k - 1, REPS)
    mean_draw = today.mean() + np.sqrt(variance / k) * rng.standard_normal(REPS)
    sd_draw = np.sqrt(np.maximum(variance - fit["sd_between_units"] ** 2 / n_units, 0))
    kept = {}
    for m in (m for m in MICE if m > k):
        added = made_up_mice(
            rng, mean_draw[:, None], sd_draw[:, None], residuals, m - k, n_units
        )
        kept[m] = significant(np.concatenate([np.tile(today, (REPS, 1)), added], 1))
    return {
        "units_for_each_mouse": n_units,
        "new_experiment": new,
        "todays_mice_kept": kept,
        f"by_units_at_{UNITS_AT_MICE}_mice": by_units,
        "fewest_mice_new_experiment": fewest(new),
        "fewest_mice_todays_mice_kept": fewest(kept),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", nargs="?", default="M5")
    model = parser.parse_args().model
    data = pickle.loads((OUT / model / "checks_units.pkl").read_bytes())
    mice = [d["subject"] for d in data]
    report = {
        "model": model,
        "mice": mice,
        "alpha": ALPHA,
        "power": POWER,
        "repeats": REPS,
        "panels": {},
    }
    for k, (panel, groups) in enumerate(differences(data).items()):
        fit = mixed_model(groups)
        result = {
            "units": dict(zip(mice, map(len, groups), strict=True)),
            "mixed_model": fit,
            **power(groups, fit, seed=k),
        }
        report["panels"][panel] = result
        print(
            f"{panel}: mean {fit['mean']:.2f} "
            f"[{fit['interval_95'][0]:.2f}, {fit['interval_95'][1]:.2f}], "
            f"p {fit['p']:.3f}; SD between mice {fit['sd_between_mice']:.2f}, "
            f"between units {fit['sd_between_units']:.2f}; "
            f"mouse term p {fit['p_mouse_term']:.1e}; "
            f"mice for {POWER:.0%} power: new {result['fewest_mice_new_experiment']}, "
            f"today's kept {result['fewest_mice_todays_mice_kept']}",
            flush=True,
        )
    out = OUT / model / "mouse_power.json"
    out.write_text(json.dumps(report, indent=2))
    print(out)
    plot(report, model)


def plot(report: dict, model: str) -> None:
    panels, mice = list(report["panels"]), report["mice"]
    # One gray for each IFI group: light for the shortest IFI, black for the longest.
    grays = [*(str(g) for g in np.linspace(0.78, 0.35, len(panels) - 1)), "0"]
    with plt.rc_context(FIGURE_STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(7.4, 5.4), layout="constrained")
        (a, b), (c, d) = axes
        offsets = np.linspace(-0.3, 0.12, len(mice))
        for x, panel in enumerate(panels):
            fit = report["panels"][panel]["mixed_model"]
            for j, mouse in enumerate(mice):
                a.errorbar(
                    x + offsets[j], fit["mouse_means"][j], fit["mouse_sems"][j],
                    marker=mouse_marker(mouse, j), ms=5, mfc="white", mew=1,
                    color=OBSERVED_COLOR, lw=0.8,
                )  # fmt: skip
            low, high = fit["interval_95"]
            a.plot([x + 0.3] * 2, [low, high], color=OBSERVED_COLOR, lw=1.4)
            a.plot(x + 0.3, fit["mean"], "D", ms=5.5, color=OBSERVED_COLOR)
            a.text(
                x, 1.01, f"{fit['p']:.3f}", transform=a.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=6,
            )  # fmt: skip
        a.text(
            -0.02, 1.01, "p =", transform=a.transAxes, ha="right", va="bottom",
            fontsize=6,
        )  # fmt: skip
        a.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.8)
        a.set_xticks(range(len(panels)), [p.removesuffix(" ms") for p in panels])
        a.set_xlabel(
            "IFI (ms)\nopen: each mouse (mean ± SEM)\n"
            "filled: mixed model (mean, 95% interval)"
        )
        a.set_ylabel("post-exit − in-port flash response\n(firing rate ÷ mean)")

        for gray, panel in zip(grays, panels, strict=True):
            result = report["panels"][panel]
            for axis, key in (
                (b, "new_experiment"),
                (c, "todays_mice_kept"),
                (d, f"by_units_at_{UNITS_AT_MICE}_mice"),
            ):
                x = [int(v) for v in result[key]]
                axis.plot(x, list(result[key].values()), "o-", color=gray, ms=3, lw=1.2)
        for row, (gray, panel) in enumerate(
            zip(["0.3", *grays], ["IFI", *panels], strict=True)
        ):
            b.text(
                1.03, 1.0 - 0.09 * row, panel, color=gray, transform=b.transAxes,
                ha="left", va="top", fontsize=7,
            )  # fmt: skip
        for axis, title in (
            (b, "new experiment,\ntoday's estimates exact"),
            (c, f"today's {len(mice)} mice kept,\nestimates uncertain"),
            (d, f"new experiment, {UNITS_AT_MICE} mice"),
        ):
            axis.axhline(report["power"], color=REFERENCE_COLOR, ls="--", lw=0.8)
            axis.set_ylim(0, 1.03)
            axis.set_ylabel(f"power (p < {report['alpha']})")
            axis.set_title(title, fontsize=7.5)
        for axis in (b, c):
            axis.set_xticks(MICE)
            axis.set_xlabel("number of mice")
        d.set_xscale("log")
        d.set_xticks(UNITS, [str(u) for u in UNITS])
        d.minorticks_off()
        d.set_xlabel("units for each mouse")
        label_panels(axes.ravel(), x=-0.22, y=1.08)
        print(save_figure(figure, OUT / model / "mouse_power"))


if __name__ == "__main__":
    main()
