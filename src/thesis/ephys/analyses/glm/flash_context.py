"""Test preceding IFI (40, 80, 120 ms) by flash context in recorded mice.

Observed flashes in port, first after exit, later after exit. Use completed,
nonoverlapping, probe-covered trials and valid -40 to 120 ms windows, with
in-port windows ending before exit. Skip trial-first flashes. Use the newest
sorting, quality 1, stability 0, fit exclusions and >=2 Hz over valid bins.
Average 30-120 ms firing divided by each unit's mean, with and without local
-40 to 0 ms subtraction. Require all nine cells. Sessions are repeated within
mice. Weight mice equally for the primary GG-corrected repeated-measures
test. The sensitivity model weights mouse means by their precision. No camera or GLM fit is needed.

Run with --extract on the data host and redirect stdout to results/flash_context.jsonl.
Run without arguments to analyze those summaries. For flash_onset only,
--onset-extract reads onset_targets.json on stdin and retains crossing windows.
"""

import json
import sys
from pathlib import Path

import numpy as np


def trial_data(mouse, date):

    from thesis.ephys.analyses.glm import dmat
    from thesis.ephys.trials import build_trial_table

    t = build_trial_table(mouse, date, include_frames=False)
    from chipmunk import Chipmunk

    completed = (
        Chipmunk.trial_query(subject_name=mouse, session_name=date)
        & "early_withdrawal=0"
        & "response in (-1,1)"
    )
    task, settings, rewarded = completed.fetch(
        "setting_task_mode", "setting_modalities", "rewarded_modality"
    )
    modes = sorted(set(map(str, settings)))
    if (
        set(task) != {"discrimination"}
        or modes != ["visual"]
        or set(rewarded) != {"visual"}
    ):
        raise ValueError("Expected visual discrimination trials")
    t = t[t.response.isin([-1, 1]) & t.early_withdrawal.eq(0)].copy()
    t["first"] = t.stim_pulse_times_s.str[0]
    cols = ["center_entry_s", "first", "center_exit_s", "response_port_entry_s"]
    t = t.dropna(subset=cols)
    if (np.diff(t[cols].to_numpy(), axis=1) < 0).any():
        raise ValueError("event order")
    chosen = []
    stop = -np.inf
    for i, a in t["first"].items():
        if a - dmat.PRE_S >= stop:
            chosen.append(i)
            stop = a + dmat.POST_S
    t = t.loc[chosen]
    align = t["first"].to_numpy(float)
    centers = dmat.trial_bins(align)["relative_bin_centers_s"]
    valid = centers[None, :] <= (t.response_port_entry_s.to_numpy() - align)[:, None]
    return t, align, centers, valid, modes


def session(mouse, date, *, include_crossing=False):
    from thesis.ephys.analyses.glm import dmat, fit
    from thesis.ephys.analyses.glm.flash_recovery import LAGS_MS

    t, align, centers, valid, modes = trial_data(mouse, date)
    rows = []
    keys = []
    errors = []
    events = []
    for i, trial in enumerate(t.itertuples()):
        times = np.asarray(trial.stim_pulse_times_s)
        rank = 0
        for j, time in enumerate(times):
            rank += int(time >= trial.center_exit_s)
            if not j:
                continue
            gap = (time - times[j - 1]) / dmat.FLASH_SLOT_S
            errors.append(abs(gap - round(gap)))
            if round(gap) not in (1, 2, 3):
                continue
            ix = (
                int(np.rint((time - align[i] - centers[0]) / dmat.BINWIDTH_S)) + LAGS_MS
            )
            if ix[0] < 0 or ix[-1] >= len(centers) or not valid[i, ix].all():
                continue
            if (
                not include_crossing
                and not rank
                and centers[ix[-1]] >= trial.center_exit_s - align[i]
            ):
                continue
            rows.append(i * len(centers) + ix)
            events.append(
                [
                    int(trial.trial_num),
                    rank,
                    round(gap) * 40,
                    (time - trial.center_exit_s) * 1000,
                    (time - align[i]) * 1000,
                    (trial.response_port_entry_s - time) * 1000,
                ]
            )
            keys.append((round(gap) - 1) * 3 + min(rank, 2))
    counts = np.bincount(keys, minlength=9)
    info = dict(
        trials=len(t),
        modes=modes,
        counts=counts.tolist(),
        gap_error_ms=float(max(errors) * 40),
        duration=float(t.stim_duration_s.median()),
        rates=int(t.visual_stim_rate_hz.nunique()),
    )
    if counts.min() == 0:
        return dict(info, error="empty cell")
    rows = np.array(rows)
    units = fit.analysis_units(
        dict(metadata=dict(subject_name=mouse, session_name=date)), "all"
    )
    traces = []
    for u in units:
        y = fit.build_unit_counts(align, u["spike_times"])
        scale = y[valid.ravel()].mean()
        if scale / dmat.BINWIDTH_S < 2:
            continue
        traces.append(y[rows].reshape(len(rows), 16, 10).mean(2) / scale)
    if not traces:
        return dict(info, error="no eligible units")
    psth = np.mean(traces, axis=0)
    return dict(
        info,
        units=len(traces),
        # Trial, rank, IFI, ms from exit, ms from train onset, ms to choice,
        # and normalized pre-flash and post-flash rates.
        events=np.column_stack(
            (events, psth[:, :4].mean(1), psth[:, 7:].mean(1))
        ).tolist(),
        psth=[psth[np.array(keys) == j].mean(0).tolist() for j in range(9)],
    )


def extract():
    import contextlib

    from labdata.schema import SpikeSorting, UnitCount

    from labdata_plugin.schema import UnitStability
    from thesis.behavior.trials import RECORDED

    for m in RECORDED:
        k = dict(subject_name=m, unit_criteria_id=1, passes=1)
        units = (
            (SpikeSorting.Unit & dict(subject_name=m))
            & (UnitCount.Unit & k)
            & (UnitStability.Unit & k & dict(stability_param_id=0))
        )
        for date in sorted(set(units.fetch("session_name"))):
            print(m, date, file=sys.stderr, flush=True)
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    row = session(m, date)
            except Exception as e:
                row = dict(error=f"{type(e).__name__}: {e}")
            print(json.dumps(dict(mouse=m, date=date, **row)), flush=True)


# Orthonormal contrasts. Projecting both axes removes intercepts and main
# effects at the session level, retaining all four interaction dimensions.
IFI = np.array([40, 80, 120])
H = np.array([[-1, 0, 1], [1, -2, 1]]) / np.sqrt([[2], [6]])
C = np.array([[-2, 1, 1], [0, 1, -1]]) / np.sqrt([[6], [2]])


def mouse_test(z):
    """Equal mouse repeated-measures F with Greenhouse-Geisser correction."""
    from scipy.stats import f

    n, p = z.shape
    mean = z.mean(0)
    cov = np.atleast_2d(np.cov(z.T))
    eps = np.trace(cov) ** 2 / (p * np.sum(cov**2))
    stat = n * (mean @ mean) / np.trace(cov)
    df = [eps * p, eps * p * (n - 1)]
    return dict(
        F=stat,
        epsilon=eps,
        df=df,
        p=f.sf(stat, *df),
        uncorrected=f.sf(stat, p, p * (n - 1)),
    )


def mixed(groups, *, return_draws=False):
    """Fit session interactions = population + mouse deviation + session error.

    Isotropic Gaussian random effects separately at both levels. Profile ML
    over the mouse/session variance ratio using the independent mouse means
    and residual sums of squares. Simulate the null and refit both models
    for each replicate to calibrate the likelihood ratio with four mice.
    """
    from scipy.optimize import minimize_scalar

    n = np.array([len(x) for x in groups])
    means = np.stack([x.mean(0) for x in groups])
    m, p = means.shape
    size = n.sum() * p
    residual = sum(((x - x.mean(0)) ** 2).sum() for x in groups)

    def fit(y, ss, null):
        def profile(r):
            weights = n / (1 + n * r)
            mu = 0 if null else np.average(y, axis=0, weights=weights)
            variance = (ss + weights @ ((y - mu) ** 2).sum(1)) / size
            return size * np.log(variance) + p * np.log1p(n * r).sum(), variance

        sol = minimize_scalar(
            lambda r: profile(r)[0], bounds=(0, 1000), method="bounded"
        )
        r = sol.x if sol.fun < profile(0)[0] else 0.0
        dev, var = profile(r)
        return dev, var, r

    null, var, ratio = fit(means, residual, True)
    alt, noise, r = fit(means, residual, False)
    # The statistic is scale invariant. Use a dense log grid to refit the
    # simulated samples in batches, including variance components at zero.
    grid = np.r_[0, np.geomspace(1e-6, 1000, 501)]
    w = n / (1 + grid[:, None] * n)
    det = p * np.log1p(n * grid[:, None]).sum(1)
    rng = np.random.default_rng(525 if return_draws is False else 530 + return_draws)
    simulated = []
    exceed = 0
    for _ in range(20):
        y = rng.normal(size=(500, m, p)) * np.sqrt(ratio + 1 / n)[None, :, None]
        ss = rng.chisquare(size - m * p, size=500)
        total = ss[:, None] + (y**2).sum(2) @ w.T
        explained = np.sum(np.einsum("bmp,gm->bgp", y, w) ** 2, axis=2) / w.sum(1)
        dev0 = (size * np.log(total) + det).min(1)
        dev1 = (size * np.log(total - explained) + det).min(1)
        simulated.append(dev0 - dev1)
        exceed += int((dev0 - dev1 >= null - alt).sum())
    if return_draws is not False:
        return null - alt, np.concatenate(simulated), np.sqrt(noise * r), np.sqrt(noise)
    return dict(
        likelihood_ratio=null - alt,
        bootstrap_p=(exceed + 1) / 10001,
        mouse_sd=np.sqrt(noise * r),
        session_sd=np.sqrt(noise),
        null_ratio=ratio,
    )


def analyze(rows, full=True):
    from scipy.stats import t

    mice = sorted({r["mouse"] for r in rows})
    if len(mice) < 2:
        return None
    sessions = [
        np.array([r["psth"] for r in rows if r["mouse"] == m]).reshape(-1, 3, 3, 16)
        for m in mice
    ]
    report = dict(mice=mice, sessions=list(map(len, sessions)))
    for key in ["rise", "post", "pre"]:
        cells = []
        for x in sessions:
            post = x[..., 7:].mean(-1)
            pre = x[..., :4].mean(-1)
            cells.append({"rise": post - pre, "post": post, "pre": pre}[key])
        mouse = np.array([x.mean(0) for x in cells])
        z = [(H @ x @ C.T).reshape(len(x), 4) for x in cells]
        scores = np.array([g.mean(0) for g in z])
        result = dict(
            means=mouse.mean(0).tolist(),
            mouse_means=mouse.tolist(),
            test=mouse_test(scores),
        )
        if full or key == "rise":
            result["mixed"] = mixed(z)
        if full:
            # Relax the shared-variance assumption, estimating separate variance
            # components for each independent linear/quadratic contrast.
            fits = [
                mixed([g[:, j : j + 1] for g in z], return_draws=j) for j in range(4)
            ]
            observed = sum(item[0] for item in fits)
            boot = sum(item[1] for item in fits)
            result["separate_variances"] = dict(
                bootstrap_p=(1 + int((boot >= observed).sum())) / 10001,
                mouse_sd=[item[2] for item in fits],
                session_sd=[item[3] for item in fits],
            )
            if key == "rise":
                result["planning"] = plan(z)
            order = mouse[:, :, 1] - mouse[:, :, 2]
            change = order[:, 2] - order[:, 0]
            result["order_120_minus_40"] = dict(
                mouse_changes=change.tolist(),
                mean=change.mean(),
                interval=t.interval(
                    0.95,
                    len(change) - 1,
                    loc=change.mean(),
                    scale=change.std(ddof=1) / np.sqrt(len(change)),
                ),
            )
            result["port_vs_post"] = mouse_test(scores[:, ::2])
            result["first_vs_later"] = mouse_test(scores[:, 1::2])
            result["leave_out"] = {
                m: mouse_test(np.delete(scores, i, axis=0))["p"]
                for i, m in enumerate(mice)
            }
        report[key] = result
    return report


def plan(groups):
    """Exploratory GG power conditional on observed means and covariance estimates.

    Pooled within-mouse covariance includes trial error. Remove that contribution
    from between-mouse covariance and truncate negative eigenvalues at zero.
    Draw independent Gaussian mouse averages with equal session counts.
    """
    from scipy.stats import f

    means = np.stack([g.mean(0) for g in groups])
    sizes = np.array(list(map(len, groups)))
    within = sum((g - g.mean(0)).T @ (g - g.mean(0)) for g in groups) / (
        sizes.sum() - len(groups)
    )
    ev, u = np.linalg.eigh(np.cov(means.T) - within * np.mean(1 / sizes))
    between = (u * ev.clip(min=0)) @ u.T
    rng = np.random.default_rng(918)
    p = means.shape[1]
    report = dict(
        eigenvalues=ev.tolist(),
        within_trace=np.trace(within),
        between_trace=np.trace(between),
    )
    for sessions in (1, 2, 3, 5):
        cov = between + within / sessions

        def power(n):
            draws = rng.multivariate_normal(means.mean(0), cov, size=(10000, n))
            avg = draws.mean(1)
            centered = draws - avg[:, None]
            sample = centered.transpose(0, 2, 1) @ centered / (n - 1)
            trace = np.trace(sample, axis1=1, axis2=2)
            eps = trace**2 / (p * (sample**2).sum((1, 2)))
            stat = n * (avg**2).sum(1) / trace
            return np.mean(f.sf(stat, p * eps, p * (n - 1) * eps) < 0.05)

        lo, hi = 3, 128
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if power(mid) >= 0.8:
                hi = mid
            else:
                lo = mid
        report[str(sessions)] = dict(
            power_four=power(4), mice_for_80=hi if hi < 128 else None
        )
    return report


def plot(result):
    import matplotlib.pyplot as plt

    from thesis.plotting import label_panels

    with plt.rc_context(
        {
            "font.family": "Arial",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(10.3, 7.6), sharex=True)
        fig.subplots_adjust(
            left=0.115, right=0.98, top=0.91, bottom=0.1, hspace=0.42, wspace=0.28
        )
        names = ["in port", "first after exit", "later after exit"]
        colors = ["#D55E00", "#009E73", "#005A43"]
        for col, (key, title) in enumerate(
            [("rise", "rise from pre-flash rate"), ("post", "post-flash rate")]
        ):
            ax = axes[0, col]
            ax.set_title(title, weight="bold")
            y = np.array(result[key]["mouse_means"])

            def labels(ax, end, names, colors, spacing):
                pos = -np.inf
                for i in np.argsort(end):
                    pos = max(pos + spacing, end[i])
                    ax.annotate(
                        names[i],
                        (120, end[i]),
                        (132, pos),
                        color=colors[i],
                        va="center",
                        fontsize=10,
                        arrowprops=dict(arrowstyle="-", color=colors[i], lw=0.8),
                    )
                ax.set_ylim(top=max(ax.get_ylim()[1], pos + spacing * 0.6))

            for i, c in enumerate(colors):
                ax.plot(IFI, y[:, :, i].T, color=c, alpha=0.2, lw=1)
                ax.plot(IFI, y[:, :, i].mean(0), color=c, lw=2.3, marker="o", ms=4)
            labels(ax, y.mean(0)[-1], names, colors, 0.09)
            ax.set_ylabel("normalized rate change" if col == 0 else "normalized rate")
        y = np.array(result["rise"]["mouse_means"])
        for ax, values, title in zip(
            axes[1],
            [(y[:, :, 1] + y[:, :, 2]) / 2 - y[:, :, 0], y[:, :, 1] - y[:, :, 2]],
            ["post-exit average minus in port", "first minus later after exit"],
            strict=True,
        ):
            ax.set_title(title, weight="bold")
            ax.set(xlabel="preceding IFI (ms)", ylabel="difference in rise")
            for m, v in zip(result["mice"], values, strict=True):
                marker, ls = {
                    "GRB006": ("o", "-"),
                    "GRB064": ("^", "--"),
                    "GRB061": ("s", ":"),
                    "GRB068": ("D", "-."),
                }[m]
                ax.plot(
                    IFI,
                    v,
                    marker=marker,
                    ls=ls,
                    color="#0072B2",
                    mfc="white",
                    lw=1.2,
                    ms=5,
                )
            ax.plot(IFI, values.mean(0), color="black", lw=2.3)
            labels(
                ax,
                np.r_[values[:, -1], values.mean(0)[-1]],
                result["mice"] + ["mean"],
                ["#0072B2"] * len(values) + ["black"],
                0.075,
            )
        for ax in axes.flat:
            ax.set(xlim=(34, 174), xticks=IFI)
            ax.tick_params(labelbottom=True)
            if ax.get_ylim()[0] < 0:
                ax.axhline(0, color="#A6A6A6", lw=0.8, ls="--", zorder=0)
        label_panels(axes.flat, x=-0.14, y=1.06)
        Path("figures").mkdir(exist_ok=True)
        fig.savefig("figures/flash_context.svg")
        plt.close(fig)


def main():
    rows = [
        json.loads(line)
        for line in Path("results/flash_context.jsonl").read_text().splitlines()
    ]
    if len({(r["mouse"], r["date"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate session")
    keep = [r for r in rows if "error" not in r]
    result = analyze(keep)
    result["audit"] = [
        {k: v for k, v in row.items() if k not in ("psth", "events")} for row in rows
    ]
    for name, subset in [
        ("min15", [r for r in keep if min(r["counts"]) >= 15]),
        ("min5", [r for r in keep if min(r["counts"]) >= 5]),
        ("six_rates", [r for r in keep if r["rates"] >= 6]),
    ]:
        result[name] = analyze(subset, False)
    Path("results/flash_context.json").write_text(json.dumps(result, indent=2))
    plot(result)


if __name__ == "__main__":
    if "--onset-extract" in sys.argv:
        # Preserve the pre-exit flashes whose response window straddles exit.
        import contextlib

        for mouse, date, targets in json.load(sys.stdin):
            with contextlib.redirect_stdout(sys.stderr):
                data = session(mouse, date, include_crossing=True)
            rows = [row for row in data["events"] if str(int(row[0])) in targets]
            print(json.dumps([mouse, date, rows]), flush=True)
    elif "--extract" in sys.argv:
        extract()
    else:
        main()
