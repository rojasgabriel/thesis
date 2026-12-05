"""Shared figure style: one rc style, one color for each concept, a marker
for each mouse, panel letters, and SVG output. Every analysis figure uses these."""

import re
import string
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cycler
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.stats import gaussian_kde

# One color for one concept in every figure, and color is used for nothing
# else. The colors are those of Okabe and Ito: color-blind readers can tell
# them apart, and each is legible as text on white (contrast 3:1 or more).
CONCEPT_COLORS = {
    "visual": "#0072B2",
    "task": "#D55E00",
    "motion energy": "#009E73",
    "history": "#CC79A7",
}
OBSERVED_COLOR = "black"
# Not a concept color and not gray: gray marks the excluded bins in the rasters.
MODEL_COLOR = "#882255"
REFERENCE_COLOR = "0.65"
# The two periods of a trial: in the center port (the task holds the mouse
# still) and after the center exit (the mouse moves).
PERIOD_COLORS = {
    "in port": CONCEPT_COLORS["task"],
    "after exit": CONCEPT_COLORS["motion energy"],
}
# The direction of the fixation modulation (`hold_effect.fixation_groups`).
# Not Okabe-Ito: those colors stand for other concepts here. Both colors are
# legible as text on white.
FIXATION_COLORS = {
    "fixation-suppressed": "#332288",
    "no fixation effect": "0.6",
    "fixation-excited": "#B8860B",
}
# A mouse is never a color: it is a marker shape and a black label.
MOUSE_MARKERS = {"GRB006": "o", "GRB064": "^", "GRB061": "v", "GRB068": "s"}
_OTHER_MARKERS = "sDv"

# Use with `plt.rc_context(FIGURE_STYLE)`.
FIGURE_STYLE = {
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 8,
    "svg.fonttype": "path",
    "axes.prop_cycle": cycler(color=[*CONCEPT_COLORS.values(), MODEL_COLOR]),
}


def mouse_marker(subject: str, index: int = 0) -> str:
    """Return the marker of a mouse (another shape for a mouse not in `MOUSE_MARKERS`)."""
    return MOUSE_MARKERS.get(subject, _OTHER_MARKERS[index % len(_OTHER_MARKERS)])


# Every scatter of units: each unit is a light point (`POINT_ALPHA`), and the
# median of each mouse is an open marker in the shape of the mouse, in the
# color of its group (`median_marker`).
POINT_ALPHA = 0.3


def median_marker(axis, x, y, marker: str, color, size: float = 9) -> None:
    """Draw the median of one mouse: an open marker with an edge in `color`."""
    axis.plot(x, y, marker, ms=size, color="white", mec=color, mew=1.6, zorder=5)


BOOTSTRAPS = 2000


# Axis of a peak rate (spikes/s), log on both axes. A peak at or below the lower
# limit (a baseline-corrected peak can be 0 or below) is not drawn; it stays in
# the statistics, and the panel gives the count.
PEAK_AXIS_LIMITS = (0.5, 200)


def peak_axes(axis, limits=None) -> None:
    """Give a peak-against-peak scatter the same axes on x and y, and the identity line.

    With no `limits`: the matplotlib log scale on both axes, from
    `PEAK_AXIS_LIMITS`. With `limits`: linear axes over them, for peaks that are
    often at or below 0, which a log axis cannot show.
    """
    if limits is None:
        limits = PEAK_AXIS_LIMITS
        axis.set_xscale("log")
        axis.set_yscale("log")
        ticks = [1, 10, 100]
    else:
        ticks = np.arange(np.ceil(limits[0] / 10) * 10, limits[1] + 1, 10)
    axis.set_xlim(*limits)
    axis.set_ylim(*limits)
    axis.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    axis.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
    axis.plot(limits, limits, color=REFERENCE_COLOR, lw=0.8, ls="--")
    axis.set_aspect("equal")


def hierarchical_interval(groups, seed: int = 0) -> dict:
    """Return the pooled median with a hierarchical-bootstrap 95% interval and p.

    `groups` holds the values of each mouse. A resample draws the mice with
    replacement, then the units of each drawn mouse with replacement, and takes
    the median of all of them (Saravanan, Berman and Sober 2020). p is the
    two-sided bootstrap p-value of the median against 0. Also returns the
    median of each mouse.
    """
    groups = [np.asarray(values, dtype=float) for values in groups]
    rng = np.random.default_rng(seed)
    medians = np.empty(BOOTSTRAPS)
    for b in range(BOOTSTRAPS):
        picked = rng.integers(0, len(groups), len(groups))
        medians[b] = np.median(
            np.concatenate(
                [
                    groups[g][rng.integers(0, len(groups[g]), len(groups[g]))]
                    for g in picked
                ]
            )
        )
    low, high = np.percentile(medians, [2.5, 97.5])
    p_value = min(1.0, 2 * min(np.mean(medians <= 0), np.mean(medians >= 0)))
    return {
        "median": float(np.median(np.concatenate(groups))),
        "interval_95": [float(low), float(high)],
        "p_bootstrap": float(max(p_value, 1 / BOOTSTRAPS)),
        "median_of_each_mouse": [float(np.median(values)) for values in groups],
    }


def density_contours(
    axis, points, color, x_grid, y_grid, shares=(0.9, 0.5), zorder=3
) -> None:
    """Draw the density contours that hold `shares` (outer, inner) of the points.

    `points` is (2, n). Gaussian kernel density; the inner region is filled,
    the outer is a line.
    """
    density = gaussian_kde(points)
    x, y = np.meshgrid(x_grid, y_grid)
    z = density(np.vstack([x.ravel(), y.ravel()])).reshape(x.shape)
    # The level that a share of the points lies above, for each share.
    outer, inner = np.quantile(density(points), [1 - s for s in shares])
    axis.contourf(
        x, y, z, levels=[inner, np.inf], colors=color, alpha=0.35, zorder=zorder
    )
    axis.contour(
        x, y, z, levels=[outer], colors=color, linewidths=1.0, zorder=zorder + 1
    )


def pooled_points(
    axis,
    xs,
    ys,
    subjects,
    color,
    seed: int = 0,
    count_hidden: bool = False,
) -> None:
    """Draw the units of all mice pooled, with the medians of the mice and of all.

    Units are small light dots. The median of each mouse is a small open
    marker in the shape of the mouse (`mouse_marker`) with its name in black.
    The pooled median is a large dot with the hierarchical-bootstrap 95%
    interval of each median as error bars.
    """
    axis.scatter(
        np.concatenate(xs),
        np.concatenate(ys),
        s=8,
        color=color,
        alpha=0.3,
        lw=0,
        zorder=2,
    )
    # The label of the higher median goes up and the lower one down.
    rank = np.argsort(np.argsort([np.median(y) for y in ys]))
    for k, (x, y, subject) in enumerate(zip(xs, ys, subjects, strict=True)):
        mx, my = np.median(x), np.median(y)
        axis.scatter(
            mx,
            my,
            s=24,
            marker=mouse_marker(subject, k),
            facecolor="white",
            edgecolor=color,
            lw=1,
            zorder=3,
        )
        # One line for each mouse, so that close medians keep legible names.
        axis.annotate(
            subject,
            (mx, my),
            xytext=(12, 9 if rank[k] == len(ys) - 1 else -13),
            textcoords="offset points",
            color=OBSERVED_COLOR,
            fontsize=5.5,
            arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.4},
        )
    axis.text(
        0.03,
        0.97,
        f"{sum(len(x) for x in xs)} units, {len(xs)} mice"
        + (
            f"\n{hidden} not drawn (a peak\nbelow {axis.get_xlim()[0]:g} spikes/s)"
            if (
                hidden := int(
                    sum(
                        np.sum((x <= axis.get_xlim()[0]) | (y <= axis.get_ylim()[0]))
                        for x, y in zip(xs, ys, strict=True)
                    )
                )
            )
            and count_hidden
            else ""
        ),
        transform=axis.transAxes,
        va="top",
        fontsize=6,
    )
    fx, fy = hierarchical_interval(xs, seed), hierarchical_interval(ys, seed)
    axis.errorbar(
        fx["median"],
        fy["median"],
        xerr=[
            [fx["median"] - fx["interval_95"][0]],
            [fx["interval_95"][1] - fx["median"]],
        ],
        yerr=[
            [fy["median"] - fy["interval_95"][0]],
            [fy["interval_95"][1] - fy["median"]],
        ],
        fmt="o",
        ms=6,
        color=color,
        mec="white",
        mew=0.6,
        elinewidth=1,
        capsize=2,
        zorder=4,
    )


def pooled_strip(
    axis,
    position: float,
    groups,
    subjects,
    color,
    seed: int = 0,
) -> dict:
    """Draw one column of pooled units, the median of each mouse, and the pooled median.

    The median of each mouse is an open marker in the shape of the mouse
    (`mouse_marker`) with its name in black. Returns the statistics of
    `hierarchical_interval`.
    """
    rng = np.random.default_rng(seed)
    values = np.concatenate(groups)
    axis.scatter(
        position + rng.uniform(-0.15, 0.15, len(values)),
        values,
        s=8,
        color=color,
        alpha=0.3,
        lw=0,
        zorder=2,
    )
    stats = hierarchical_interval(groups, seed)
    medians = stats["median_of_each_mouse"]
    # The label of the higher median goes up and the lower one down, so that
    # close medians keep legible names.
    rank = np.argsort(np.argsort(medians))
    for index, (median, subject, place) in enumerate(
        zip(medians, subjects, rank, strict=True)
    ):
        axis.scatter(
            position + 0.25,
            median,
            s=24,
            marker=mouse_marker(subject, index),
            facecolor="white",
            edgecolor=color,
            lw=1,
            zorder=3,
        )
        axis.annotate(
            subject,
            (position + 0.25, median),
            xytext=(8, 7 if place == len(medians) - 1 else -9),
            textcoords="offset points",
            color=OBSERVED_COLOR,
            fontsize=5.5,
            arrowprops={"arrowstyle": "-", "color": "0.4", "lw": 0.4},
        )
    low, high = stats["interval_95"]
    axis.errorbar(
        position,
        stats["median"],
        yerr=[[stats["median"] - low], [high - stats["median"]]],
        fmt="o",
        ms=6,
        color=color,
        mec="white",
        mew=0.6,
        elinewidth=1,
        capsize=2,
        zorder=4,
    )
    return stats


def unit_curves(axis, x, groups, color) -> np.ndarray:
    """Draw the mean ± SEM over the units of all mice pooled (Gabriel, 2026-11-27).

    `groups` holds one (units, points) array for each mouse; the units of all
    mice are pooled. Returns the mean.
    """
    units = np.vstack([np.asarray(g, dtype=float) for g in groups])
    mean = np.nanmean(units, axis=0)
    sem = np.nanstd(units, axis=0, ddof=1) / np.sqrt(np.sum(np.isfinite(units), 0))
    axis.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)
    axis.plot(x, mean, color=color, lw=2.4)
    return mean


def unit_strip(axis, position, groups, color="0.5", limits=None, seed: int = 0) -> dict:
    """Draw the units of all mice in one column and the pooled median.

    The median has the hierarchical-bootstrap 95% interval (mice, then units).
    `limits` is a display limit: values past it are drawn at the edge and stay
    in the statistics. Returns the statistics of `hierarchical_interval`.
    """
    rng = np.random.default_rng(seed)
    values = np.concatenate([np.asarray(g, dtype=float) for g in groups])
    shown = values if limits is None else np.clip(values, *limits)
    axis.scatter(
        position + rng.uniform(-0.15, 0.15, len(values)),
        shown,
        s=8,
        color=color,
        alpha=0.4,
        lw=0,
        zorder=2,
    )
    stats = hierarchical_interval(groups, seed)
    low, high = stats["interval_95"]
    axis.errorbar(
        position,
        stats["median"],
        yerr=[[stats["median"] - low], [high - stats["median"]]],
        fmt="o",
        ms=6,
        color="black",
        elinewidth=1.4,
        capsize=3,
        zorder=4,
    )
    return stats


def mouse_curves(axis, x, curves, color) -> np.ndarray:
    """Draw a curve of each mouse (thin) and their mean with its SEM (thick).

    `curves` is (mice, points): one curve for each mouse, such as the mean
    PSTH of its units. The thick line is the mean of the mice and the band is
    the SEM over the mice (Gabriel, 2026-11-26: one panel for all mice).
    Returns the mean.
    """
    curves = np.asarray(curves, dtype=float)
    for curve in curves:
        axis.plot(x, curve, color=color, lw=0.8, alpha=0.45)
    mean = np.nanmean(curves, axis=0)
    if len(curves) > 1:
        sem = np.nanstd(curves, axis=0, ddof=1) / np.sqrt(len(curves))
        axis.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.2, lw=0)
    axis.plot(x, mean, color=color, lw=2.4)
    return mean


def mouse_lines(axis, x, lines, subjects, color=OBSERVED_COLOR) -> np.ndarray:
    """Draw a gray line for each mouse and the mean of the mice in `color`.

    For a fitted line of each mouse (psychometric curve, psychophysical
    kernel). The marker of the mouse (`mouse_marker`) is at the end of its
    line. Returns the mean.
    """
    lines = np.asarray(lines, dtype=float)
    for index, (line, subject) in enumerate(zip(lines, subjects, strict=True)):
        axis.plot(x, line, color="0.55", lw=1)
        axis.plot(
            x[-1],
            line[-1],
            mouse_marker(subject, index),
            ms=5,
            color="white",
            mec="0.3",
            mew=1,
            clip_on=False,
            zorder=5,
        )
    mean = np.nanmean(lines, axis=0)
    axis.plot(x, mean, color=color, lw=2.4)
    return mean


def mouse_points(axis, x, values, subjects, color, hollow: bool = False) -> None:
    """Draw one value of each mouse at `x` and the mean ± SEM of the mice.

    For one estimate per mouse (a decoder AUC, a weight). `values` is
    (mice, positions) and `x` the positions. Each mouse is a small open
    marker in its shape (`mouse_marker`); the mean of the mice is a large
    marker (white inside with `hollow`) with the SEM over the mice.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    values = np.asarray(values, dtype=float).reshape(len(subjects), -1)
    for index, (row, subject) in enumerate(zip(values, subjects, strict=True)):
        axis.plot(
            x,
            row,
            mouse_marker(subject, index),
            ms=3.5,
            color="white",
            mec=color,
            mew=0.8,
            alpha=0.7,
            ls="none",
            zorder=3,
        )
    mean = np.nanmean(values, axis=0)
    sem = (
        np.nanstd(values, axis=0, ddof=1) / np.sqrt(len(values))
        if len(values) > 1
        else np.zeros_like(mean)
    )
    axis.errorbar(
        x,
        mean,
        yerr=sem,
        fmt="o",
        ms=6.5,
        color=color,
        mfc="white" if hollow else color,
        capsize=2.5,
        ls="none",
        zorder=4,
    )


def mouse_strip(
    axis, groups, subjects, color="0.5", limits=None, seed: int = 0
) -> dict:
    """Draw the units of each mouse in its column, then the pooled median.

    The panel at the side of a scatter of units (Gabriel, 2026-11-26): the
    scatter shows the units and this strip shows the mice. Each column has
    the values of one mouse and its median as an open marker in the shape of
    the mouse; the last column is the pooled median with the
    hierarchical-bootstrap 95% interval. `limits` is a display limit: values
    past it are drawn at the edge and stay in the statistics. Returns the
    statistics of `hierarchical_interval`.
    """
    rng = np.random.default_rng(seed)
    groups = [np.asarray(values, dtype=float) for values in groups]
    for index, (values, subject) in enumerate(zip(groups, subjects, strict=True)):
        shown = values if limits is None else np.clip(values, *limits)
        axis.scatter(
            index + rng.uniform(-0.15, 0.15, len(values)),
            shown,
            s=8,
            color=color,
            alpha=0.4,
            lw=0,
            zorder=2,
        )
        median_marker(
            axis, index, np.median(values), mouse_marker(subject, index), "black", 7
        )
    stats = hierarchical_interval(groups, seed)
    low, high = stats["interval_95"]
    axis.errorbar(
        len(groups),
        stats["median"],
        yerr=[[stats["median"] - low], [high - stats["median"]]],
        fmt="o",
        ms=6,
        color="black",
        elinewidth=1.4,
        capsize=3,
        zorder=4,
    )
    axis.set_xticks(
        range(len(groups) + 1),
        [*subjects, f"{len(groups)} mice"],
        rotation=45,
        ha="right",
    )
    axis.set_xlim(-0.6, len(groups) + 0.6)
    return stats


PANEL_LETTER_GID = "panel-letter"


def label_panels(axes, x: float = -0.14, y: float = 1.05) -> None:
    """Put bold lowercase panel letters above and left of each axis."""
    for letter, axis in zip(string.ascii_lowercase, axes, strict=False):
        if axis is None:  # keeps the letter of a panel that is labeled elsewhere
            continue
        axis.text(
            x,
            y,
            letter,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontweight="bold",
            fontsize=10,
            gid=PANEL_LETTER_GID,
        )


def figure_path(path: Path) -> Path:
    """Return where a figure file goes: `results/...` maps to `figures/...`.

    Analyses write their data (fits, caches, tables) under `results/` and their
    figures and captions in the same place under `figures/`, so each module
    keeps one output root.
    """
    # ponytail: one prefix rule; give the modules a figure root if layouts diverge.
    path = Path(path)
    if not path.is_absolute() and path.parts[:1] == ("results",):
        path = Path("figures", *path.parts[1:])
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class FigureRuleWarning(UserWarning):
    """A saved figure breaks one of the figure rules of `figure_problems`."""


# A short, stable output name: no analysis options encoded in it.
_OUTPUT_NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")


def _panel_axes(figure) -> list:
    """The axes that are panels: visible, with axes drawn, not colorbars or twins."""
    panels = []
    for axis in figure.axes:
        if not axis.get_visible() or not axis.axison or hasattr(axis, "_colorbar"):
            continue
        if any(other in panels for other in axis._twinned_axes.get_siblings(axis)):
            continue
        panels.append(axis)
    return panels


def figure_problems(figure, output: Path | None = None) -> list[str]:
    """Return the figure rules that `figure` breaks, one sentence each.

    Rules: no overall title; series labeled directly (no legend); spines at
    their default positions (`separate_axes` only shortens them); bold
    lowercase panel letters above and left of each panel, outside it, when
    there are two or more panels; no two text labels overlap; and a short
    output name.
    """
    problems = []
    if figure._suptitle is not None and figure._suptitle.get_text():
        problems.append("has an overall figure title (suptitle)")
    if figure.legends or any(axis.get_legend() for axis in figure.axes):
        problems.append("has a legend: label each series directly in its color")
    for axis in figure.axes:
        if axis.name != "rectilinear" or hasattr(axis, "_colorbar"):
            continue
        for side, spine in axis.spines.items():
            if spine.get_visible() and spine.get_position() != ("outward", 0.0):
                problems.append(f"moves the {side} spine off its default position")
    letters = [t for t in figure.findobj(plt.Text) if t.get_gid() == PANEL_LETTER_GID]
    if len(_panel_axes(figure)) >= 2 and not letters:
        problems.append("has two or more panels and no panel letters (`label_panels`)")
    for text in letters:
        x, y = text.get_position()
        if not (text.get_text().islower() and text.get_fontweight() == "bold"):
            problems.append(f"panel letter {text.get_text()!r} is not bold lowercase")
        if 0 <= x <= 1 and 0 <= y <= 1:
            problems.append(f"panel letter {text.get_text()!r} is inside the panel")
    problems += _overlapping_labels(figure)
    if output is not None and not _OUTPUT_NAME.fullmatch(Path(output).stem):
        problems.append(f"output name {Path(output).stem!r} is not short and stable")
    return problems


def _overlapping_labels(figure) -> list[str]:
    """Return the pairs of visible text labels (not tick labels) that overlap."""
    if not hasattr(figure.canvas, "get_renderer"):  # a figure closed by plt.close
        FigureCanvasAgg(figure)
    figure.draw_without_rendering()
    renderer = figure.canvas.get_renderer()
    texts = [
        t
        for axis in figure.axes
        for t in (*axis.texts, axis.title, axis._left_title, axis._right_title)
    ] + list(figure.texts)
    texts = [t for t in texts if t.get_visible() and t.get_text().strip()]
    boxes = [t.get_window_extent(renderer) for t in texts]
    found = []
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            if boxes[i].overlaps(boxes[j]):
                found.append(
                    f"labels {texts[i].get_text()!r} and {texts[j].get_text()!r} overlap"
                )
    return found


def save_figure(figure, output: Path) -> Path:
    """Save as SVG in the figure tree (`figure_path`), and close.

    Warns (`FigureRuleWarning`) for each rule of `figure_problems` the figure
    breaks; the figure is still saved so the researcher can look at it.
    """
    for problem in figure_problems(figure, output):
        warnings.warn(f"{output}: {problem}", FigureRuleWarning, stacklevel=2)
    output = figure_path(output)
    svg = output.with_suffix(".svg")
    figure.savefig(svg, bbox_inches="tight")
    plt.close(figure)
    return svg


def separate_axes(ax: Axes) -> None:
    """Code provided by Lukas Oesch, Ph.D.."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for axis, spine, (low, high) in (
        (ax.yaxis, "left", ax.get_ylim()),
        (ax.xaxis, "bottom", ax.get_xlim()),
    ):
        ticks = [
            tick for tick in axis.get_majorticklocs() if low <= tick <= high + 1e-3
        ]
        ax.spines[spine].set_bounds(ticks[0], ticks[-1])
        for location, tick in zip(axis.get_minorticklocs(), axis.get_minor_ticks()):
            if not ticks[0] <= location <= ticks[-1]:
                tick.tick1line.set_visible(False)
                tick.tick2line.set_visible(False)
