"""The figure rules that `thesis.plotting.save_figure` checks, on small figures."""

import tempfile
import unittest
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from thesis.plotting import (
    FigureRuleWarning,
    figure_problems,
    label_panels,
    save_figure,
    separate_axes,
)


def two_panels():
    figure, axes = plt.subplots(1, 2, figsize=(6, 3))
    for axis in axes:
        axis.plot([0, 1], [0, 1], color="#0072B2")
        axis.text(1.0, 1.0, "visual", color="#0072B2")
    label_panels(axes)
    return figure, axes


class FigureRulesTest(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def assertBreaks(self, figure, words, output=None):
        problems = figure_problems(figure, output)
        self.assertTrue(
            any(words in problem for problem in problems),
            f"expected a problem with {words!r}, got {problems}",
        )

    def test_clean_figure_has_no_problems(self):
        figure, axes = two_panels()
        separate_axes(axes[0])
        self.assertEqual(figure_problems(figure, Path("results/flash.svg")), [])

    def test_closed_figure_can_be_checked(self):
        figure, _ = two_panels()
        figure.suptitle("All units")
        plt.close(figure)
        self.assertBreaks(figure, "overall figure title")

    def test_single_panel_needs_no_letter(self):
        figure, axis = plt.subplots()
        axis.plot([0, 1], [0, 1])
        self.assertEqual(figure_problems(figure), [])

    def test_twin_axes_and_colorbar_are_one_panel(self):
        figure, axis = plt.subplots()
        figure.colorbar(axis.imshow([[0, 1]]), ax=axis)
        axis.twinx().plot([0, 1], [1, 0])
        self.assertEqual(figure_problems(figure), [])

    def test_overall_title(self):
        figure, _ = two_panels()
        figure.suptitle("All units")
        self.assertBreaks(figure, "overall figure title")

    def test_legend(self):
        figure, axes = two_panels()
        axes[0].plot([0, 1], [1, 0], label="model")
        axes[0].legend()
        self.assertBreaks(figure, "legend")

    def test_moved_spine(self):
        figure, axes = two_panels()
        axes[0].spines["left"].set_position(("data", 0))
        self.assertBreaks(figure, "left spine")

    def test_missing_panel_letters(self):
        figure, axes = plt.subplots(1, 2)
        self.assertBreaks(figure, "no panel letters")

    def test_panel_letter_inside_panel(self):
        figure, axes = plt.subplots(1, 2)
        label_panels(axes, x=0.05, y=0.9)
        self.assertBreaks(figure, "inside the panel")

    def test_overlapping_labels(self):
        figure, axes = two_panels()
        axes[1].text(1.0, 1.0, "visual again")
        self.assertBreaks(figure, "overlap")

    def test_long_output_name(self):
        figure, axis = plt.subplots()
        self.assertBreaks(
            figure,
            "not short",
            Path("results/flash_by_gap_tau=20_band=3-8_hold=0.5_all_mice.svg"),
        )

    def test_save_figure_warns_and_still_saves_svg(self):
        figure, _ = two_panels()
        figure.suptitle("All units")
        with tempfile.TemporaryDirectory() as folder:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                saved = save_figure(figure, Path(folder, "flash.png"))
            self.assertEqual(saved.suffix, ".svg")
            self.assertTrue(saved.exists())
        self.assertTrue(any(w.category is FigureRuleWarning for w in caught))


if __name__ == "__main__":
    unittest.main()
