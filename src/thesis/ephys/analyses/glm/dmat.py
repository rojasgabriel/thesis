"""Build the shared design matrix for the V1 GLM.

This module owns the design side of the GLM, from the raw trial table to the
standardized numeric design. `write_stimulus_windows` selects trials, lays down
the equal first-flash bin grid, fixes the 60/20/20 whole-trial split, and maps
camera frames to trial windows. From that window file the rest of the module
builds every regressor column: the task and sensory regressors (flash kernel,
the short-interval flash term, the stimulus-during-hold kernel, withdrawal,
the port-entry and choice kernels of the models of `models.py`),
the contemporaneous motion-energy video PCs, and each unit's own strictly past spike-history block. `prepare_common_design`
writes the shared task and video columns to a memmapped `.npy`;
`build_unit_history` and `_design_with_history` add the per-unit history block
at fit time. `fit.py` consumes what is here and never rebuilds the design.

Comparison, unit-selection, baseline, event alignment, exclusions, and sampling
unit are stated in `fit.py`; this module is the deterministic, validated bridge
from trial table plus video to fit-ready inputs.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from damn.alignment import construct_timebins
from damn.objects.basis_function_objects import BasisFunction, RaisedCosineBasis
from damn.objects.design_matrix_objects import DesignMatrix
from damn.objects.regressor_objects import EventRegressor
from scipy.signal import lfilter

from thesis.ephys.cache import atomic_output
from thesis.ephys.trials import build_trial_table

# The window starts this long before the first flash. With 0.5 s it has about
# 0.45 s before the center entry (the entry is 26 to 106 ms before the first
# flash), the baseline of the model, and in 95% of the trials of GRB006 it
# starts after the exit from the side port of the trial before (2026-10-15;
# it was 0.1 s, which left about 50 ms before the entry). The window ends this
# long after the first flash, so that the windows of the closest trials (2.70 s
# apart) and their video frames do not overlap (at least 96 ms between
# windows); 4 of 294 trials of GRB006 and 6 of 169 of GRB064 reach the response
# entry later and lose their last bins (0.3% and 0.8% of the modeled time; it
# was 2.54 s).
PRE_S = 0.5
POST_S = 2.1
BINWIDTH_S = 0.001
SPLIT_SEED = 20260912
# One count. In the first design, 25 and 50 PCs were not reliably better than
# 10 (paired over units), and 100 and 200 were worse; the smallest is used.
VIDEO_COMPONENT_COUNTS = (10,)
# Flash kernel: this long after each flash, with this many bases.
FLASH_WINDOW_S = 0.15
FLASH_BASES = 8
# None: the flash bases are linear (even in t). A number: they are even in
# log(t + this stretch), as `StretchedCosineBasis`, close together after the
# flash and wider later. Alex Huk (2026-12-05): a log basis assumes that the
# time scale broadens over time; which spacing works better is an empirical
# question, so try both.
FLASH_LOG_STRETCH_S = None
# The flash kernel by the gap from the flash before: one kernel for each gap
# class, and no common kernel. A class is the flashes with a gap up to its
# limit; the last class has the longer gaps and the first flash of a trial,
# which has no flash before it. So each kernel is the response at that gap, and
# the classes do not overlap. With no limits (an empty tuple) the design has
# one common kernel for all flashes, as a comparison (`gap_class_grid.py`).
# Two classes (a flash within 50 ms of another, and every other flash): more
# classes do not predict better on 80 units or on all units. An earlier design
# had one common kernel with a fast-adaptation and a flash-recovery term,
# which were correlated (-0.86) and could not be read one by one.
# From 2026-10-17 the design has the two classes in the form of a modifier
# (`FLASH_JUST_BEFORE_TERM`): no classes here.
FLASH_GAP_EDGES_S = ()
FLASH_GAP = "flash_gap"
FLASH_COMMON = "visual_flash"
# The rule that puts each modeled flash in one class, with one kernel for each
# class (`flash_classes`). "gap": the gap classes above. "first": the first
# flash of a trial | every other flash. "period": the first flash | a later
# flash before the center exit | a flash at or after the center exit (the
# period of the flash time, as `flash_after_exit`). "period_first": as
# "period", with the flashes after the exit split as those in the port: the
# first flash at or after the center exit of a trial | every later one. The
# models of `models.py` use the last three (`models.py`). The names do not start with the name of an older term,
# because some analyses find the flash columns by the start of their name.
FLASH_CLASS_RULE = "gap"
FLASH_FIRST = "flash_first"
FLASH_OTHER = "flash_other"
FLASH_LATER_IN_PORT = "flash_later_in_port"
FLASH_POST_EXIT = "flash_post_exit"
FLASH_EXIT_FIRST = "flash_exit_first"
FLASH_EXIT_LATER = "flash_exit_later"
FLASH_CLASS_NAMES = {
    "first": (FLASH_FIRST, FLASH_OTHER),
    "period": (FLASH_FIRST, FLASH_LATER_IN_PORT, FLASH_POST_EXIT),
    "period_first": (
        FLASH_FIRST,
        FLASH_LATER_IN_PORT,
        FLASH_EXIT_FIRST,
        FLASH_EXIT_LATER,
    ),
}
# The gap from the flash before, as a modifier (the design from 2026-10-17,
# decided with Gabriel for a reading in words): one common kernel on every
# flash, and a second kernel on the flashes with a flash up to
# `FLASH_JUST_BEFORE_S` before them. So the common kernel is the response to a
# flash after a long gap, and the second kernel is how a flash just before
# changes it. The columns span the same space as two gap classes
# (`FLASH_GAP_EDGES_S = (0.05,)`, the design to 2026-10-16), which predict the
# same (`gap_class_grid.py`); only the L2 penalty differs: it pulls the change
# to zero, not each class kernel.
FLASH_JUST_BEFORE_TERM = True
FLASH_JUST_BEFORE = "flash_just_before"
FLASH_JUST_BEFORE_S = 0.05
# The flashes come in slots of this length.
FLASH_SLOT_S = 0.04
# Causal withdrawal kernel: this long after center exit, with this many bases.
# It is short so that it holds few flashes, and it has no part before the event.
WITHDRAWAL_PRE_S = 0.0
WITHDRAWAL_WINDOW_S = 0.1
WITHDRAWAL_BASES = 4
# The term at the exit of the design to 2026-10-15; `exit_grid.py` turns it on
# in place of the response period. Off
# from 2026-10-15: the response period covers the time after the exit, with
# bases as close together just after the exit (first canonical correlation of
# the two was 0.91).
WITHDRAWAL_KERNEL = False
# Stimulus during hold: one kernel on the first flash, set to zero from the
# center exit on. Units fire less from about 80 ms after the first flash until
# the animal leaves the center port; the flashes go on (the train is 1 s long
# and stops early only at the response entry).
# The bases have even spacing in log(t + stretch). They are close together
# early, where the rate changes fast and every trial gives data (about 40 ms
# apart near the first-flash response), and far apart late, where the rate is
# almost flat and only the longer holds give data. No step goes with the
# kernel. In a trial with a hold longer than the window, the kernel keeps its
# last value up to the center exit. A stretch of 0 gives even spacing in time
# (`hold_grid.py`). The window is 0.7 s, the 95th percentile of the hold in
# both mice (2026-10-15): with 0.95 s, the part after 0.7 s rested on 1 to 3%
# of the trials and was not stable between halves of the trials.
HOLD_KERNEL = True
HOLD_WINDOW_S = 0.7
# 10 bases with a stretch of 50 ms (2026-10-16): on the design of 2026-10-15
# this predicts better than 12 bases with 25 ms (+0.12%, 50 of 80 units,
# p = 0.0047, `hold_grid.py`), and the kernels are recovered as well
# (`parameter_recovery --grid hold_grid`).
HOLD_BASES = 10
HOLD_LOG_STRETCH_S = 0.05
# A factor on the columns of the hold kernel after the z-score. With 1 the
# hold kernel has the same L2 penalty as the other terms: the model in use,
# and the common practice. With a factor above 1 the penalty on its weights is
# that factor squared times weaker. With the same penalty, the fit makes the
# hold kernel too small and gives a part of the level to the flash × after exit
# kernels (`leak_test.py`); a factor of 10 removes that leak with the same
# prediction (the sensitivity fit, removed 2026-10-29: `leak_test.py` corrects
# for the leak; old fits in `results/glm/_before_flash_side_2026_10_29/`). The
# saved scale of the columns has the factor in it, so the kernels are read in
# the same way. A factor above 10 stops the convergence.
HOLD_PENALTY_SCALE = 1.0
# Banded ridge (Nunez-Elizalde, Huth and Gallant 2019; Dupré la Tour et al.
# 2022): one L2 penalty for each band of regressors. A band's factor multiplies
# its z-scored columns, so the penalty on its weights is the factor squared
# times weaker; the saved column scale has the factor, so kernels are read in
# the same way. Bands (`penalty_band`): "flash" (the sensory terms), "task"
# (the task terms), "nuisance" (session drift and motion energy). Spike history
# is built for each unit and is the reference band, at 1: only the ratios of
# the bands matter, because the overall penalty is chosen for each unit. All 1
# is one penalty for all terms (the model in use). The factors are chosen with
# `band_grid.py`; the hold factor above multiplies that of its band.
BAND_SCALES = {"flash": 1.0, "task": 1.0, "nuisance": 1.0}
# Pre-stimulus: one column that is 1 from the center entry to the first flash,
# where no other term is on. Its weight has no common sign over units; it sets
# the rate of each unit in the port before the stimulus.
# Names: the figures and the docs call this column "pre-stimulus" (it was
# "initiation" to 2026-10-15). The keys ("fixation", "hold") stay, because the
# saved fits use them; the figures do not say "fixation" (2026-12-11).
FIXATION_COLUMN = True
FIXATION = "fixation"
# Earlier parameterizations of that term, for `hold_grid.py`: one column that is 1 from
# center entry (or from the first flash) to center exit.
IN_PORT_COLUMN = False
STATE_FROM_FIRST_FLASH = False
IN_PORT = "in_port"
# One column for the side of the last response port that the animal went to
# before this trial (`trials.last_side`), from the start of the window to the
# center exit: the side from which the animal comes to the center port. On raw
# rates, about half of the units differ by it. In the model from 2026-10-12
# (`candidate_terms.py`).
# `unique_dev.py` shuffles it over trials.
PREVIOUS_SIDE_COLUMN = True
PREVIOUS_SIDE = "previous_side"
# A slow change of the rate over the session: raised cosines over the time of
# the trial in the session, constant inside a trial (`session_drift_columns`).
# In the model from 2026-10-12. `unique_dev.py` shuffles it over trials, not
# inside a trial. `DRIFT_SPLINE` gives the first parameterization that was tested, a cubic spline
# with `DRIFT_KNOTS` knots, for `drift_grid.py`.
SESSION_DRIFT = True
DRIFT = "session_drift"
DRIFT_BASES = 4
DRIFT_SPLINE = False
DRIFT_KNOTS = 6
# Camera views of cam0 that the motion energy can come from: the back view of
# GRB006, and the bottom view from GRB064 on. The view differs between these
# animals, so their motion-energy PCs are not the same measure.
VIDEO_VIEWS = ("BackStereoView", "BottomView")
# A second flash kernel for a flash after the center exit against a flash in
# the port. In the model from 2026-10-12 (`candidate_terms.py`).
FLASH_AFTER_EXIT_TERM = True
# Names: the figures and the docs call a flash in the port "in-port" and a
# flash after the center exit "after exit", and this term "flash × after exit". These are
# task periods; the model has no measure of locomotion in them.
FLASH_AFTER_EXIT = "flash_after_exit"
# Flash recovery (in the model from 2026-10-23; it passed the inclusion rule in
# both mice, 25% and 29% of units, `candidate_terms.py`): graded
# adaptation. The flash kernel scaled by the recovery r = 1 - exp(-gap / tau)
# for a flash more than the short gap after the flash before (the first flash
# of a trial has r = 1), centered on the mean r of those flashes, and 0 for a
# short-gap flash (the short-gap modifier codes those). So the flash kernel
# stays the response after a typical long gap, and this kernel is the change
# per unit of recovery. tau is set from the in-port flashes of GRB006
# (`flash_recovery.py`, c free: 54 ms, 95% 29 to 91 ms; GRB064 alone 67 ms),
# rounded to 10 ms. Until 2026-10-24 it was 120 ms, from a fit with c bounded
# at 1.5. Prediction does not choose tau (`tau_grid.py`: 40 to 160 ms equal).
FLASH_RECOVERY_TERM = True
# Flash × side (in the model from 2026-10-29; `candidate_terms.py` passed it in
# both original mice): the side of the response (+1 right, -1 left)
# for a flash after the center exit, 0 in the port and for the first flash.
# After the exit the head turns to that side, so the LED panel above the center
# port lies in another part of the visual field; this kernel is how the flash
# response differs between the two sides. Without it, a side-dependent flash
# response can only go to the turn term, which is not locked to the flashes.
FLASH_SIDE_TERM = True
FLASH_SIDE = "flash_side"
FLASH_RECOVERY = "flash_recovery"
FLASH_RECOVERY_TAU_S = 0.05
# Every flash term: the "flash part" that analyses divide out of the rate.
FLASH_TERMS = (
    FLASH_COMMON,
    FLASH_JUST_BEFORE,
    FLASH_AFTER_EXIT,
    FLASH_RECOVERY,
    FLASH_SIDE,
)
# Turn direction (from 2026-10-15; `candidate_terms.py`): the side of the
# response (+1 right, -1 left) times the `exit_basis` (`TURN_DIRECTION_BASES`
# raised cosines, even in log(t + `EXIT_LOG_STRETCH_S`), from the center exit
# to `TURN_DIRECTION_S` after it, the 95th percentile of the time from the exit
# to the response entry in both mice); after that the last cosine keeps its
# value up to the response entry, where the bins of the trial end. 0 before the
# exit, where the side is confounded with the stimulus. A direction-specific
# movement signal, which motion energy cannot carry. It replaced one column for
# the side after the exit (first canonical correlation 0.9 between the two).
# Candidates that failed or were not taken (time in trial, accumulated
# evidence, flash × after exit × gap) are recorded in git history.
TURN_DIRECTION_TERM = True
TURN_DIRECTION = "turn_direction"
TURN_DIRECTION_S = 1.3
TURN_DIRECTION_BASES = 8
# The log stretch of the exit basis. It has the value of the hold kernel,
# but its own name, so that a grid of the hold kernel (`hold_grid.py`)
# does not change the exit basis also.
EXIT_LOG_STRETCH_S = 0.025
# Previous outcome, a candidate (`candidate_terms.py`): +1 if the last trial
# with a response was rewarded, -1 if not, over the whole window of the trial
# (0 before the first response of the session). It failed the rule in both
# mice on 2026-10-15. `unique_dev.py` shuffles it over trials.
PREVIOUS_OUTCOME_COLUMN = False
PREVIOUS_OUTCOME = "previous_outcome"
# Response period (decided with Gabriel, 2026-10-15): the `exit_basis` with no
# sign, from the center exit to the response entry; it takes the place of the
# withdrawal kernel. With turn direction it splits the time after the exit into
# a part common to both sides and a part of opposite sign for left and right.
# The two share a direction where the sides differ in number or in the time to
# the response (first canonical correlation 0.39 in GRB006, 0.80 in GRB064,
# where right turns take 734 against 638 ms). It also gives the rate step at
# the exit a term of its own.
RESPONSE_PERIOD_TERM = True
RESPONSE_PERIOD = "response_period"
# Port entry (2026-12-02, asked by Alex Huk): one impulse at the center entry of each trial, with a causal
# kernel over `PORT_ENTRY_WINDOW_S` and 0 after it. It is the rate change of
# time in the center port, on the event that starts it. Unlike the hold kernel
# (`HOLD_KERNEL`) it is not cut at the center exit and does not keep its last
# value after the window: Alex rejects held (square-wave) regressors. The bases
# are those of that kernel: 10 raised cosines, even in log(t + 50 ms). The
# window is the largest 95th percentile of the time from the center entry to
# the center exit over the four sessions of the models, rounded to 50 ms
# (GRB006 0.77, GRB064 0.98, GRB061 1.01, GRB068 0.92 s).
PORT_ENTRY_KERNEL = False
PORT_ENTRY = "port_entry"
PORT_ENTRY_WINDOW_S = 1.0
PORT_ENTRY_BASES = 10
PORT_ENTRY_LOG_STRETCH_S = 0.05
# Choice (2026-12-02, asked by Alex Huk: "a sided response term: 2 variables,
# each an impulse, at the time of a leftward or a rightward choice"): one
# impulse at the center exit, in `CHOICE_LEFT` for a trial with a left response
# and in `CHOICE_RIGHT` for a right response, so each exit is in exactly one of
# the two. Two kernels, not one kernel with a ±1 sign (`TURN_DIRECTION`). Each
# is causal over `CHOICE_WINDOW_S`, with the shape of the `exit_basis` (8 raised
# cosines, even in log(t + `EXIT_LOG_STRETCH_S`)), and 0 after it: no held last
# value. The window is the largest 95th percentile of the time from the center
# exit to the response entry over the sessions other than GRB061, rounded to
# 50 ms (GRB006 1.04, GRB064 0.96, GRB068 0.78 s). GRB061 has a long tail
# (p90 1.22, p95 1.44, p99 1.94 s); a window of 1.45 s left the last basis with
# almost no data in GRB068, and its fits of 2026-12-02 (jobs 8846 and 8847)
# failed in cross-validation with non-finite predictions. So in GRB061 the
# trials that take longer than 1.05 s to reach the response port have modeled
# bins after the window with no choice kernel.
CHOICE_KERNELS = False
CHOICE_LEFT = "choice_left"
CHOICE_RIGHT = "choice_right"
CHOICE_WINDOW_S = 1.05
CHOICE_BASES = 8
CHOICE_LOG_STRETCH_S = EXIT_LOG_STRETCH_S
# Choice kernels from the beginning of the trial (2026-12-10, asked by Anne
# Churchland: a signal that is different for left and right choices can start
# when the stimulus comes on and continue through the center exit; with kernels
# that start at the exit, a larger flash response after the exit cannot be told
# from that signal). `CHOICE_PRE_S` above 0: the impulse stays at the center
# exit, and the kernel also has `CHOICE_PRE_BASES` raised cosines with even
# spacing over that time before the exit (`WithPreEventBasis`); the part after
# the exit is that of M5. This kernel is not causal: it is the rate before the
# exit in the trials that end with that choice. A kernel on the first flash
# (2026-12-10) was removed on 2026-12-11: the committee found it fully
# confounded with the first-flash kernel.
# `CHOICE_EVENT` "response_entry" (2026-12-11, Alex Huk; as in the models of
# the Pillow lab): the impulse is at the response-port entry, and the kernel
# covers only the `CHOICE_WINDOW_S` before it (the model has no bins after the
# response entry, so a causal part has no data). `CHOICE_BASES` raised cosines
# with even spacing (`TaperedCosineBasis`): the cosine on the event is kept, the
# one on the far end is left out, so the kernel goes to 0 there with no step.
CHOICE_EVENT = "exit"
# With "response_entry": True sets the choice columns to 0 in the bins before
# the first flash of the trial (2026-12-11, asked by Gabriel), so the choice
# kernel covers only the first flash to the response entry. Without it a long
# kernel reaches back before the first flash, and before the center entry, in
# the faster trials.
CHOICE_CUT_BEFORE_FIRST_FLASH = False
CHOICE_PRE_S = 0.0
CHOICE_PRE_BASES = 0
# Center exit (2026-12-11, Alex Huk: an exit term apart from the choice terms):
# one impulse at the center exit of each trial, the same for left and right
# trials, with a kernel from `EXIT_WINDOW_S` before to `EXIT_WINDOW_S` after
# the exit. `EXIT_BASES` raised cosines, 100 ms apart, centered from -0.2 to
# +0.2 s (`TaperedCosineBasis`): one smooth basis through the exit, with no
# seam at the event (`WithPreEventBasis` has one by design) and 0 at both ends.
# 100 ms is in the range of the other task kernels (75 to 150 ms).
# False: no term. "common": the one kernel above. "sided" (2026-12-11, asked
# by Gabriel): two kernels with the same basis, the impulse at the center exit
# in `TURN_LEFT` for a trial with a left response and in `TURN_RIGHT` for a
# right response ("left turn", "right turn"), as the choice kernels.
EXIT_KERNEL = False
EXIT = "center_exit"
TURN_LEFT = "turn_left"
TURN_RIGHT = "turn_right"
EXIT_WINDOW_S = 0.3
EXIT_BASES = 5
# One unfiltered column of elapsed time, independent of the capped counter.
FLASH_RAMP = False
FLASH_ELAPSED = False
# One coefficient per 10 ms since the most recent flash, plus the tail.
ELAPSED_EDGES_S = np.arange(1, 31) / 100
# Recovery counter (2026-12-11, Alex Huk: "a counter that ticks and resets at
# each flash, with a kernel"; Gabriel: 0 at a flash, up to 1, back to 0 at the
# next flash): one continuous value, min(time since the last modeled flash /
# `RECOVERY_RAMP_S`, 1) (`recovery_counter`). It is 0 at each flash onset,
# rises linearly, and is 1 (fully recovered) from `RECOVERY_RAMP_S` after the
# flash on, and before the first flash of a trial. A causal kernel on it, with
# the basis of a flash kernel of the same length (8 cosines over 150 ms, 13
# over 250 ms): each column is the counter convolved with one basis function,
# so just after a flash the kernel still sees the value before the reset (set
# by the IFI). Not a gain on the flash kernel and not an interaction. Built per
# trial on the window grid, with the counter before the window (1, before the
# first flash) in front, so no value comes from another trial. Like every
# column it is z-scored on the training rows.
RECOVERY_COUNTER = False
COUNTER = "recovery_counter"
COUNTER_WINDOW_S = 0.15
COUNTER_BASES = 8
# The time to reach 1 (s).
RECOVERY_RAMP_S = 0.3
# The name of the model of `models.MODELS` that this design is, else None
# (the full design). `THESIS_GLM_MODEL` (a name of `models.MODELS`) sets that model for a
# whole run, also in the worker processes, which import this module again.
MODEL = None
if os.environ.get("THESIS_GLM_MODEL"):
    from thesis.ephys.analyses.glm.models import MODELS as _MODELS

    _model = os.environ["THESIS_GLM_MODEL"]
    if _model not in _MODELS:
        raise ValueError(f"THESIS_GLM_MODEL: {_model} is not one of {list(_MODELS)}.")
    for _name, _value in _MODELS[_model].items():
        if _name not in globals():
            raise ValueError(f"THESIS_GLM_MODEL: {_name} is not a design attribute.")
        globals()[_name] = _value
# `THESIS_GLM_TERMS` switches terms on for a whole run, also in the worker
# processes, which import this module again: a comma-separated list of the
# switch names above, for example "PREVIOUS_OUTCOME_COLUMN".
for _switch in filter(None, os.environ.get("THESIS_GLM_TERMS", "").split(",")):
    if globals().get(_switch) is not False:
        raise ValueError(f"THESIS_GLM_TERMS: {_switch} is not a switch of the design.")
    globals()[_switch] = True
HOLD = "hold"
HISTORY_COLUMNS = 10


def penalty_band(item: dict) -> str:
    """Return the penalty band of a regressor of the task manifest."""
    if item["name"] == DRIFT:
        return "nuisance"
    return "flash" if item["group"] == "sensory" else "task"


def switched(settings: dict) -> ExitStack:
    """Set some design attributes of this module for a `with` block, then restore them."""
    stack = ExitStack()
    for name, value in settings.items():
        stack.enter_context(patch.object(sys.modules[__name__], name, value))
    return stack


def exit_basis() -> "StretchedCosineBasis":
    """Return the basis of the response period and the turn direction."""
    return StretchedCosineBasis(
        TURN_DIRECTION_BASES,
        TURN_DIRECTION_S + BINWIDTH_S,
        BINWIDTH_S,
        EXIT_LOG_STRETCH_S,
    )


class StretchedCosineBasis(BasisFunction):
    """Causal raised cosines with even spacing in log(t + stretch_s).

    The bases are close together just after the event and farther apart later.
    A larger `stretch_s` gives a more even spacing; DAMN's log basis is the case
    of a stretch of one bin, which puts most bases in the first 30 ms.
    """

    def __init__(
        self, n_funcs: int, post_s: float, binwidth_s: float | None, stretch_s: float
    ):
        self.n_funcs = n_funcs
        self.stretch_s = stretch_s
        super().__init__(0, post_s, binwidth_s)

    def construct_basis(self):
        times, _, _ = construct_timebins(0, self.post_s, self.binwidth_s)
        warped = np.log(times + self.stretch_s)
        centers = np.linspace(warped[0], warped[-1], self.n_funcs)
        phase = (warped[:, None] - centers[None, :]) * np.pi / (centers[1] - centers[0])
        return 0.5 * (1 + np.cos(np.clip(phase, -np.pi, np.pi))), times


class WithPreEventBasis(BasisFunction):
    """Raised cosines before the event, then the bases of a causal basis.

    `n_pre` raised cosines with even spacing from `pre_s` before the event to
    the event, 0 from the event on; then the columns of `post`, 0 before the
    event. The two parts do not overlap, so the kernel can have a step at the
    event.
    """

    def __init__(self, n_pre: int, pre_s: float, post: BasisFunction):
        self.n_pre = n_pre
        self.post = post
        super().__init__(pre_s, post.post_s, post.binwidth_s)

    def construct_basis(self):
        self.post.set_binwidth(self.binwidth_s)
        after = self.post.basis
        times, _, _ = construct_timebins(self.pre_s, self.post_s, self.binwidth_s)
        n_before = len(times) - len(after)
        if n_before < 1 or not np.allclose(times[n_before:], self.post.basis_time):
            raise ValueError("The bins from the event on must be those of `post`.")
        basis = np.zeros((len(times), self.n_pre + after.shape[1]))
        basis[:n_before, : self.n_pre] = _bumps(
            1 - times[:n_before] / times[0], self.n_pre
        )
        basis[n_before:, self.n_pre :] = after
        return basis, times


class TaperedCosineBasis(BasisFunction):
    """Raised cosines with even spacing from `pre_s` before to `post_s` after the event.

    The cosines are laid from the first bin to the last; a cosine centered on an
    end that is not the event is left out, so the kernel goes to 0 there with
    no step. `n_funcs` is the number that is kept.
    """

    def __init__(self, n_funcs: int, pre_s: float, post_s: float, binwidth_s):
        self.n_funcs = n_funcs
        super().__init__(pre_s, post_s, binwidth_s)

    def construct_basis(self):
        times, _, _ = construct_timebins(self.pre_s, self.post_s, self.binwidth_s)
        first, last = int(times[0] != 0), int(times[-1] != 0)
        count = self.n_funcs + first + last
        position = (times - times[0]) / (times[-1] - times[0])
        return _bumps(position, count)[:, first : count - last], times


def training_zscore(
    values: np.ndarray, train_rows: np.ndarray | slice
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale each column with training rows and reject constants."""
    mean = values[train_rows].mean(axis=0)
    scale = values[train_rows].std(axis=0)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Scaling statistics must be finite.")
    if np.any(scale == 0):
        raise ValueError("Every column must vary in the training rows.")
    scaled = (values - mean) / scale
    if not np.isfinite(scaled).all():
        raise ValueError("Scaled values must be finite.")
    return scaled, mean, scale


def validate_frame_times(times: np.ndarray, n_frames: int) -> np.ndarray:
    """Reject missing, duplicate, unordered, or mismatched frame timestamps."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) != n_frames or n_frames < 2:
        raise ValueError("Video frame count and timestamp count must match.")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Frame timestamps must be finite and strictly increasing.")
    return times


def trial_bins(alignments: np.ndarray) -> dict:
    """Use DAMN's native equal grid and a random whole-trial 60/20/20 split."""
    alignments = np.asarray(alignments, dtype=float)
    if alignments.ndim != 1 or len(alignments) < 5:
        raise ValueError("At least five trial alignment times are required.")
    if not np.isfinite(alignments).all():
        raise ValueError("Trial alignment times must be finite.")
    centers, edges, _ = construct_timebins(PRE_S, POST_S, BINWIDTH_S)
    starts, stops = alignments + edges[0], alignments + edges[-1]
    if np.any(starts[1:] < stops[:-1]):
        raise ValueError("Windows must be ordered and non-overlapping.")
    n_bins = len(centers)
    n_trials = len(starts)
    order = np.random.default_rng(SPLIT_SEED).permutation(n_trials)
    split = np.full(n_trials, 2, dtype=np.int8)
    split[order[: int(0.8 * n_trials)]] = 1
    split[order[: int(0.6 * n_trials)]] = 0
    rows = np.repeat(np.arange(len(starts)), n_bins)
    return dict(
        bin_center_s=(alignments[:, None] + centers).ravel(),
        relative_bin_centers_s=centers,
        relative_bin_edges_s=edges,
        window_start_s=starts,
        window_stop_s=stops,
        bin_split=split[rows],
        trial_split=split,
    )


def write_stimulus_windows(
    subject: str,
    session: str,
    output: Path,
    trial_numbers: list[int] | None = None,
) -> None:
    """Write first-flash windows, the random split, and the camera-frame map.

    `trial_numbers` keeps only those trials (a fit on a matched subset of the
    trials, `trial_balance.py`); each must be an eligible trial.
    """
    if output.exists():
        raise FileExistsError(output)
    trials = build_trial_table(subject, session, include_frames=False)
    first = trials["stim_pulse_times_s"].str[0].to_numpy(dtype=float)
    t = trials[["center_entry_s", "center_exit_s", "response_port_entry_s"]].to_numpy(
        dtype=float
    )
    completed = (
        trials["response"].isin((-1, 1)).to_numpy()
        & trials["early_withdrawal"].fillna(1).eq(0).to_numpy()
    )
    eligible = completed & np.isfinite(first) & np.isfinite(t).all(axis=1)
    ordered = (t[:, 0] <= first) & (first < t[:, 1]) & (t[:, 1] < t[:, 2])
    if np.any(eligible & ~ordered):
        raise ValueError(
            f"Resolve event order before selecting trials: {trials.loc[eligible & ~ordered, 'trial_num'].tolist()}"
        )
    missing_events = int((completed & ~eligible).sum())
    if trial_numbers is not None:
        chosen = trials["trial_num"].isin(trial_numbers).to_numpy()
        if chosen.sum() != len(set(trial_numbers)) or not eligible[chosen].all():
            raise ValueError("Every trial of the subset must be an eligible trial.")
        eligible &= chosen
    # Leave out a trial whose window starts before the window of the kept
    # trial before it ends (a fast trial; GRB068 20261123 trial 97), so that
    # no bin is in two windows.
    overlapping = np.zeros(len(eligible), dtype=bool)
    previous_stop = -np.inf
    for row in np.flatnonzero(eligible):
        if first[row] - PRE_S < previous_stop:
            overlapping[row] = True
        else:
            previous_stop = first[row] + POST_S
    eligible &= ~overlapping
    bins = trial_bins(first[eligible])
    starts, stops = bins["window_start_s"], bins["window_stop_s"]
    summary = dict(
        subject_name=subject,
        session_name=session,
        alignment_event="first measured flash",
        pre_s=PRE_S,
        post_s=POST_S,
        binwidth_s=BINWIDTH_S,
        eligible_trials=int(eligible.sum()),
        trial_subset=trial_numbers is not None,
        completed_trials_missing_events=missing_events,
        overlapping_trials_excluded=[
            int(n) for n in trials["trial_num"].to_numpy()[overlapping]
        ],
        bins_per_trial=len(bins["relative_bin_centers_s"]),
        grid_source="damn.alignment.construct_timebins",
        actual_window_edges_s=bins["relative_bin_edges_s"][[0, -1]].tolist(),
        split="random whole-trial 60/20/20",
        split_seed=SPLIT_SEED,
        split_labels=["train", "validation", "test"],
        split_trial_counts=np.bincount(bins["trial_split"], minlength=3).tolist(),
        video_aligned=False,
    )
    arrays = dict(
        trial_num=trials["trial_num"].to_numpy(),
        eligible_trials=eligible,
        selected_trial_rows=np.flatnonzero(eligible),
        first_stim_s=first,
        response_entry_s=t[:, 2],
        **bins,
    )
    from labdata.schema import DatasetVideo, File

    key = dict(subject_name=subject, session_name=session, video_name="cam0")
    video = (DatasetVideo & key).fetch1()
    paths, missing = (File & (DatasetVideo.File & key)).check_if_files_local()
    if (
        missing
        or len(paths) != 1
        or not any(view in str(paths[0]) for view in VIDEO_VIEWS)
    ):
        raise ValueError(
            f"Expected one local cam0 video ({' or '.join(VIDEO_VIEWS)}); "
            f"missing: {missing}."
        )
    from thesis.ephys.preprocessing.audit_camera_pulses import align_video_frames

    frames = validate_frame_times(
        align_video_frames(subject, session)[0], int(video["n_frames"])
    )
    rows = np.full(len(frames), -1, dtype=int)
    for i, (start, stop) in enumerate(zip(starts, stops, strict=True)):
        lo = np.searchsorted(frames, start, side="right") - 1
        hi = np.searchsorted(frames, stop)
        if lo < 0 or hi >= len(frames):
            raise ValueError(f"Video does not cover window {i}.")
        if np.any(rows[lo : hi + 1] != -1):
            raise ValueError("Video support overlaps between trial windows.")
        rows[lo : hi + 1] = i
    split = np.full(len(frames), -1, dtype=np.int8)
    keep = rows >= 0
    split[keep] = bins["trial_split"][rows[keep]]
    arrays.update(frame_times_s=frames, frame_trial_row=rows, frame_split=split)
    import subprocess

    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,width,height",
                "-of",
                "json",
                str(paths[0]),
            ],
            text=True,
        )
    )["streams"][0]
    if int(info["nb_frames"]) != len(frames):
        raise ValueError("Video header and frame timestamp counts differ.")
    summary.update(
        video_aligned=True,
        video_path=str(paths[0]),
        n_frames=len(frames),
        width=info["width"],
        height=info["height"],
        frame_times_source="align_video_frames (labdata)",
    )
    with atomic_output(output) as handle:
        np.savez_compressed(
            handle, allow_pickle=False, metadata_json=json.dumps(summary), **arrays
        )
    print(json.dumps(summary, indent=2))


def task_temporal_bases(*, defer: bool = False) -> dict[str, BasisFunction]:
    """Return task bases, optionally leaving construction to the master matrix."""
    # Most flashes are 40 ms apart. Linear spacing keeps resolution across the
    # short response window instead of spending log-spaced bases below 10 ms.
    binwidth_s = None if defer else BINWIDTH_S
    flash = (
        RaisedCosineBasis(FLASH_BASES, 0, FLASH_WINDOW_S + BINWIDTH_S, binwidth_s)
        if FLASH_LOG_STRETCH_S is None
        else StretchedCosineBasis(
            FLASH_BASES, FLASH_WINDOW_S + BINWIDTH_S, binwidth_s, FLASH_LOG_STRETCH_S
        )
    )
    withdrawal = RaisedCosineBasis(
        WITHDRAWAL_BASES,
        WITHDRAWAL_PRE_S + BINWIDTH_S * (WITHDRAWAL_PRE_S > 0),
        WITHDRAWAL_WINDOW_S + BINWIDTH_S,
        binwidth_s,
    )
    choice = StretchedCosineBasis(
        CHOICE_BASES, CHOICE_WINDOW_S + BINWIDTH_S, binwidth_s, CHOICE_LOG_STRETCH_S
    )
    if CHOICE_EVENT == "response_entry":
        choice = TaperedCosineBasis(
            CHOICE_BASES, CHOICE_WINDOW_S + BINWIDTH_S, BINWIDTH_S, binwidth_s
        )
    elif CHOICE_PRE_S:
        choice = WithPreEventBasis(CHOICE_PRE_BASES, CHOICE_PRE_S + BINWIDTH_S, choice)
    bases = {
        FLASH_COMMON: flash,
        **{name: flash for name in flash_class_names()},
        FLASH_JUST_BEFORE: flash,
        FLASH_AFTER_EXIT: flash,
        FLASH_RECOVERY: flash,
        FLASH_SIDE: flash,
        "hold": (
            StretchedCosineBasis(
                HOLD_BASES, HOLD_WINDOW_S + BINWIDTH_S, binwidth_s, HOLD_LOG_STRETCH_S
            )
            if HOLD_LOG_STRETCH_S
            else RaisedCosineBasis(
                HOLD_BASES, 0, HOLD_WINDOW_S + BINWIDTH_S, binwidth_s
            )
        ),
        "withdrawal": withdrawal,
        PORT_ENTRY: StretchedCosineBasis(
            PORT_ENTRY_BASES,
            PORT_ENTRY_WINDOW_S + BINWIDTH_S,
            binwidth_s,
            PORT_ENTRY_LOG_STRETCH_S,
        ),
        # One basis object for both sides.
        **dict.fromkeys((CHOICE_LEFT, CHOICE_RIGHT), choice),
        # One basis object for the common term and the two sides.
        **dict.fromkeys(
            (EXIT, TURN_LEFT, TURN_RIGHT),
            TaperedCosineBasis(
                EXIT_BASES,
                EXIT_WINDOW_S + BINWIDTH_S,
                EXIT_WINDOW_S + BINWIDTH_S,
                binwidth_s,
            ),
        ),
        # Last: its columns come after the event regressors (`build_task_design`).
        # Its own object, not the flash basis, though the same shape.
        COUNTER: RaisedCosineBasis(
            COUNTER_BASES, 0, COUNTER_WINDOW_S + BINWIDTH_S, binwidth_s
        ),
    }
    if EXIT_KERNEL not in (False, "common", "sided"):
        raise ValueError(f"Unknown exit kernel {EXIT_KERNEL!r}.")
    if EXIT_KERNEL != "common":
        del bases[EXIT]
    if EXIT_KERNEL != "sided":
        del bases[TURN_LEFT], bases[TURN_RIGHT]
    if not RECOVERY_COUNTER:
        del bases[COUNTER]
    if not PORT_ENTRY_KERNEL:
        del bases[PORT_ENTRY]
    if not CHOICE_KERNELS:
        del bases[CHOICE_LEFT], bases[CHOICE_RIGHT]
    if not HOLD_KERNEL:
        del bases["hold"]
    if flash_class_names():
        del bases[FLASH_COMMON]
    if not FLASH_AFTER_EXIT_TERM:
        del bases[FLASH_AFTER_EXIT]
    if not FLASH_RECOVERY_TERM:
        del bases[FLASH_RECOVERY]
    if not FLASH_SIDE_TERM:
        del bases[FLASH_SIDE]
    if not FLASH_JUST_BEFORE_TERM:
        del bases[FLASH_JUST_BEFORE]
    if not WITHDRAWAL_KERNEL:
        del bases["withdrawal"]
    return bases


def flash_gap_names() -> list[str]:
    """Return the name of the flash kernel of each gap class, shortest gap first."""
    return [
        f"{FLASH_GAP}_{index + 1}" for index in range(len(FLASH_GAP_EDGES_S) + 1)
    ] * bool(FLASH_GAP_EDGES_S)


def flash_class_names() -> list[str]:
    """Return the name of the kernel of each flash class; none for one common kernel."""
    if FLASH_CLASS_RULE == "gap":
        return flash_gap_names()
    return list(FLASH_CLASS_NAMES[FLASH_CLASS_RULE])


def flash_classes(trials) -> list[tuple[str, np.ndarray, str]]:
    """Return the name, flash mask and coding of each flash class.

    The masks are over the modeled flashes, in the order of `flash_events`.
    Each modeled flash must be in exactly one class. Empty with one common
    kernel. A new rule (for example time bins from the first flash) is one
    more branch here, with its names in `FLASH_CLASS_NAMES`.
    """
    names = flash_class_names()
    if not names:
        return []
    first = np.isinf(flash_gaps(trials))
    if FLASH_CLASS_RULE == "gap":
        index = flash_gap_class(trials)
        limits = [f"{1000 * limit:.0f}" for limit in FLASH_GAP_EDGES_S]
        codings = [
            *(f"flashes with a gap up to {limit} ms" for limit in limits),
            f"flashes with a gap above {limits[-1]} ms, and the first flash of a trial",
        ]
        masks = [index == value for value in range(len(names))]
    elif FLASH_CLASS_RULE == "first":
        codings = ["the first flash of a trial", "every other flash"]
        masks = [first, ~first]
    elif FLASH_CLASS_RULE == "period":
        after = flash_after_exit(trials).astype(bool)
        codings = [
            "the first flash of a trial",
            "a later flash before the center exit",
            "a later flash at or after the center exit",
        ]
        masks = [first, ~first & ~after, after]
    elif FLASH_CLASS_RULE == "period_first":
        after = flash_after_exit(trials).astype(bool)
        # The flash before in the same trial was after the exit too. A first
        # flash of a trial is never after the exit (`flash_after_exit`).
        before = np.roll(after, 1)
        before[first] = False
        exit_first = after & ~before
        codings = [
            "the first flash of a trial",
            "a later flash before the center exit",
            "the first flash at or after the center exit",
            "a later flash after the center exit",
        ]
        masks = [first, ~first & ~after, exit_first, after & ~exit_first]
    else:
        raise ValueError(f"Unknown flash class rule {FLASH_CLASS_RULE!r}.")
    if not np.all(np.sum(masks, axis=0) == 1):
        raise ValueError("Each modeled flash must be in exactly one flash class.")
    return list(zip(names, masks, codings, strict=True))


def gap_flash_terms() -> list[str]:
    """Return the flash terms that code the gap: the classes, or common + modifier."""
    if flash_class_names():
        return flash_class_names()
    return [FLASH_COMMON, *[FLASH_JUST_BEFORE] * FLASH_JUST_BEFORE_TERM]


def short_gap_s() -> float:
    """Return the limit of a short gap: the first class limit, or the modifier's."""
    return FLASH_GAP_EDGES_S[0] if FLASH_GAP_EDGES_S else FLASH_JUST_BEFORE_S


def flash_gap_class(trials) -> np.ndarray:
    """Return the gap class of each modeled flash, in the order of `flash_events`.

    The class is the number of limits of `FLASH_GAP_EDGES_S` that are below the
    gap from the flash before. The first flash of a trial is in the last class.
    """
    return np.searchsorted(FLASH_GAP_EDGES_S, flash_gaps(trials), side="left")


def flash_gaps(trials) -> np.ndarray:
    """Return the gap from the flash before of each modeled flash (s).

    In the order of `flash_events`; the first flash of a trial has an infinite
    gap.
    """
    gaps_by_trial = []
    for flashes, center_entry, response_entry in zip(
        trials["stim_pulse_times_s"],
        trials["center_entry_s"],
        trials["response_port_entry_s"],
        strict=True,
    ):
        flashes = np.asarray(flashes, dtype=float)
        modeled = flashes[(flashes >= center_entry) & (flashes <= response_entry)]
        gaps_by_trial.append(np.diff(modeled, prepend=-np.inf))
    return np.concatenate(gaps_by_trial)


def recovery_value(gaps_s, center: float) -> np.ndarray:
    """Return the value of the recovery term at each gap (s), for a design center.

    r = 1 - exp(-gap / FLASH_RECOVERY_TAU_S) minus the center, for a gap above
    `short_gap_s()`; 0 for a short gap. An infinite gap (the first flash of a
    trial) has r = 1.
    """
    gaps = np.asarray(gaps_s, dtype=float)
    recovered = 1 - np.exp(-gaps / FLASH_RECOVERY_TAU_S)
    return np.where(gaps > short_gap_s(), recovered - center, 0.0)


def recovery_center(trials) -> float:
    """Return the mean recovery r of the long-gap modeled flashes of a session."""
    gaps = flash_gaps(trials)
    long = gaps > short_gap_s()
    return float(np.mean(1 - np.exp(-gaps[long] / FLASH_RECOVERY_TAU_S)))


def flash_recovery(trials) -> np.ndarray:
    """Return the centered recovery value of each modeled flash (`FLASH_RECOVERY`).

    In the order of `flash_events`; the center is `recovery_center`, saved in
    the design metadata so that the kernels can be read at any gap.
    """
    return recovery_value(flash_gaps(trials), recovery_center(trials))


def flash_events(trials) -> np.ndarray:
    """Return the times of the modeled flashes: center entry to response entry."""
    times = []
    for flashes, center_entry, response_entry in zip(
        trials["stim_pulse_times_s"],
        trials["center_entry_s"],
        trials["response_port_entry_s"],
        strict=True,
    ):
        flashes = np.asarray(flashes, dtype=float)
        modeled = flashes[(flashes >= center_entry) & (flashes <= response_entry)]
        if not len(modeled):
            raise ValueError("Every modeled trial must contain at least one flash.")
        times.append(modeled)
    return np.concatenate(times)


def recovery_counter(times: np.ndarray, trials) -> np.ndarray:
    """Return the recovery counter (s) at `times` (one row per trial).

    min(time since the last modeled flash of the trial (as `flash_events`) /
    `RECOVERY_RAMP_S`, 1): 0 at each flash, 1 when fully recovered and before
    the first flash.
    """
    since = time_since_flash(times, trials, before_first=RECOVERY_RAMP_S)
    return np.minimum(since / RECOVERY_RAMP_S, 1.0)


def time_since_flash(
    times: np.ndarray, trials, *, before_first: float = 0.0
) -> np.ndarray:
    """Seconds since the latest modeled flash, resetting independently per trial."""
    out = np.empty_like(times, dtype=float)
    for row, (flashes, center_entry, response_entry) in enumerate(
        zip(
            trials["stim_pulse_times_s"],
            trials["center_entry_s"],
            trials["response_port_entry_s"],
            strict=True,
        )
    ):
        flashes = np.asarray(flashes, dtype=float)
        modeled = flashes[(flashes >= center_entry) & (flashes <= response_entry)]
        if not len(modeled) or np.any(np.diff(modeled) < 0):
            raise ValueError("Expected ordered flash times in each modeled trial.")
        last = np.searchsorted(modeled, times[row], side="right") - 1
        since = times[row] - modeled[np.maximum(last, 0)]
        out[row] = np.where(last >= 0, since, before_first)
    return out


def elapsed_flash_ms(
    times: np.ndarray, trials, *, cutoff_ms: int | None = 300
) -> np.ndarray:
    """One-hot ms indices, inactive (-1) before the first flash and at cutoff.

    Each flash restarts the 0–299 ms sequence. Pass None for uncapped lags.
    Keep the compact index representation to avoid a dense time-by-lag array.
    Round away floating-point subtraction error at exact ms boundaries.
    """
    elapsed = time_since_flash(times, trials, before_first=-1.0)
    lags = np.maximum(-1, np.floor(np.round(elapsed * 1000, 7))).astype(int)
    if cutoff_ms is not None:
        lags[lags >= cutoff_ms] = -1
    return lags


def elapsed_flash_bins(times: np.ndarray, trials) -> np.ndarray:
    """One active lag bin after a flash, none before the first flash.

    Each flash resets the clock, so successive kernels never overlap.
    The last column pools elapsed times of 300 ms or more.
    """
    elapsed = time_since_flash(times, trials, before_first=-1.0).ravel()
    indices = np.searchsorted(ELAPSED_EDGES_S, elapsed, side="right")
    block = np.zeros((len(indices), len(ELAPSED_EDGES_S) + 1))
    active = elapsed >= 0
    block[np.flatnonzero(active), indices[active]] = 1
    return block


def flash_after_exit(trials) -> np.ndarray:
    """Return the period of each modeled flash, in the order of `flash_events`.

    1 for a flash at or after the center exit and 0 for a flash in the
    port, so the common flash kernel is the response in the port and the
    flash × after exit kernel is how the exit changes it (to 2026-10-16 the values
    were centered, which made the common kernel a mean of the two periods;
    the same columns in span). The first flash
    of a trial gets 0: it is always in the port. The period is that of the
    flash time; the kernel of a flash just before the exit goes on after it.
    """
    after, first = [], []
    for flashes, center_entry, center_exit, response_entry in zip(
        trials["stim_pulse_times_s"],
        trials["center_entry_s"],
        trials["center_exit_s"],
        trials["response_port_entry_s"],
        strict=True,
    ):
        flashes = np.asarray(flashes, dtype=float)
        modeled = flashes[(flashes >= center_entry) & (flashes <= response_entry)]
        after.append(modeled >= center_exit)
        first.append(np.arange(len(modeled)) == 0)
    after = np.concatenate(after).astype(float)
    first = np.concatenate(first)
    return np.where(first, 0.0, after)


def flash_side(trials) -> np.ndarray:
    """Return the side of the response for each modeled flash after the exit.

    +1 right, -1 left, in the order of `flash_events`; 0 for a flash in the
    port and for the first flash of a trial (as `flash_after_exit`).
    """
    sides = []
    for flashes, center_entry, response_entry, response in zip(
        trials["stim_pulse_times_s"],
        trials["center_entry_s"],
        trials["response_port_entry_s"],
        trials["response"],
        strict=True,
    ):
        flashes = np.asarray(flashes, dtype=float)
        modeled = (flashes >= center_entry) & (flashes <= response_entry)
        sides.append(np.full(int(modeled.sum()), float(response)))
    sides = np.concatenate(sides)
    if not np.isin(sides, (-1.0, 1.0)).all():
        raise ValueError("Every modeled trial needs a response side of -1 or 1.")
    return flash_after_exit(trials) * sides


def _bumps(position: np.ndarray, count: int) -> np.ndarray:
    """Return `count` raised cosines with even spacing over a position of 0 to 1.

    Each one is two spacings wide, so they add up to 1 from 0 to 1; outside
    that range they are 0.
    """
    centers = np.linspace(0, 1, count)
    distance = (np.asarray(position)[..., None] - centers) / (centers[1] - centers[0])
    return np.where(np.abs(distance) < 1, 0.5 * (1 + np.cos(np.pi * distance)), 0.0)


def session_drift_columns(trial_times: np.ndarray) -> np.ndarray:
    """Return the drift columns of each trial: smooth bumps over the session.

    `DRIFT_BASES` raised cosines with even spacing from the first to the last
    trial, each two spacings wide, so they add up to 1 at every time. The last
    one is left out, because the model has an intercept. So there are
    `DRIFT_BASES` - 1 columns.
    """
    if DRIFT_SPLINE:
        from sklearn.preprocessing import SplineTransformer

        return SplineTransformer(
            n_knots=DRIFT_KNOTS, degree=3, include_bias=False
        ).fit_transform(trial_times[:, None])
    position = (trial_times - trial_times.min()) / np.ptp(trial_times)
    return _bumps(position, DRIFT_BASES)[:, :-1]


def build_task_design(alignments: np.ndarray, trials) -> tuple[np.ndarray, list[dict]]:
    """Build the sensory and task columns: DAMN event kernels and the port state."""
    bases = task_temporal_bases(defer=True)
    holds = trials["center_exit_s"].to_numpy(dtype=float) - np.asarray(alignments)
    flashes = flash_events(trials)
    just_before = flash_gaps(trials) <= FLASH_JUST_BEFORE_S
    exits = trials["center_exit_s"].to_numpy(dtype=float)
    left = trials["response"].to_numpy() == -1
    right = trials["response"].to_numpy() == 1
    if CHOICE_KERNELS and left.sum() + right.sum() != len(trials):
        raise ValueError("Each center exit must be in exactly one choice term.")
    if CHOICE_EVENT not in ("exit", "response_entry"):
        raise ValueError(f"Unknown choice event {CHOICE_EVENT!r}.")
    if CHOICE_EVENT == "response_entry":
        choice_times = trials["response_port_entry_s"].to_numpy(dtype=float)
        choice_event = "response entry"
        choice_span = f"from {CHOICE_WINDOW_S} s before it to it"
    else:
        choice_times, choice_event = exits, "center exit"
        choice_span = f"from {CHOICE_PRE_S} s before it, " * bool(CHOICE_PRE_S) + (
            f"0 after {CHOICE_WINDOW_S} s"
        )
    specifications = [
        *(
            (name, flashes[mask], None, "sensory", coding)
            for name, mask, coding in flash_classes(trials)
        ),
        (
            FLASH_COMMON,
            flashes,
            None,
            "sensory",
            "each measured flash from initiation through response entry",
        ),
        (
            FLASH_JUST_BEFORE,
            flashes[just_before],
            None,
            "sensory",
            f"flashes with a flash up to {1000 * FLASH_JUST_BEFORE_S:.0f} ms before",
        ),
        (
            FLASH_AFTER_EXIT,
            flashes,
            flash_after_exit(trials),
            "sensory",
            "1 for a flash after the center exit, 0 in the port; the first flash is 0",
        ),
        (
            FLASH_RECOVERY,
            flashes,
            flash_recovery(trials) if FLASH_RECOVERY_TERM else None,
            "sensory",
            f"1 - exp(-gap / {1000 * FLASH_RECOVERY_TAU_S:.0f} ms), centered, "
            "for a flash after a long gap; 0 after a short gap",
        ),
        (
            FLASH_SIDE,
            flashes,
            flash_side(trials) if FLASH_SIDE_TERM else None,
            "sensory",
            "the side of the response (+1 right, -1 left) for a flash after "
            "the center exit; 0 in the port and for the first flash",
        ),
        (
            "hold",
            np.asarray(alignments, dtype=float),
            None,
            "task",
            "one kernel on the first flash, zero from the center exit on",
        ),
        (
            "withdrawal",
            trials["center_exit_s"].to_numpy(dtype=float),
            None,
            "task",
            "one withdrawal per completed trial",
        ),
        (
            PORT_ENTRY,
            trials["center_entry_s"].to_numpy(dtype=float),
            None,
            "task",
            f"one kernel on the center entry, 0 after {PORT_ENTRY_WINDOW_S} s",
        ),
        (
            CHOICE_LEFT,
            choice_times[left],
            None,
            "task",
            f"one kernel on the {choice_event} of a left trial, {choice_span}",
        ),
        (
            CHOICE_RIGHT,
            choice_times[right],
            None,
            "task",
            f"one kernel on the {choice_event} of a right trial, {choice_span}",
        ),
        (
            EXIT,
            exits,
            None,
            "task",
            f"one kernel on the center exit, from {EXIT_WINDOW_S} s before to "
            f"{EXIT_WINDOW_S} s after it",
        ),
        *(
            (
                name,
                exits[side],
                None,
                "task",
                f"one kernel on the center exit of a {word} trial, from "
                f"{EXIT_WINDOW_S} s before to {EXIT_WINDOW_S} s after it",
            )
            for name, side, word in (
                (TURN_LEFT, left, "left"),
                (TURN_RIGHT, right, "right"),
            )
        ),
    ]
    specifications = [spec for spec in specifications if spec[0] in bases]
    design = DesignMatrix(alignments, PRE_S, POST_S, BINWIDTH_S)
    for name, times, values, group, _ in specifications:
        design.add_regressor(
            EventRegressor(
                name,
                times,
                event_values=values,
                basis_objects=[bases[name]],
                tags=group.split(),
            )
        )
    design.build_matrix()
    manifest = []
    for name, times, _, group, coding in specifications:
        basis = design.select(name=name).basis_functions[0]
        manifest.append(
            {
                "name": name,
                "group": group,
                "events": len(times),
                "columns": basis.basis.shape[1],
                "kernel_range_s": [
                    float(basis.basis_time[0]),
                    float(basis.basis_time[-1]),
                ],
                "coding": coding,
            }
        )
    centers, _, _ = construct_timebins(PRE_S, POST_S, BINWIDTH_S)
    times = np.asarray(alignments, dtype=float)[:, None] + centers
    before_exit = times < trials["center_exit_s"].to_numpy(dtype=float)[:, None]
    values = np.array(design.X, dtype=float)
    cursor = 0
    for item in manifest:  # the hold kernel ends at the center exit
        if item["name"] == "hold":
            columns = slice(cursor, cursor + item["columns"])
            # No step goes with the kernel. In a trial with a hold longer than
            # the window, the kernel keeps its last value up to the center exit.
            beyond = (times - np.asarray(alignments)[:, None]) > HOLD_WINDOW_S
            hold_basis = design.select(name="hold").basis_functions[0]
            values[beyond.ravel(), columns] = hold_basis.basis[-1]
            values[:, columns] *= before_exit.ravel()[:, None]
            item["trials_longer_than_window"] = int(np.sum(holds > HOLD_WINDOW_S))
        if CHOICE_CUT_BEFORE_FIRST_FLASH and item["name"] in (
            CHOICE_LEFT,
            CHOICE_RIGHT,
        ):
            if CHOICE_EVENT != "response_entry":
                raise ValueError("The cut is for choice kernels on the response entry.")
            columns = slice(cursor, cursor + item["columns"])
            before_first = times < np.asarray(alignments, dtype=float)[:, None]
            values[before_first.ravel(), columns] = 0.0
            item["coding"] += "; 0 before the first flash of the trial"
        cursor += item["columns"]
    if RECOVERY_COUNTER:
        # Causal convolution per trial; the bins before the window hold the
        # counter before the first flash, so no value comes from another trial.
        basis = bases[COUNTER]
        basis.ensure_constructed(BINWIDTH_S)
        lags = len(basis.basis) - 1
        before = times[:, :1] - BINWIDTH_S * np.arange(lags, 0, -1)
        counter = recovery_counter(np.hstack((before, times)), trials)
        block = np.stack(
            [lfilter(b, 1, counter, axis=1)[:, lags:] for b in basis.basis.T], axis=-1
        )
        values = np.column_stack((values, block.reshape(-1, block.shape[-1])))
        manifest.append(
            {
                "name": COUNTER,
                "group": "sensory",
                "events": len(flashes),
                "columns": block.shape[-1],
                "kernel_range_s": [0.0, float(basis.basis_time[-1])],
                "coding": "min(time since the last flash / "
                f"{RECOVERY_RAMP_S} s, 1): 0 at each flash, 1 before the first "
                "flash; convolved with a causal basis",
            }
        )
    if FLASH_ELAPSED:
        block = elapsed_flash_bins(times, trials)
        values = np.column_stack((values, block))
        manifest.append(
            {
                "name": "elapsed_flash_bins",
                "group": "sensory",
                "events": len(flashes),
                "columns": block.shape[1],
                "edges_s": ELAPSED_EDGES_S.tolist(),
                "coding": "One elapsed-time bin since the last flash, none before the first",
            }
        )
    if FLASH_RAMP:
        values = np.column_stack((values, time_since_flash(times, trials).ravel()))
        manifest.append(
            {
                "name": "time_since_flash",
                "group": "sensory",
                "events": len(flashes),
                "columns": 1,
                "coding": "Seconds since the last flash, zero before the first flash",
            }
        )
    if FIXATION_COLUMN:
        entry = trials["center_entry_s"].to_numpy(dtype=float)[:, None]
        first = np.asarray(alignments, dtype=float)[:, None]
        values = np.column_stack((values, ((times >= entry) & (times < first)).ravel()))
        manifest.append(
            {
                "name": FIXATION,
                "group": "task",
                "events": len(alignments),
                "columns": 1,
                "coding": "1 from center entry to the first flash, else 0",
            }
        )
    if PREVIOUS_SIDE_COLUMN:
        # +1 (right) or -1 (left) up to the center exit; 0 from the exit on, and
        # in the trials before the first response of the session.
        last = np.nan_to_num(trials["last_side"].to_numpy(dtype=float))[:, None]
        values = np.column_stack((values, (last * before_exit).ravel()))
        manifest.append(
            {
                "name": PREVIOUS_SIDE,
                "group": "task",
                "events": int(np.count_nonzero(last)),
                "columns": 1,
                "coding": "+1 (right) or -1 (left) for the side of the last "
                "response, up to the center exit, else 0",
            }
        )
    if PREVIOUS_OUTCOME_COLUMN:
        outcome = np.nan_to_num(trials["last_outcome"].to_numpy(dtype=float))[:, None]
        values = np.column_stack(
            (values, np.repeat(outcome, times.shape[1], axis=1).ravel())
        )
        manifest.append(
            {
                "name": PREVIOUS_OUTCOME,
                "group": "task",
                "events": int(np.count_nonzero(outcome)),
                "columns": 1,
                "coding": "+1 (rewarded) or -1 (not) for the last trial with a "
                "response, over the whole window, else 0",
            }
        )
    if SESSION_DRIFT:
        drift = session_drift_columns(np.asarray(alignments, dtype=float))
        values = np.column_stack((values, np.repeat(drift, times.shape[1], axis=0)))
        manifest.append(
            {
                "name": DRIFT,
                "group": "task",
                "events": len(alignments),
                "columns": drift.shape[1],
                "coding": "raised cosines (or a cubic spline) of the time of the "
                "trial in the session",
            }
        )
    since_exit = times - trials["center_exit_s"].to_numpy(dtype=float)[:, None]
    after_exit = since_exit >= 0
    # After `TURN_DIRECTION_S`, the last cosine keeps its value (1).
    basis = exit_basis().basis
    index = np.clip(np.rint(since_exit / BINWIDTH_S).astype(int), 0, len(basis) - 1)
    turn = basis[index] * after_exit[..., None]
    side = np.where(trials["response"].to_numpy() == 1, 1.0, -1.0)[:, None, None]
    for name, used, block, coding in (
        (
            RESPONSE_PERIOD,
            RESPONSE_PERIOD_TERM,
            turn,
            f"{TURN_DIRECTION_BASES} raised cosines from the center exit to "
            f"{TURN_DIRECTION_S} s after it, the last one held to the response entry",
        ),
        (
            TURN_DIRECTION,
            TURN_DIRECTION_TERM,
            side * turn,
            f"+1 (right) or -1 (left) times {TURN_DIRECTION_BASES} raised cosines "
            f"from the center exit to {TURN_DIRECTION_S} s after it, the last one "
            "held to the response entry",
        ),
    ):
        if used:
            values = np.column_stack((values, block.reshape(-1, block.shape[-1])))
            manifest.append(
                {
                    "name": name,
                    "group": "task",
                    "events": len(alignments),
                    "columns": block.shape[-1],
                    "coding": coding,
                }
            )
    if not IN_PORT_COLUMN:
        return values, manifest
    # Earlier parameterization of the hold term: one state column with no temporal basis.
    start = (
        np.asarray(alignments, dtype=float)
        if STATE_FROM_FIRST_FLASH
        else trials["center_entry_s"].to_numpy(dtype=float)
    )
    in_port = (times >= start[:, None]) & (
        times < trials["center_exit_s"].to_numpy(dtype=float)[:, None]
    )
    manifest.append(
        {
            "name": IN_PORT,
            "group": "task",
            "events": len(alignments),
            "columns": 1,
            "coding": f"1 from {'first flash' if STATE_FROM_FIRST_FLASH else 'center entry'}"
            " to center exit, else 0",
        }
    )
    return np.column_stack((values, in_port.ravel())), manifest


def spike_history_basis(*, defer: bool = False) -> RaisedCosineBasis:
    """Return 10 log-spaced functions at strictly past lags 1 through 100 ms."""
    binwidth_s = None if defer else BINWIDTH_S
    return RaisedCosineBasis(HISTORY_COLUMNS, 0, 0.1, binwidth_s, log_scale=True)


def build_unit_history(alignments: np.ndarray, spike_times: np.ndarray) -> np.ndarray:
    """Return one unit's 10 strictly past self-history columns.

    Shifting the spike times by one bin keeps the filter causal, so the count in
    a bin is never a predictor of itself.
    """
    design = DesignMatrix(alignments, PRE_S, POST_S, BINWIDTH_S)
    design.add_regressor(
        EventRegressor(
            "self_history",
            np.asarray(spike_times, dtype=float) + BINWIDTH_S,
            basis_objects=[spike_history_basis(defer=True)],
            tags="history",
        )
    )
    design.build_matrix()
    history = np.asarray(design.X)
    if history.shape[1] != HISTORY_COLUMNS:
        raise ValueError("Expected 10 strictly past self-history columns.")
    return history


def _design_with_history(
    common: np.ndarray,
    history: np.ndarray,
    common_columns: int,
    rows: np.ndarray | None = None,
) -> np.ndarray:
    """Append a unit's standardized history block to the shared design.

    Pass `rows` to build only the rows a fit needs. Materializing all 775,866
    and then slicing costs the full array plus every slice; roughly half those
    rows are masked out after response entry and never scored.
    """
    index = slice(None) if rows is None else rows
    height = common.shape[0] if rows is None else int(np.count_nonzero(rows))
    design = np.empty((height, common_columns + history.shape[1]), dtype=np.float32)
    design[:, :common_columns] = common[index, :common_columns]
    design[:, common_columns:] = history[index]
    return design


def _load_windows(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as windows:
        selected_rows = windows["selected_trial_rows"]
        eligible = windows["eligible_trials"]
        return {
            "metadata": json.loads(str(windows["metadata_json"])),
            "selected_rows": selected_rows.copy(),
            "selected_trial_numbers": windows["trial_num"][selected_rows].copy(),
            "alignments": windows["first_stim_s"][eligible].copy(),
            "split": windows["bin_split"].copy(),
            "bin_times": windows["bin_center_s"].copy(),
            "relative_centers": windows["relative_bin_centers_s"].copy(),
            "response_times": windows["response_entry_s"][eligible].copy(),
        }


def _load_selected_trials(prepared: dict):
    metadata = prepared["metadata"]
    trials = build_trial_table(
        metadata["subject_name"], metadata["session_name"], include_frames=False
    )
    # The outcome of the last trial with a response before this one: +1 rewarded,
    # -1 not; from the full table, so that early withdrawals are skipped.
    responded = trials["response"].isin((-1, 1))
    trials = trials.assign(
        last_outcome=np.where(trials["rewarded"] == 1, 1.0, -1.0)
    ).assign(last_outcome=lambda t: t["last_outcome"].where(responded).ffill().shift(1))
    trials = trials.iloc[prepared["selected_rows"]].reset_index(drop=True)
    if not np.array_equal(trials["trial_num"], prepared["selected_trial_numbers"]):
        raise ValueError("Prepared and live trial selections differ.")
    return trials


def _valid_bin_mask(prepared: dict) -> np.ndarray:
    """Keep bins at or before that trial's response entry."""
    limits = prepared["response_times"] - prepared["alignments"]
    return (prepared["relative_centers"][None, :] <= limits[:, None]).ravel()


def _split_masks(
    split: np.ndarray, valid: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train / validation / test rows after the response-entry mask."""
    split = np.asarray(split)
    if not np.array_equal(np.unique(split), [0, 1, 2]):
        raise ValueError("Rows must contain train, validation, and test labels.")
    return tuple((split == value) & valid for value in (0, 1, 2))


def prepare_common_design(windows: Path, video: Path, output: Path) -> None:
    """Build and save the shared task and motion-energy design columns."""
    prepared = _load_windows(windows)
    trials = _load_selected_trials(prepared)
    # A model with no video (`models.py`) has no PCs here.
    components = max(VIDEO_COMPONENT_COUNTS, default=0)
    with np.load(video, allow_pickle=False) as data:
        frame_times = data["frame_times_s"].copy()
        # The video file has more PCs than the model can use; keep the first ones.
        scores = data["scores"][:, :components].copy()
    if scores.ndim != 2 or scores.shape[1] != components:
        raise ValueError("The video file has too few motion-energy PCs.")
    if len(frame_times) != len(scores):
        raise ValueError("Video times and score rows must match.")
    if (
        not np.isfinite(frame_times).all()
        or not np.isfinite(scores).all()
        or np.any(np.diff(frame_times) <= 0)
    ):
        raise ValueError("Video times and scores must be finite and time ordered.")

    task_values, task_manifest = build_task_design(prepared["alignments"], trials)
    task_columns = task_values.shape[1]
    valid = _valid_bin_mask(prepared)
    train_rows, _, _ = _split_masks(prepared["split"], valid)
    scaled_base, base_mean, base_scale = training_zscore(task_values, train_rows)
    cursor = 0
    for item in task_manifest:  # the penalty of each band (banded ridge)
        factor = BAND_SCALES[penalty_band(item)]
        if item["name"] == HOLD:
            factor *= HOLD_PENALTY_SCALE
        columns = slice(cursor, cursor + item["columns"])
        scaled_base[:, columns] *= factor
        base_scale[columns] /= factor
        cursor += item["columns"]
    base_names = [
        f"{item['name']}_basis_{index + 1:02d}"
        for item in task_manifest
        for index in range(item["columns"])
    ]
    base_columns = len(base_names)
    total_columns = base_columns + scores.shape[1]

    output.parent.mkdir(parents=True, exist_ok=True)
    matrix_partial = output.with_name(f"{output.name}.partial")
    metadata_path = output.with_suffix(".json")
    metadata_partial = metadata_path.with_name(f"{metadata_path.name}.partial")
    for path in (matrix_partial, metadata_partial):
        if path.exists():
            raise FileExistsError(path)
    matrix = np.lib.format.open_memmap(
        matrix_partial,
        mode="w+",
        dtype=np.float32,
        shape=(len(prepared["split"]), total_columns),
    )
    matrix[:, :base_columns] = scaled_base.astype(np.float32)
    del scaled_base, task_values

    # Sample each PC at the bin centers, on the grid rebuilt from the constants
    # like the spike counts and task design, not the reusable windows file.
    centers, _, _ = construct_timebins(PRE_S, POST_S, BINWIDTH_S)
    sample_times = (prepared["alignments"][:, None] + centers).ravel()
    video_mean = []
    video_scale = []
    video_names = []
    for component in range(scores.shape[1]):
        block = np.interp(
            sample_times, frame_times, scores[:, component], left=0, right=0
        )
        scaled, mean, scale = training_zscore(block[:, None], train_rows)
        scaled *= BAND_SCALES["nuisance"]
        scale /= BAND_SCALES["nuisance"]
        matrix[:, base_columns + component] = scaled[:, 0].astype(np.float32)
        video_mean.extend(mean.tolist())
        video_scale.extend(scale.tolist())
        video_names.append(f"video_pc_{component + 1:03d}")
        if (component + 1) % 10 == 0:
            matrix.flush()
            print(
                f"Built {component + 1} of {scores.shape[1]} video components.",
                flush=True,
            )

    metadata = {
        "rows": matrix.shape[0],
        "columns": matrix.shape[1],
        "dtype": str(matrix.dtype),
        "task_columns": task_columns,
        "base_columns": base_columns,
        "video_components": scores.shape[1],
        "video_columns_per_component": 1,
        "video_component_candidates": list(VIDEO_COMPONENT_COUNTS),
        "column_names": base_names + video_names,
        "task_manifest": task_manifest,
        "training_mean": base_mean.tolist() + video_mean,
        "training_scale": base_scale.tolist() + video_scale,
        "split_row_counts": np.bincount(prepared["split"], minlength=3).tolist(),
        "hold_penalty_scale": HOLD_PENALTY_SCALE,
        "flash_recovery_center": recovery_center(trials)
        if FLASH_RECOVERY_TERM
        else None,
        "flash_recovery_tau_s": FLASH_RECOVERY_TAU_S if FLASH_RECOVERY_TERM else None,
        "band_scales": BAND_SCALES,
        "model": MODEL,
    }
    if MODEL is not None:
        from thesis.ephys.analyses.glm.models import MODELS

        metadata["model_settings"] = MODELS[MODEL]
    matrix.flush()
    del matrix
    with metadata_partial.open("x") as handle:
        json.dump(metadata, handle, indent=2)
    matrix_partial.replace(output)
    metadata_partial.replace(metadata_path)
    omitted = {"column_names", "task_manifest", "training_mean", "training_scale"}
    print(
        json.dumps(
            {key: metadata[key] for key in metadata if key not in omitted}, indent=2
        )
    )


def _common_design_is_current(output: Path) -> bool:
    """Return whether a saved design has the current task and video columns."""
    metadata_path = output.with_suffix(".json")
    if not output.exists() or not metadata_path.exists():
        return False
    try:
        with metadata_path.open() as handle:
            metadata = json.load(handle)
    except (OSError, ValueError):
        return False
    bases = task_temporal_bases()
    manifest = metadata.get("task_manifest", [])
    # The columns with no temporal basis, in the order of `build_task_design`.
    drift_columns = 7 if DRIFT_SPLINE else DRIFT_BASES - 1
    state = [
        (name, columns)
        for name, columns, used in (
            ("elapsed_flash_bins", len(ELAPSED_EDGES_S) + 1, FLASH_ELAPSED),
            ("time_since_flash", 1, FLASH_RAMP),
            (FIXATION, 1, FIXATION_COLUMN),
            (PREVIOUS_SIDE, 1, PREVIOUS_SIDE_COLUMN),
            (PREVIOUS_OUTCOME, 1, PREVIOUS_OUTCOME_COLUMN),
            (DRIFT, drift_columns, SESSION_DRIFT),
            (RESPONSE_PERIOD, TURN_DIRECTION_BASES, RESPONSE_PERIOD_TERM),
            (TURN_DIRECTION, TURN_DIRECTION_BASES, TURN_DIRECTION_TERM),
            (IN_PORT, 1, IN_PORT_COLUMN),
        )
        if used
    ]
    return (
        metadata.get("video_columns_per_component") == 1
        and [item.get("name") for item in manifest]
        == [*bases, *(name for name, _ in state)]
        and [item.get("columns") for item in manifest]
        == [
            *(basis.basis.shape[1] for basis in bases.values()),
            *(columns for _, columns in state),
        ]
        and metadata.get("hold_penalty_scale", 1.0) == HOLD_PENALTY_SCALE
        and metadata.get("band_scales", dict.fromkeys(BAND_SCALES, 1.0)) == BAND_SCALES
        and metadata.get("flash_recovery_tau_s")
        == (FLASH_RECOVERY_TAU_S if FLASH_RECOVERY_TERM else None)
        and (
            not FLASH_ELAPSED
            or manifest[len(bases)].get("edges_s") == ELAPSED_EDGES_S.tolist()
        )
        and metadata.get("model") == MODEL
    )
