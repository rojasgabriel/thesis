"""Fourteen designs of the V1 GLM, from the simplest up.

Question: how much of the V1 spiking does the flash response alone predict,
and does the response to a flash depend on its place in the trial (the first
flash, a later flash in the port, the first flash after the center exit, a
later flash after it)? Then: do two task events, the center entry and the
choice at the center exit, explain the rate that the flash models predict too
high from about 0.1 s after the first flash to the center exit, and the rate
change at the exit? The rule of this rebuild (2026-11-30, Alex Huk): no
interaction terms, no long or held (square-wave) task regressors, each event in
exactly one term of its family; finite event kernels are allowed.

Comparison: fourteen models, each with an intercept, the flash kernels and the
strictly past spike history of the unit, and no motion energy and no session
drift. M0 to M3 have no task terms:

- M0: one flash kernel on every modeled flash (`dmat.FLASH_COMMON`).
- M1: two flash kernels: the first flash of a trial (`dmat.FLASH_FIRST`) |
  every other flash (`dmat.FLASH_OTHER`).
- M2: three flash kernels: the first flash | a later flash before the center
  exit (`dmat.FLASH_LATER_IN_PORT`) | a later flash at or after the center exit
  (`dmat.FLASH_POST_EXIT`). The period is that of the flash time; the first
  flash is always "first" (as `dmat.flash_after_exit`).
- M3: four flash kernels: M2 with the flashes after the exit split as those
  in the port: the first flash at or after the center exit of a trial
  (`dmat.FLASH_EXIT_FIRST`) | a later flash after it (`dmat.FLASH_EXIT_LATER`).

M4 to M6 add task event kernels (2026-12-02, asked by Alex Huk), each an
impulse with a finite causal kernel that is 0 after its window:

- M4: M2 and a port-entry kernel (`dmat.PORT_ENTRY`): one impulse at the
  center entry, 10 bases over 1.0 s (the fixation).
- M5: M4 and two choice kernels (`dmat.CHOICE_LEFT` | `dmat.CHOICE_RIGHT`):
  one impulse at the center exit, in the term of the side of the response,
  8 bases over 1.05 s (the exit to the response entry; shorter than
  that time in some GRB061 trials, see `dmat.CHOICE_WINDOW_S`).
- M6: M5 with the four flash kernels of M3.

M4 against M2 is the effect of the port-entry kernel, M5 against M4 that of
the choice kernels, and M6 against M5 that of the split of the flashes after
the exit, with the task kernels in the model.

M5_250, M5_350, M5_500 (2026-12-05, asked by Alex Huk): M5 with longer flash
kernels, 250, 350 and 500 ms (13, 18 and 26 raised cosines, the spacing of
about 19 ms of `flash_length_grid.py`). Question: the M5 kernels are still
below 0 at 150 ms, where they are cut. Does a longer kernel, with room for a
suppressive flank, give the smaller response to a flash after a short gap from
the flash before? M5_xxx against M5 is the effect of the kernel length.

M5_500_LOG12, M5_500_LOG16 (2026-12-05, asked by Alex Huk): M5_500 with 12 or
16 raised cosines that are even in log(t + 0.05 s) (`dmat.FLASH_LOG_STRETCH_S`),
not in t. The peaks are close together after the flash and wider later
(LOG12: 0, 12, 27, 46, 70, 99, 135 ... 500 ms; LOG16: 0, 9, 19, 31, 45, 61, 80,
103, 130 ... 500 ms). Alex Huk: a log basis assumes that the time scale
broadens over time; which spacing works better is an empirical question.
M5_500_LOGxx against M5_500 is the effect of the spacing at the same kernel
length.

M5_CHOICE_FLASH, M5_CHOICE_PRE (2026-12-10, asked by Anne Churchland): M5
with choice kernels that start at the beginning of the trial. Question: when
a signal that differs between left and right choices can start before the
center exit, is the flash kernel after the exit still larger than the flash
kernel in the port? Each against M5 is the effect of the start of the choice
kernels; all other terms are those of M5.

- M5_CHOICE_FLASH: the impulse of each choice kernel is at the first flash of
  the trial (`dmat.CHOICE_EVENT`), not at the center exit: 12 raised cosines,
  even in log(t + 0.2 s), over 1.75 s (peaks at 0, 0.05, 0.10, 0.17, 0.26,
  0.36, 0.49, 0.65, 0.85, 1.09, 1.39, 1.75 s). The window is the largest 95th
  percentile of the time from the first flash to the response entry over the
  sessions other than GRB061, rounded to 50 ms (GRB006 1.62, GRB064 1.76,
  GRB068 1.53 s; GRB061 2.26 s), the rule of `dmat.CHOICE_WINDOW_S`. The log
  spacing makes the last cosines wide, so that each has data in every session
  (6 of 135 trials of GRB068 last 1.6 s or more). No term of this model is
  locked to the center exit.
- M5_CHOICE_PRE: the impulse stays at the center exit and the kernel of M5
  after it is the same; 7 more raised cosines with even spacing (150 ms) are
  on the 0.9 s before the exit (`dmat.CHOICE_PRE_S`; largest 95th percentile
  of the time from the first flash to the exit over the sessions other than
  GRB061: GRB006 0.71, GRB064 0.90, GRB068 0.88 s; GRB061 0.97 s). In a trial
  with a shorter time, this part starts before the first flash.

The flash kernels of M0 to M6 have the basis of the flash kernel of the full
design (8 raised cosines over 150 ms). Unit selection, trial selection and exclusions, the
alignment to the first flash, the window, the constant-rate baseline, the
whole-trial split and folds, and the sampling unit (the unit) are those of
`fit.py`, which is the same for every design.

`MODELS` maps each model to the `dmat` attributes that make it, so that
`with dmat.switched(MODELS["M2"]): dmat.build_task_design(...)` builds that
design. For a whole run (the worker processes import `dmat` again), set the
model in the environment:

    THESIS_GLM_MODEL=M2 uv run glm prepare --subject GRB064 --session 20261008_143359
    THESIS_GLM_MODEL=M2 uv run glm fit --subject GRB064 --session 20261008_143359 --units all

The artifacts go to results/glm/models/<model>/<subject>_<session>/, with links
to the windows and the video features of results/glm/<subject>_<session>/.
This module imports nothing from `dmat`, because `dmat` reads it at import.
"""

from pathlib import Path

# The results of each model: OUT/<model>/<subject>_<session>/; its figures go
# to the same place under figures/ (`plotting.figure_path`).
OUT = Path("results/glm/models")

# Every switch of the full design is set here, so that a later change of a
# default in `dmat` does not add a term to a model.
_LEAN = {
    "VIDEO_COMPONENT_COUNTS": (),
    "FLASH_GAP_EDGES_S": (),
    "FLASH_JUST_BEFORE_TERM": False,
    "FLASH_AFTER_EXIT_TERM": False,
    "FLASH_RECOVERY_TERM": False,
    "FLASH_SIDE_TERM": False,
    "WITHDRAWAL_KERNEL": False,
    "HOLD_KERNEL": False,
    "FIXATION_COLUMN": False,
    "IN_PORT_COLUMN": False,
    "PREVIOUS_SIDE_COLUMN": False,
    "PREVIOUS_OUTCOME_COLUMN": False,
    "SESSION_DRIFT": False,
    "RESPONSE_PERIOD_TERM": False,
    "TURN_DIRECTION_TERM": False,
    "PORT_ENTRY_KERNEL": False,
    "CHOICE_KERNELS": False,
    "CHOICE_EVENT": "exit",
    "CHOICE_WINDOW_S": 1.05,
    "CHOICE_BASES": 8,
    "CHOICE_LOG_STRETCH_S": 0.025,
    "CHOICE_PRE_S": 0.0,
    "CHOICE_PRE_BASES": 0,
    "FLASH_WINDOW_S": 0.15,
    "FLASH_BASES": 8,
    "FLASH_LOG_STRETCH_S": None,
}
MODELS: dict[str, dict] = {
    "M0": {**_LEAN, "MODEL": "M0", "FLASH_CLASS_RULE": "gap"},
    "M1": {**_LEAN, "MODEL": "M1", "FLASH_CLASS_RULE": "first"},
    "M2": {**_LEAN, "MODEL": "M2", "FLASH_CLASS_RULE": "period"},
    "M3": {**_LEAN, "MODEL": "M3", "FLASH_CLASS_RULE": "period_first"},
}
MODELS["M4"] = {**MODELS["M2"], "MODEL": "M4", "PORT_ENTRY_KERNEL": True}
MODELS["M5"] = {**MODELS["M4"], "MODEL": "M5", "CHOICE_KERNELS": True}
MODELS["M6"] = {**MODELS["M5"], "MODEL": "M6", "FLASH_CLASS_RULE": "period_first"}
for _ms, _bases in ((250, 13), (350, 18), (500, 26)):
    MODELS[f"M5_{_ms}"] = {
        **MODELS["M5"],
        "MODEL": f"M5_{_ms}",
        "FLASH_WINDOW_S": _ms / 1000,
        "FLASH_BASES": _bases,
    }
for _bases in (12, 16):
    MODELS[f"M5_500_LOG{_bases}"] = {
        **MODELS["M5_500"],
        "MODEL": f"M5_500_LOG{_bases}",
        "FLASH_BASES": _bases,
        "FLASH_LOG_STRETCH_S": 0.05,
    }
MODELS["M5_CHOICE_FLASH"] = {
    **MODELS["M5"],
    "MODEL": "M5_CHOICE_FLASH",
    "CHOICE_EVENT": "first_flash",
    "CHOICE_WINDOW_S": 1.75,
    "CHOICE_BASES": 12,
    "CHOICE_LOG_STRETCH_S": 0.2,
}
MODELS["M5_CHOICE_PRE"] = {
    **MODELS["M5"],
    "MODEL": "M5_CHOICE_PRE",
    "CHOICE_PRE_S": 0.9,
    "CHOICE_PRE_BASES": 7,
}
