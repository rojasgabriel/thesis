"""Four lean designs of the V1 GLM, from the simplest up.

Question: how much of the V1 spiking does the flash response alone predict,
and does the response to a flash depend on its place in the trial (the first
flash, a later flash in the port, the first flash after the center exit, a
later flash after it)? The rule of
this rebuild (2026-11-30): no interaction terms, no long task regressors, and
each flash in exactly one flash term.

Comparison: four models, each with an intercept, the flash kernels and the
strictly past spike history of the unit, and no motion energy, no session
drift and no task terms:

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

The kernels have the basis of the flash kernel of the full design (8 raised
cosines over 150 ms). Unit selection, trial selection and exclusions, the
alignment to the first flash, the window, the constant-rate baseline, the
whole-trial split and folds, and the sampling unit (the unit) are those of
`fit.py`, which is the same for every design.

`MODELS` maps each model to the `dmat` attributes that make it, so that
`with dmat.switched(MODELS["M2"]): dmat.build_task_design(...)` builds that
design. For a whole run (the worker processes import `dmat` again), set the
model in the environment:

    THESIS_GLM_MODEL=M2 uv run glm prepare --subject GRB064 --session 20261008_143359
    THESIS_GLM_MODEL=M2 uv run glm fit --subject GRB064 --session 20261008_143359 --units all

The artifacts go to results/glm_lean/<model>/<subject>_<session>/, with links
to the windows and the video features of results/glm/<subject>_<session>/.
This module imports nothing from `dmat`, because `dmat` reads it at import.
"""

# Every switch of the full design is set here, so that a later change of a
# default in `dmat` does not add a term to a lean model.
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
}
MODELS: dict[str, dict] = {
    "M0": {**_LEAN, "MODEL": "M0", "FLASH_CLASS_RULE": "gap"},
    "M1": {**_LEAN, "MODEL": "M1", "FLASH_CLASS_RULE": "first"},
    "M2": {**_LEAN, "MODEL": "M2", "FLASH_CLASS_RULE": "period"},
    "M3": {**_LEAN, "MODEL": "M3", "FLASH_CLASS_RULE": "period_first"},
}
