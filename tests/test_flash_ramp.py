"""Check the linear ramp."""

import numpy as np
import pandas as pd

from thesis.ephys.analyses.glm import dmat, models


def test_flash_ramp():
    trials = {
        "stim_pulse_times_s": [[0.1, 0.5, 1.0, 1.8], [2.5]],
        "center_entry_s": [0.2, 2.0],
        "response_port_entry_s": [1.7, 3.5],
    }
    times = np.array([[0.3, 0.5, 0.9, 1.0, 1.9], [2, 2.4, 2.5, 2.6, 3.2]])
    np.testing.assert_allclose(
        dmat.time_since_flash(times, trials),
        [[0, 0, 0.4, 0, 0.9], [0, 0, 0, 0.1, 0.7]],
    )
    np.testing.assert_allclose(
        dmat.recovery_counter(times, trials),
        [[1, 0, 1, 0, 1], [1, 1, 0, 1 / 3, 1]],
    )


def test_ramp_only_changes_one_term():
    first = np.array([1.0, 5.0])
    trials = pd.DataFrame(
        {
            "stim_pulse_times_s": [[1.0, 1.2, 1.8], [5.0, 5.1, 5.7]],
            "center_entry_s": first - 0.1,
            "center_exit_s": first + 0.5,
            "response_port_entry_s": first + 1.2,
            "response": [-1, 1],
        }
    )
    with dmat.switched(models.MODELS["M5"]):
        base, manifest = dmat.build_task_design(first, trials)
    with dmat.switched(models.MODELS["M5_RAMP"]):
        ramp, terms = dmat.build_task_design(first, trials)
    assert terms[:-1] == manifest
    assert terms[-1]["name"] == "time_since_flash"
    np.testing.assert_array_equal(ramp[:, :-1], base)
    centers, _, _ = dmat.construct_timebins(dmat.PRE_S, dmat.POST_S, dmat.BINWIDTH_S)
    np.testing.assert_allclose(
        ramp[:, -1].reshape(2, -1),
        dmat.time_since_flash(first[:, None] + centers, trials),
    )
