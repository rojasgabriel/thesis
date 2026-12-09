import numpy as np

from thesis.ephys.analyses import rate_tuning_step as tuning


def test_boundary_holdout_and_distinct_unit_tuning():
    rng = np.random.default_rng(14)
    rate = np.repeat([4, 6, 8, 10, 14, 16, 18, 20], 24)
    nuisance = rng.normal(size=(len(rate), 2))
    strength = (rate - 12) / 8
    # A linear unit and a category-step unit share the same nuisance dependence.
    firing = np.column_stack([4 + strength, 4 + 3 * (rate > 12)]) + nuisance[:, :1]
    basis, roughness = tuning.spline_terms(rate, 2)
    near = np.isin(rate, tuning.NEAR)
    errors, selected = tuning.holdout(
        rate, nuisance, firing, tuning.NEAR, basis, roughness
    )
    assert errors.shape == (near.sum(), 2, 3)
    assert errors[:, 0, 1].mean() < 1e-8
    assert selected[1] and errors[:, 1, 2].mean() < 0.2 * errors[:, 1, 1].mean()
    # Alter held-out firing; it enters only the scoring of these predictions.
    changed = firing.copy()
    changed[near] += 1
    up, selected_up = tuning.holdout(
        rate, nuisance, changed, tuning.NEAR, basis, roughness
    )
    changed[near] -= 2
    down, selected_down = tuning.holdout(
        rate, nuisance, changed, tuning.NEAR, basis, roughness
    )
    np.testing.assert_array_equal(selected, selected_up)
    np.testing.assert_array_equal(selected, selected_down)
    np.testing.assert_allclose(up + down - 2 * errors, 2, atol=1e-9)


def test_motion_excludes_incomplete_window(tmp_path):
    times = np.r_[np.arange(0, 1, 0.02), np.arange(1.6, 2, 0.02)]
    path = tmp_path / "frames.npz"
    np.savez(path, frame_times_s=times, total=np.ones_like(times))
    energy = tuning._motion(path, np.array([0.0, 1.0]))
    np.testing.assert_allclose(energy[0], 1)
    assert np.isnan(energy[1]).all()


def test_smooth_curve_generalizes_to_unseen_interior_rates():
    rate = np.repeat(np.r_[4:11:2, 14:21:2], 12)
    strength = (rate - 12) / 8
    response = (4 + 2 * strength**2)[:, None]
    nuisance = np.zeros((len(rate), 1))
    basis, roughness = tuning.spline_terms(rate, 2)
    loss, _ = tuning.holdout(rate, nuisance, response, tuning.NEAR, basis, roughness)
    assert loss[:, 0, 1].mean() < 0.04 * loss[:, 0, 0].mean()


def test_displayed_jump_and_held_out_observations():
    import pandas as pd

    rate = np.repeat([4, 6, 8, 10, 14, 16, 18, 20], 12)
    nuisance = np.random.default_rng(4).normal(size=(len(rate), 1))
    counts = np.column_stack([5 + rate / 8, 5 + 2 * (rate > 12)]) + nuisance
    units = pd.DataFrame({"probe_num": [0, 0], "unit_id": [7, 11]})
    basis, roughness = tuning.spline_terms(rate, 2)
    near = np.isin(rate, tuning.NEAR)

    def example(y):
        loss = tuning._validation_loss(rate, nuisance, y, near, basis, roughness)
        return tuning.tuning_example(rate, nuisance, y, units, loss)

    curve = example(counts)
    assert curve["unit"]["unit_id"] == 11
    np.testing.assert_allclose(curve["step_size"], 2, atol=1e-4)
    counts[near] += 3
    changed = example(counts)
    np.testing.assert_array_equal(
        curve["smooth_plus_step"], changed["smooth_plus_step"]
    )
    np.testing.assert_array_equal(curve["smooth"], changed["smooth"])
    for old, new in zip(curve["observed"], changed["observed"], strict=True):
        expected = 3 if old["rate_hz"] in tuning.NEAR else 0
        np.testing.assert_allclose(new["mean"] - old["mean"], expected, atol=1e-10)


def test_step_improvement_randomization_includes_ties_and_weights_rates_equally():
    from itertools import product

    rate = np.array([10, 10, 14, 14, 14])
    delta = np.array([2, 2, -1, -2, -2])
    errors = np.zeros((len(rate), 2, 3))
    errors[:, 0, 1] = 4 + delta
    errors[:, 0, 2] = 4
    flip, _ = tuning.step_improvement_tests(errors, rate)
    null = []
    for signs in product([-1, 1], repeat=len(rate)):
        signed = delta * signs
        null.append((signed[:2].mean() + signed[2:].mean()) / 2)
    np.testing.assert_allclose(flip, [np.mean(np.array(null) >= null[-1]), 1.0])
