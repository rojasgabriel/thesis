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
