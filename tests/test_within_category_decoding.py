import numpy as np

from thesis.ephys.analyses import within_category_decoding as decoding


def test_graded_weights_are_invariant_to_cell_offsets():
    rng = np.random.default_rng(180)
    cat = np.tile([0, 0, 1, 1], 20)
    choice = np.tile([-1, 1, -1, 1], 20)
    cells = decoding._cells(cat, choice)
    x = rng.normal(size=(80, 9))
    rate = 5 + 10 * cat + x[:, 0] + rng.normal(scale=0.4, size=80)
    axis = decoding._fit_axis(x, rate, cat, choice, seed=4)
    shifted = decoding._fit_axis(
        x + rng.normal(size=(4, 9))[cells],
        rate + np.array([9, 4, -2, 3])[cells],
        cat,
        choice,
        seed=4,
    )
    np.testing.assert_allclose(axis.weights, shifted.weights, atol=1e-10)
    s, residual = decoding._project(x, choice, axis)
    unit = axis.weights / np.linalg.norm(axis.weights)
    np.testing.assert_allclose(residual @ unit, 0, atol=1e-12)
    xm, _, sd, _ = axis
    reference = ((xm[:2] + xm[2:]) / 2)[(choice == 1).astype(int)]
    np.testing.assert_allclose(s * unit + residual, (x - reference) / sd, atol=1e-12)


def test_unique_category_dimension_improves_held_out_loss(monkeypatch):
    rng = np.random.default_rng(2026)
    cat = np.tile([0, 0, 1, 1], 40)
    choice = np.tile([-1, 1, -1, 1], 40)
    deviation = rng.uniform(-1.8, 1.8, len(cat))
    rate = np.where(cat == 1, 16, 8) + deviation
    # The graded feature encodes only the deviation; category and choice
    # each have their own signal. All three are present at test time.
    x = rng.normal(scale=0.3, size=(len(rate), 5))
    x[:, 0] += deviation
    x[:, 1] += 4 * cat
    x[:, 2] += 4 * choice
    monkeypatch.setattr(decoding, "CS", np.array([0.1, 1.0]))
    row = decoding.evaluate(x, rate, cat, choice, n_draws=1)["draws"][0]
    assert row["r2_within"] > 0.70
    assert row["auc_expanded"] > 0.95
    assert row["loss_gain"] > 0.30


def test_no_gain_when_there_is_no_remaining_dimension(monkeypatch):
    rng = np.random.default_rng(6)
    cat = np.tile([0, 0, 1, 1], 20)
    choice = np.tile([-1, 1, -1, 1], 20)
    rate = 8 + 8 * cat + rng.uniform(-2, 2, len(cat))
    x = (rate + rng.normal(size=len(cat)))[:, None]
    monkeypatch.setattr(decoding, "CS", np.array([0.1, 1.0]))
    res = decoding.evaluate(x, rate, cat, choice, n_draws=1)["draws"][0]
    np.testing.assert_allclose([res["loss_gain"], res["auc_gain"]], 0, atol=1e-7)


def test_trial_rate_is_excluded_from_its_crossfit_features():
    rng = np.random.default_rng(14)
    cat = np.tile([0, 0, 1, 1], 12)
    choice = np.tile([-1, 1, -1, 1], 12)
    x = rng.normal(size=(len(cat), 5))
    rate = 8 + 8 * cat + x[:, 0]
    before = decoding._crossfit_features(x, rate, cat, choice, seed=8)
    rate[0] += 2.0
    after = decoding._crossfit_features(x, rate, cat, choice, seed=8)
    np.testing.assert_allclose(after[0], before[0], atol=1e-12)
    assert not np.allclose(after[1:], before[1:])


def test_rate_curves_average_trials_before_rates():
    rate = np.array([4, 4, 4, 20])
    count = np.array([1, 4, 0, 2])
    probability_sum = np.array([[0.1, 0.2], [2.0, 2.4], [0.0, 0.0], [1.4, 1.6]])
    low, high = decoding._probability_by_rate(rate, probability_sum, count)
    assert (low["n_trials"], low["n_test_predictions"]) == (2, 5)
    np.testing.assert_allclose(
        [low["score"], low["expanded"], low["score_sem"]], [0.3, 0.4, 0.2]
    )
    assert high["score_sem"] is None
    np.testing.assert_allclose([high["score"], high["expanded"]], [0.7, 0.8])
