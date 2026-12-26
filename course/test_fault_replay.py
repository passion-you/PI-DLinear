"""Run from repository root with python -m unittest course.test_fault_replay -v."""

import unittest

import numpy as np

from course import fault_replay as fr


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.config = dict(committed=20000., cap=50000., ramp=20000., limits=[60., 60.])

    def test_sum_cancels_conductive_flux(self):
        w = np.random.default_rng(42).normal(size=(7, fr.SPAN + 1, 3))
        w[:, :, :2] += 42.
        w[:, :, 2] += 17500.
        delta = w[:, -1, :2] - w[:, 0, :2]
        external = ((w[:, 1:, :2] - fr.TA) / fr.R).sum(axis=2) - w[:, 1:, 2]
        target = (delta @ fr.C) / (fr.DT * fr.SPAN) + external.mean(axis=1)
        np.testing.assert_allclose(fr.features(w, "sum_difference")[:, 0], target, atol=1e-8)

    def test_causal_window_boundaries(self):
        x = np.arange(3 * 60, dtype=float).reshape(-1, 3)
        w = fr.windows(x[:32])
        self.assertEqual(w.shape, (32 - fr.SPAN, fr.SPAN + 1, 3))
        np.testing.assert_equal(w[-1], x[31 - fr.SPAN:32])
        before = fr.residuals(w).copy()
        x[32:] = np.nan
        np.testing.assert_equal(fr.residuals(w), before)

    def test_injection_never_changes_power_or_clean_arrays(self):
        x = np.zeros((2, fr.SPAN + 1, 3))
        x[:, :, 2] = 17000.
        corrupted, labels = fr.inject(x, fr.PROFILES["drift"], 1.5)
        np.testing.assert_equal(corrupted[:, :, 2], 17000.)
        np.testing.assert_equal(corrupted[:, 0, :2], 0.)
        np.testing.assert_equal(corrupted[np.arange(len(labels)), -1, labels - 1],
                                [-1.5, -1.5, 1.5, 1.5] * 2)
        np.testing.assert_equal(x[:, :, :2], 0.)

    def test_keep_ambiguity_and_fail_closed_when_missing(self):
        samples = np.full((2, fr.SPAN + 1, 3), 40.)
        samples[1, -1, :2] = np.nan
        fits = np.zeros(2), np.ones(2), 1e12
        mask, states = fr.hypotheses(samples, fits)
        np.testing.assert_equal(mask, [[True, True, True], [False, False, False]])
        self.assertEqual(len(states[0]), 1 + 2 * len(fr.BIAS_GRID) * len(fr.PROFILES))
        self.assertEqual(fr.constant_budget(states[1], **self.config), 0.)
        self.assertEqual(fr.constant_budget([[np.nan, 42.]], **self.config), 0.)
        self.assertEqual(fr.constant_budget([[61., 42.]], **self.config), 0.)

    def test_ramp_cap_and_zero_grant(self):
        for ramp, cap, expected in [(2000., 50000., 2000.), (5000., 23000., 3000.),
                                    (100., 20000., 0.), (2000., 19000., 0.)]:
            cfg = dict(self.config, ramp=ramp, cap=cap)
            self.assertEqual(fr.constant_budget([[38., 38.]], **cfg), expected)

    def test_intersection_matches_independent_bound_and_scalar_rollout(self):
        states = [[59., 59.], [60., 59.], [59., 60.]]
        extra = fr.constant_budget(states, **self.config)
        self.assertAlmostEqual(extra, min(fr.constant_budget([s], **self.config) for s in states))
        power = self.config["committed"] + extra
        self.assertTrue(0 < extra < self.config["ramp"])
        self.assertLessEqual(max(fr.rollout(s, power, 20).max() for s in states), 60. + 1e-8)
        self.assertGreater(max(fr.rollout(s, power + 1., 20).max() for s in states), 60.)

    def test_grid_exposes_model_misspecification(self):
        result = fr.synthetic_budget()
        self.assertEqual(result["in_set"]["shared"]["over_limit_cases"], 0)
        self.assertGreater(result["in_set"]["nominal"]["over_limit_cases"], 0)
        self.assertGreater(result["in_set"]["shared"]["mean_grant_w"], 0.)
        self.assertGreater(result["outside_set"]["shared"]["over_limit_cases"], 0)

    def test_replay_denominators_and_diagnostic_boundaries(self):
        report = fr.replay()
        self.assertEqual(report["test_anchors"], 42)
        self.assertEqual(report["both_temperatures_missing"]["zero_new_grants"], 42)
        for amplitude, scenarios in report["injected"].items():
            self.assertNotIn(float(amplitude), fr.BIAS_GRID)
            for result in scenarios.values():
                self.assertEqual(result["trials"], 168)
                self.assertLessEqual(result["correct_channel_unique"], result["correct_channel_retained"])
                self.assertLessEqual(result["correct_channel_unique"], result["alarms"]["sum_difference"])
                self.assertLessEqual(result["correct_channel_retained"] + result["no_feasible_hypothesis"], 168)


if __name__ == "__main__":
    unittest.main()
