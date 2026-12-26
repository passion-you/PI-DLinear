"""Checks for the forecast path, compared with the independent fixed-load case."""
import json
import unittest

import numpy as np

from course import forecast_budget as fb


class BudgetTests(unittest.TestCase):
    def test_constant_trace_recovers_fixed_load_controller(self):
        states = [[58., 58.], [59., 58.], [58., 59.]]
        ref = fb.fr.constant_budget(states, committed=20000, cap=50000, ramp=20000,
                                    limits=[60, 60])
        actual = fb.bound(states, np.full(20, 20000.), [60, 60], 50000, 20000)
        self.assertAlmostEqual(actual["grant_w"], ref, places=7)

    def test_margins_exclude_future_and_incomplete_blocks(self):
        pred = np.zeros((301, 20))
        obs = np.arange(600, dtype=float)
        self.assertIsNone(fb.past_margins(pred, obs, 338))
        p, t = fb.past_margins(pred, obs[:340], 339)
        np.testing.assert_array_equal(p, obs[320:340])
        pred[81:] = 1e9
        obs[340:] = -1e9
        p2, t2 = fb.past_margins(pred, obs, 339)
        np.testing.assert_array_equal(p, p2)
        np.testing.assert_array_equal(t, t2)

    def test_binding_step_and_monotonicity(self):
        power = np.array([12000., 13500., 12400.])
        limits = [70., 70.]
        state = [[40., 40.]]
        m = (np.array([0., 500., 0.]), np.zeros((3, 2)))
        result = fb.bound(state, power, limits, 16000., margins=m)
        self.assertEqual((result["grant_w"], result["step"], result["binding"]), (2000., 2, "power"))
        self.assertLessEqual(result["grant_w"], fb.bound(state, power, limits, 16000.)["grant_w"])
        self.assertEqual(fb.bound([], power, limits, 16000.)["grant_w"], 0.)
        self.assertFalse(fb.bound(state, power, limits, 13000.)["feasible"])

    def test_forecast_replay_and_denominators(self):
        results = fb.replay()
        self.assertEqual(results["injected_after_warmup"]["trials"], 648)
        for case in results["cases"].values():
            self.assertEqual(case["trials"], len(case["protected_trace"]))
            self.assertEqual(case["baseline_infeasible"], 0)
            self.assertEqual(case["freeze"]["over_budget"], 0)
            self.assertLessEqual(case["protected"]["mean_grant_w"], case["shared"]["mean_grant_w"])
        json.dumps(results, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
