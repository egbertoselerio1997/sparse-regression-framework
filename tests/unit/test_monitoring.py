"""Check the paper's running level, sharing constraints and date-of-issue predictions."""

import unittest
import numpy as np
from ismailia_lagoon_dynamics.returned_state import HydraulicMonitoringRegression, laboratory_state


class MonitoringTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(26)
        self.dates = np.datetime64("2001-01-01") + np.array(
            [0, 1, 2, 3, 6, 9, 10, 13, 20, 24, 30, 50]
        ).astype("timedelta64[D]")
        self.x = rng.normal(size=(len(self.dates), 3, 4))
        self.y = np.exp(0.2 * self.x[:, :, :2] + rng.normal(0, 0.3, (len(self.dates), 3, 2)))

    def test_weighted_sum_matches_direct_formula(self):
        y = self.y.copy()
        y[[1, 3, 4], 1, 0] = np.nan
        center = np.log(self.y).mean(0)
        scale = np.log(self.y).std(0)
        z = (np.log(y) - center) / scale
        level, delta = laboratory_state(self.dates, y, center, scale, 7.0, (6, 1))
        for i, day in enumerate(self.dates):
            age = (day - self.dates).astype(int)
            for j, delay in enumerate((6, 1)):
                keep = np.flatnonzero((age >= delay) & np.isfinite(y[:, 1, j]))
                if not len(keep):
                    self.assertEqual(level[i, 1, j], 0)
                    self.assertEqual(delta[i, 1, j], 0)
                    continue
                newest = age[keep[-1]]
                expected = np.average(z[keep, 1, j], weights=np.exp(-(age[keep] - newest) / 7.0))
                fresh = np.exp(-(newest - delay) / 7.0)
                self.assertAlmostEqual(level[i, 1, j], fresh * expected)
                self.assertAlmostEqual(delta[i, 1, j], fresh * (z[keep[-1], 1, j] - expected))

    def test_no_prediction_reads_pending_assays(self):
        dates = self.dates + np.timedelta64(100, "D")
        for pool in ("shared", "partial", "local"):
            eq = HydraulicMonitoringRegression.fit(
                self.dates, self.x, self.y, horizon=7, alpha=0.04, pooling=pool
            )
            if pool == "shared":
                np.testing.assert_array_equal(eq.coefficients[0][0], eq.coefficients[0][2])
            full = eq.predict(dates, self.x, self.y)
            for i, day in enumerate(dates):
                issued = self.y[: i + 1].copy()
                for j, delay in enumerate((6, 1)):
                    issued[(day - dates[: i + 1]).astype(int) < delay, :, j] = np.nan
                actual = eq.predict(dates[: i + 1], self.x[: i + 1], issued)[-1]
                np.testing.assert_allclose(actual, full[i])
            np.testing.assert_allclose(
                eq.predict(dates, self.x), eq.predict(dates, self.x, self.y, information="inlet")
            )

    def test_own_assay_mask(self):
        eq = HydraulicMonitoringRegression.fit(
            self.dates, self.x, self.y, horizon=2, alpha=0.01, pooling="local"
        )
        changed = self.y.copy()
        changed[:, :, 1] *= 3
        a = eq.predict(self.dates, self.x, self.y, information="own")
        b = eq.predict(self.dates, self.x, changed, information="own")
        np.testing.assert_array_equal(a[:, :, 0], b[:, :, 0])
        self.assertGreater(np.abs(a[:, :, 1] - b[:, :, 1]).max(), 0.0)
