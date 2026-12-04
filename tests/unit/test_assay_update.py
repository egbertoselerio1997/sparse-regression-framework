"""Regression checks for delayed observations, missing assays and conditioning algebra."""

import unittest
import numpy as np

from ismailia_lagoon_dynamics.assay_update import (
    HydraulicAssayRegression,
    available_assays,
    condition,
    increment_covariance,
)


class AssayUpdateTest(unittest.TestCase):
    def setUp(self):
        self.dates = np.datetime64("2001-01-01") + np.array([0, 1, 2, 4, 6, 7, 9, 14])
        rng = np.random.default_rng(65)
        self.x = rng.normal(size=(8, 2, 4))
        self.base = np.exp(rng.normal(size=(8, 2, 2)))
        self.obs = self.base * np.exp(rng.normal(0, 0.25, self.base.shape))
        self.cov = np.array([[[2.0, -0.35], [-0.35, 1.0]], [[0.5, 0.7], [0.7, 2.0]]])
        self.delays = (6, 1)
        self.lookup = available_assays(self.dates, self.delays)

    def test_matches_explicit_gaussian_conditioning_with_gaps_and_missing_values(self):
        self.obs[[1, 4], 1, 1] = np.nan
        self.obs[:, 0, 0] = np.nan
        tau, c, m, h = 7, 0.65, 3, 0.1
        result = condition(self.base, self.obs, self.cov, self.lookup, tau, c, m, h)
        for t, today in enumerate(self.dates):
            for s, shape in enumerate(self.cov):
                sigma = c * shape + (1 - c) * np.diag(shape.diagonal())
                hist = []
                for j, delay in enumerate(self.delays):
                    indices = np.flatnonzero(
                        (today - self.dates >= np.timedelta64(delay, "D"))
                        & np.isfinite(self.obs[:, s, j])
                    )
                    hist.extend((j, i) for i in indices[-m:])
                if not hist:
                    np.testing.assert_array_equal(result[t, s], self.base[t, s])
                    continue
                j, i = np.array(hist).T
                age = (today - self.dates[i]).astype(int)
                G = sigma[j[:, None], j] * np.exp(-abs(age[:, None] - age) / tau)
                G += np.diag(h * sigma[j, j])
                k = sigma[:, j] * np.exp(-age / tau)
                e = np.log(self.obs[i, s, j] / self.base[i, s, j])
                expected = self.base[t, s] * np.exp(k @ np.linalg.solve(G, e))
                np.testing.assert_allclose(result[t, s], expected, rtol=1e-12)

    def test_predictions_do_not_use_unreleased_measurements(self):
        model = HydraulicAssayRegression.fit(
            self.dates, self.x, self.obs, alpha=0.08, tau=14, coupling=1, memory=3, noise=0.1
        )
        query = self.dates + np.timedelta64(30, "D")
        full = model.predict(query, self.x, self.obs)
        for t in range(len(query)):
            visible = self.obs[: t + 1].copy()
            for j, delay in enumerate(self.delays):
                pending = query[t] - query[: t + 1] < np.timedelta64(delay, "D")
                visible[pending, :, j] = np.nan
            current = model.predict(query[: t + 1], self.x[: t + 1], visible)[-1]
            np.testing.assert_allclose(current, full[t])
        np.testing.assert_array_equal(model.predict(query, self.x), model.baseline.predict(self.x))

    def test_diagonal_covariance_excludes_other_analyte(self):
        args = (self.cov, self.lookup, 14, 0.0, 2, 0.1)
        expected = condition(self.base, self.obs, *args)
        perturbed = self.obs.copy()
        perturbed[:, :, 1] *= 10
        actual = condition(self.base, perturbed, *args)
        np.testing.assert_allclose(actual[:, :, 0], expected[:, :, 0])
        self.assertGreater(np.abs(actual[:, :, 1] - expected[:, :, 1]).max(), 0.0)

    def test_covariance_uses_only_consecutive_days(self):
        daily = np.diff(self.dates).astype(int) == 1
        delta = np.diff(np.log(self.obs), axis=0)[daily]
        sigma = increment_covariance(self.dates, self.obs)
        for s in range(2):
            np.testing.assert_allclose(sigma[s], np.cov(delta[:, s].T) + np.eye(2) * 1e-8)
        sparse_dates = self.dates[::3]
        fallback = increment_covariance(sparse_dates, self.obs[::3])
        self.assertTrue(np.all(fallback[:, 0, 1] == 0))
        self.assertTrue(np.all(np.linalg.eigvalsh(fallback) > 0))

    def test_complete_history_and_zero_decay(self):
        off = condition(self.base, self.obs, self.cov, self.lookup, 0, 0)
        np.testing.assert_array_equal(off, self.base)
        with self.assertRaises(ValueError):
            available_assays(self.dates[::-1], self.delays)
        with self.assertRaises(ValueError):
            available_assays(self.dates, (0, 1))
