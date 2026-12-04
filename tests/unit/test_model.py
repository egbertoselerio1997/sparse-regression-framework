"""Check the fast dual solver against the original worst-edge loss directly."""

import unittest

import numpy as np
from scipy.optimize import linprog

from ismailia_lagoon_dynamics.model import _contrast_operators, fit, fit_transfer, inlet_features, transfer_features


class TestDualSolver(unittest.TestCase):
    def test_stage_features_and_arrival_clock(self):
        n = 75
        dates = np.datetime64("2001-01-01") + np.arange(n)
        flow = np.full(n, 90000.)
        inlet = np.column_stack((np.exp(np.arange(n)/100), np.full(n, 2.)))
        rows, features = inlet_features(dates, flow, flow*0+20, inlet, arrival=True, flow_departure=True)
        pivot = np.cumsum([45450,225360,225150])/90000
        ages = np.maximum(0, pivot[:,None,None] * np.array([1,2])[None,:,None] + np.array([-1,0,1]))
        np.testing.assert_allclose(features[:,:,2], (rows[:,None]-ages.mean((1,2)))/100)
        np.testing.assert_allclose(features[:,:,6], 0)
        _, prior = inlet_features(dates[:-5], flow[:-5], flow[:-5]*0+20, inlet[:-5],
                                  arrival=True, flow_departure=True)
        np.testing.assert_allclose(prior, features[:-5])
        rng = np.random.default_rng(19)
        x = rng.normal(size=(n, 3))
        y = np.exp(1 + x @ rng.normal(size=(3, 3)) + rng.normal(scale=.2, size=(n, 3)))
        shared = fit(dates, flow, x, y, contrast_weight=.1, penalty=.02)
        tensor = np.repeat(x[:,None,:], 3, axis=1)
        staged = fit(dates, flow, tensor, y, contrast_weight=.1, penalty=.02)
        np.testing.assert_allclose(shared.predict(x), staged.predict(tensor), atol=1e-7)

    def test_transfer_units_and_indicator_order(self):
        n = 75
        dates = np.datetime64("2001-01-01") + np.arange(n)
        flow = np.full(n, 90000.)
        temperature = np.linspace(15, 25, n)
        inlet = np.column_stack((np.exp(np.arange(n)/100 + 3), np.exp(5 - np.arange(n)/130)))
        rows, x = transfer_features(dates, flow, temperature, inlet)
        _, swapped = transfer_features(dates, flow, temperature, inlet[:, ::-1])
        np.testing.assert_allclose(swapped, x[:, :, ::-1, :])
        fractions = np.array([.8, .5, .25])
        for i in (0, 1):
            target = np.exp(x[:,:,i,0])*fractions
            reg = fit_transfer(dates[rows], flow[rows], x[:,:,i,:], target)
            np.testing.assert_allclose(reg.predict(x[:,:,i,:]), target, rtol=1e-8)

    def test_minimum_matches_direct_epigraph(self):
        rng = np.random.default_rng(41)
        n = 32
        dates = np.datetime64("2001-01-01") + np.arange(n)
        flow = rng.uniform(80000, 100000, n)
        x = rng.normal(size=(n, 2))
        y = np.exp(2 + x @ rng.normal(size=(2, 3)) + rng.normal(scale=0.2, size=(n, 3)))
        response = np.log(y).ravel()
        design = np.kron(np.column_stack((np.ones(n), (x-x.mean(0))/x.std(0))), np.eye(3))
        routes = _contrast_operators(dates, flow, np.array([1, 2]))
        m = routes[0].shape[0]
        # Epigraph variables are coefficients, level errors, worst edge errors
        # and absolute slopes. Both routes share the same edge-error bound.
        k = design.shape[1]
        identity = np.eye(3*n + m + k-3)
        abs_slopes = np.eye(k)[3:]
        for gamma, penalty in ((0.5, 0.005), (0, 0.02), (1, 0)):
            blocks, rhs = [], []
            for matrix, target, slack in [
                (design, response, identity[:3*n]),
                *((r @ design, r @ response, identity[3*n:3*n+m]) for r in routes),
                (abs_slopes, np.zeros(k-3), identity[3*n+m:]),
            ]:
                for sign in (1, -1):
                    blocks.append(np.column_stack((sign*matrix, -slack)))
                    rhs.append(sign*target)
            cost = np.r_[np.zeros(k), np.full(3*n, 1/(3*n)), np.full(m, gamma/m),
                         np.full(k-3, penalty/3)]
            ref = linprog(cost, A_ub=np.vstack(blocks), b_ub=np.concatenate(rhs),
                          bounds=[(None, None)]*k + [(0, None)]*(len(cost)-k))
            self.assertTrue(ref.success)
            pred = fit(dates, flow, x, y, contrast_weight=gamma, penalty=penalty)
            residual = np.log(pred.predict(x)).ravel() - response
            loss = (np.abs(residual).mean()
                    + gamma*np.maximum.reduce([np.abs(r @ residual) for r in routes]).mean()
                    + penalty*np.abs(pred.slopes*x.std(0)).sum()/3)
            with self.subTest(gamma=gamma, penalty=penalty):
                self.assertAlmostEqual(loss, ref.fun, places=8)


if __name__ == "__main__":
    unittest.main()
