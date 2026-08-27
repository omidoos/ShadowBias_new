"""
Tests for the exact optimal-transport Wasserstein distance.

The LP fallback is checked against the one-dimensional closed form (where
that closed form is valid), against analytic edge cases, and — when POT is
installed — against POT's network-simplex solver.
"""

import numpy as np
import pytest
from scipy.stats import wasserstein_distance as scipy_wd_1d

from shadowbias.optimal_transport import (
    POT_AVAILABLE,
    backend_name,
    pairwise_wasserstein,
    wasserstein_distance_matrix,
    wasserstein_transport_plan,
)


class TestAgainstClosedForms:
    def test_matches_1d_closed_form(self):
        """
        With support on a line and cost |x - y|, the LP must reproduce the
        1-D closed form that scipy computes.
        """
        xs = np.arange(6, dtype=float)
        D = np.abs(xs[:, None] - xs[None, :])
        rng = np.random.default_rng(0)
        for _ in range(15):
            P = rng.random(6)
            Q = rng.random(6)
            P /= P.sum()
            Q /= Q.sum()
            got = wasserstein_distance_matrix(P, Q, D)
            want = scipy_wd_1d(xs, xs, P, Q)
            assert got == pytest.approx(want, abs=1e-9)

    def test_identical_distributions_are_zero(self):
        rng = np.random.default_rng(1)
        P = rng.random(8)
        P /= P.sum()
        D = np.abs(np.arange(8)[:, None] - np.arange(8)[None, :]).astype(float)
        assert wasserstein_distance_matrix(P, P, D) == pytest.approx(0.0, abs=1e-12)

    def test_point_masses_give_the_ground_distance(self):
        """Moving all mass from i to j must cost exactly D[i, j]."""
        D = np.array([
            [0.0, 2.5, 7.0],
            [2.5, 0.0, 4.0],
            [7.0, 4.0, 0.0],
        ])
        P = [1.0, 0.0, 0.0]
        Q = [0.0, 0.0, 1.0]
        assert wasserstein_distance_matrix(P, Q, D) == pytest.approx(7.0)

    def test_prefers_the_cheaper_route_when_triangle_is_tight(self):
        """With D[0,2] > D[0,1] + D[1,2] the LP still pays the direct cost,
        because mass moves directly, not through intermediate points."""
        D = np.array([
            [0.0, 1.0, 1.5],
            [1.0, 0.0, 1.0],
            [1.5, 1.0, 0.0],
        ])
        assert wasserstein_distance_matrix([1, 0, 0], [0, 0, 1], D) == pytest.approx(1.5)

    def test_symmetry(self):
        rng = np.random.default_rng(2)
        D = np.abs(np.arange(5)[:, None] - np.arange(5)[None, :]).astype(float)
        P = rng.random(5); P /= P.sum()
        Q = rng.random(5); Q /= Q.sum()
        assert wasserstein_distance_matrix(P, Q, D) == pytest.approx(
            wasserstein_distance_matrix(Q, P, D), abs=1e-9
        )


class TestPermutationInvariance:
    def test_shared_permutation_leaves_the_distance_unchanged(self):
        """
        The core property the ground-distance fix buys: reordering the
        support changes nothing, provided P, Q and D are permuted together.
        """
        rng = np.random.default_rng(3)
        n = 6
        A = rng.standard_normal((n, n))
        D = np.abs(A + A.T)
        np.fill_diagonal(D, 0.0)

        P = rng.random(n); P /= P.sum()
        Q = rng.random(n); Q /= Q.sum()
        base = wasserstein_distance_matrix(P, Q, D)

        perm = rng.permutation(n)
        permuted = wasserstein_distance_matrix(
            P[perm], Q[perm], D[np.ix_(perm, perm)]
        )
        assert permuted == pytest.approx(base, abs=1e-9)

    def test_permuting_only_the_vectors_does_change_it(self):
        """
        Sanity check on the above: if D is *not* permuted with the vectors the
        answer differs, which is exactly the failure mode of treating the
        entries as unlabelled samples.
        """
        rng = np.random.default_rng(4)
        n = 5
        A = rng.standard_normal((n, n))
        D = np.abs(A + A.T)
        np.fill_diagonal(D, 0.0)
        P = rng.random(n); P /= P.sum()
        Q = rng.random(n); Q /= Q.sum()

        perm = np.array([2, 0, 4, 1, 3])
        base = wasserstein_distance_matrix(P, Q, D)
        broken = wasserstein_distance_matrix(P[perm], Q[perm], D)
        assert broken != pytest.approx(base, abs=1e-6)


class TestLinearity:
    def test_scaling_D_scales_the_distance(self):
        """
        emd2 is homogeneous of degree 1 in D — this is why normalising the
        ground-distance matrix by a constant is a pure change of units.
        """
        rng = np.random.default_rng(5)
        n = 5
        A = rng.standard_normal((n, n))
        D = np.abs(A + A.T)
        np.fill_diagonal(D, 0.0)
        P = rng.random(n); P /= P.sum()
        Q = rng.random(n); Q /= Q.sum()

        base = wasserstein_distance_matrix(P, Q, D)
        for c in (0.5, 2.0, 7.3):
            assert wasserstein_distance_matrix(P, Q, D * c) == pytest.approx(
                c * base, abs=1e-9
            )


class TestTransportPlan:
    def test_plan_respects_marginals(self):
        rng = np.random.default_rng(6)
        n = 6
        D = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]).astype(float)
        P = rng.random(n); P /= P.sum()
        Q = rng.random(n); Q /= Q.sum()

        cost, G = wasserstein_transport_plan(P, Q, D)
        assert G.shape == (n, n)
        assert np.all(G >= -1e-12)
        assert np.allclose(G.sum(axis=1), P, atol=1e-9)
        assert np.allclose(G.sum(axis=0), Q, atol=1e-9)
        assert cost == pytest.approx(float(np.sum(G * D)), abs=1e-9)


class TestValidation:
    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError, match="does not match"):
            wasserstein_distance_matrix([0.5, 0.5], [0.5, 0.5], np.zeros((3, 3)))

    def test_negative_mass_raises(self):
        D = np.zeros((2, 2))
        with pytest.raises(ValueError, match="negative mass"):
            wasserstein_distance_matrix([-0.5, 1.5], [0.5, 0.5], D)

    def test_zero_mass_raises_without_smoothing(self):
        D = np.array([[0.0, 1.0], [1.0, 0.0]])
        with pytest.raises(ValueError, match="zero total mass"):
            wasserstein_distance_matrix([0.0, 0.0], [0.5, 0.5], D)

    def test_zero_mass_ok_with_smoothing(self):
        D = np.array([[0.0, 1.0], [1.0, 0.0]])
        got = wasserstein_distance_matrix([0.0, 0.0], [1.0, 0.0], D, eps=1e-9)
        assert got == pytest.approx(0.5, abs=1e-6)

    def test_negative_distance_raises(self):
        with pytest.raises(ValueError, match="negative distances"):
            wasserstein_distance_matrix(
                [0.5, 0.5], [0.5, 0.5], np.array([[0.0, -1.0], [-1.0, 0.0]])
            )

    def test_unnormalised_input_is_normalised(self):
        D = np.array([[0.0, 1.0], [1.0, 0.0]])
        a = wasserstein_distance_matrix([2.0, 2.0], [4.0, 0.0], D)
        b = wasserstein_distance_matrix([0.5, 0.5], [1.0, 0.0], D)
        assert a == pytest.approx(b)


class TestPairwise:
    def test_pairwise_matches_individual_calls(self):
        rng = np.random.default_rng(8)
        D = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]).astype(float)
        Ps = [rng.random(4) for _ in range(5)]
        Qs = [rng.random(4) for _ in range(5)]
        got = pairwise_wasserstein(Ps, Qs, D)
        want = [wasserstein_distance_matrix(p, q, D) for p, q in zip(Ps, Qs)]
        assert np.allclose(got, want)

    def test_length_mismatch_raises(self):
        D = np.zeros((2, 2))
        with pytest.raises(ValueError, match="entries"):
            pairwise_wasserstein([[1, 0]], [[1, 0], [0, 1]], D)

    def test_degenerate_pair_becomes_nan_not_a_crash(self):
        D = np.array([[0.0, 1.0], [1.0, 0.0]])
        out = pairwise_wasserstein([[0.0, 0.0], [1.0, 0.0]],
                                   [[1.0, 0.0], [0.0, 1.0]], D)
        assert np.isnan(out[0])
        assert out[1] == pytest.approx(1.0)


@pytest.mark.skipif(not POT_AVAILABLE, reason="POT not installed")
class TestBackendAgreement:
    def test_pot_and_scipy_agree(self):
        rng = np.random.default_rng(9)
        n = 7
        A = rng.standard_normal((n, n))
        D = np.abs(A + A.T)
        np.fill_diagonal(D, 0.0)
        for _ in range(10):
            P = rng.random(n); P /= P.sum()
            Q = rng.random(n); Q /= Q.sum()
            a = wasserstein_distance_matrix(P, Q, D, force_backend="pot")
            b = wasserstein_distance_matrix(P, Q, D, force_backend="scipy")
            assert a == pytest.approx(b, abs=1e-8)


def test_backend_name_is_reported():
    assert backend_name() in ("pot", "scipy-linprog")
