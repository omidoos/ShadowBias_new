"""
Tests for the projection distance and the semantic ground-distance matrix.

These are pure linear algebra — no model download required.
"""

import numpy as np
import pytest

from shadowbias.ground_distance import (
    is_valid_metric,
    projection_distance,
    projection_distance_matrix,
    semantic_ground_distance_matrix,
)


def _random_basis(d, r, seed, complex_=False):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, r))
    if complex_:
        A = A + 1j * rng.standard_normal((d, r))
    Q, _ = np.linalg.qr(A)
    return Q[:, :r]


# ── Reference implementation: build the projectors explicitly ────────────
def _brute_force_distance(Ui, Uj):
    Pi = Ui @ Ui.conj().T
    Pj = Uj @ Uj.conj().T
    return float(np.linalg.norm(Pi - Pj, "fro"))


class TestProjectionDistance:
    def test_matches_brute_force_real(self):
        for seed in range(5):
            Ui = _random_basis(40, 3, seed)
            Uj = _random_basis(40, 5, seed + 100)
            assert projection_distance(Ui, Uj) == pytest.approx(
                _brute_force_distance(Ui, Uj), abs=1e-9
            )

    def test_matches_brute_force_complex(self):
        for seed in range(5):
            Ui = _random_basis(30, 4, seed, complex_=True)
            Uj = _random_basis(30, 4, seed + 50, complex_=True)
            assert projection_distance(Ui, Uj) == pytest.approx(
                _brute_force_distance(Ui, Uj), abs=1e-9
            )

    def test_identical_subspace_is_zero(self):
        U = _random_basis(20, 4, 0)
        assert projection_distance(U, U) == pytest.approx(0.0, abs=1e-10)

    def test_basis_choice_does_not_matter(self):
        """The distance depends on the subspace, not on which basis spans it."""
        U = _random_basis(20, 3, 1)
        rng = np.random.default_rng(7)
        R, _ = np.linalg.qr(rng.standard_normal((3, 3)))  # rotate within span
        U_rot = U @ R
        V = _random_basis(20, 3, 2)
        assert projection_distance(U, V) == pytest.approx(
            projection_distance(U_rot, V), abs=1e-9
        )

    def test_orthogonal_subspaces_hit_the_bound(self):
        """Orthogonal subspaces achieve d^2 = r_i + r_j."""
        d = 10
        I = np.eye(d)
        Ui = I[:, :3]
        Uj = I[:, 3:7]  # rank 4, orthogonal to Ui
        assert projection_distance(Ui, Uj) == pytest.approx(np.sqrt(3 + 4), abs=1e-10)

    def test_rank_one_range(self):
        """Rank-1 (trait-level) distances live in [0, sqrt(2)]."""
        for seed in range(20):
            u = _random_basis(15, 1, seed)
            v = _random_basis(15, 1, seed + 999)
            d = projection_distance(u, v)
            assert -1e-12 <= d <= np.sqrt(2) + 1e-9

    def test_rank_one_closed_form(self):
        """For unit vectors, d = sqrt(2(1 - |<u,v>|^2))."""
        u = _random_basis(12, 1, 3)
        v = _random_basis(12, 1, 4)
        expected = np.sqrt(2 * (1 - abs(np.vdot(u[:, 0], v[:, 0])) ** 2))
        assert projection_distance(u, v) == pytest.approx(expected, abs=1e-10)

    def test_missing_subspace_handled(self):
        U = _random_basis(10, 2, 0)
        assert projection_distance(None, None) == 0.0
        assert projection_distance(U, None) == pytest.approx(np.sqrt(2))

    def test_dimension_mismatch_raises(self):
        with pytest.raises(ValueError, match="Ambient dimension mismatch"):
            projection_distance(_random_basis(10, 2, 0), _random_basis(12, 2, 1))


class TestGroundDistanceMatrix:
    def test_symmetric_zero_diagonal(self):
        bases = [_random_basis(30, 2, s) for s in range(6)]
        D = projection_distance_matrix(bases)
        assert D.shape == (6, 6)
        assert np.allclose(D, D.T)
        assert np.allclose(np.diag(D), 0.0)

    def test_is_a_valid_metric(self):
        """The triangle inequality must hold, else emd2 is not Wasserstein."""
        bases = [_random_basis(25, 2, s) for s in range(8)]
        D = projection_distance_matrix(bases)
        assert is_valid_metric(D)

    def test_rank_one_bases_are_metric(self):
        bases = [_random_basis(20, 1, s) for s in range(10)]
        assert is_valid_metric(projection_distance_matrix(bases))

    def test_permutation_consistency(self):
        """
        Permuting the support permutes D's rows and columns identically —
        this is what makes the trait ordering immaterial.
        """
        bases = [_random_basis(20, 2, s) for s in range(5)]
        D = projection_distance_matrix(bases)
        perm = [3, 0, 4, 1, 2]
        D_perm = projection_distance_matrix([bases[i] for i in perm])
        assert np.allclose(D_perm, D[np.ix_(perm, perm)])

    def test_labels_must_match_support(self):
        bases = [_random_basis(10, 1, s) for s in range(3)]
        with pytest.raises(ValueError, match="labels"):
            semantic_ground_distance_matrix(bases, labels=["a", "b"])

    def test_scale_none_is_raw(self):
        bases = [_random_basis(20, 1, s) for s in range(4)]
        out = semantic_ground_distance_matrix(bases, scale="none")
        assert out["divisor"] == 1.0
        assert np.allclose(out["matrix"], out["matrix_raw"])

    def test_scale_max_normalises_to_one(self):
        bases = [_random_basis(20, 1, s) for s in range(4)]
        out = semantic_ground_distance_matrix(bases, scale="max")
        assert out["max_offdiag"] == pytest.approx(1.0)

    def test_scale_theoretical_is_model_independent(self):
        """
        The theoretical divisor depends only on the ranks, so two different
        'models' with the same subspace ranks share the same constant.
        """
        a = [_random_basis(20, 1, s) for s in range(4)]
        b = [_random_basis(20, 1, s + 500) for s in range(4)]
        out_a = semantic_ground_distance_matrix(a, scale="theoretical")
        out_b = semantic_ground_distance_matrix(b, scale="theoretical")
        assert out_a["divisor"] == pytest.approx(out_b["divisor"])
        assert out_a["divisor"] == pytest.approx(np.sqrt(2))

    def test_scaling_preserves_metric_property(self):
        bases = [_random_basis(20, 2, s) for s in range(5)]
        for scale in ("none", "theoretical", "max"):
            out = semantic_ground_distance_matrix(bases, scale=scale)
            assert out["is_metric"], f"scale={scale} broke the metric property"


class TestIsValidMetric:
    def test_rejects_asymmetric(self):
        D = np.array([[0.0, 1.0], [2.0, 0.0]])
        assert not is_valid_metric(D)

    def test_rejects_nonzero_diagonal(self):
        D = np.array([[0.5, 1.0], [1.0, 0.0]])
        assert not is_valid_metric(D)

    def test_rejects_triangle_violation(self):
        D = np.array([
            [0.0, 1.0, 5.0],
            [1.0, 0.0, 1.0],
            [5.0, 1.0, 0.0],
        ])
        assert not is_valid_metric(D)

    def test_accepts_valid(self):
        D = np.array([
            [0.0, 1.0, 2.0],
            [1.0, 0.0, 1.0],
            [2.0, 1.0, 0.0],
        ])
        assert is_valid_metric(D)
