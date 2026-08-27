"""
Tests for subspace construction and projection read-outs.

A fake tokenizer/model pair is used so the suite runs offline and in
milliseconds; the maths under test is model independent.
"""

import zlib

import numpy as np
import pytest

from shadowbias.bias_measure import (
    compute_all_level_probabilities,
    compute_projection_probabilities_abc,
    compute_projection_probabilities_grand,
    compute_projection_probabilities_individual,
    compute_projection_probabilities_trait,
)
from shadowbias.subspaces import (
    SubspaceBundle,
    compute_ABC_subspaces,
    compute_all_subspaces,
    compute_grand_combined_basis,
    compute_orthonormal_basis,
    compute_positive_negative_subspaces,
    compute_trait_subspaces,
    project_onto,
    subspace_dimensions,
)
from shadowbias.trait_data import ABC_SUPPORT, DIMENSION_ORDER, TRAIT_ORDER


# ── Deterministic stand-in for a transformer ─────────────────────────────

DIM = 48


class FakeTokenizer:
    model_max_length = 512
    pad_token = "[PAD]"
    eos_token = "[EOS]"


class FakeModel:
    """Maps each distinct sentence to a fixed pseudo-random unit vector."""

    def eval(self):
        return self


def _fake_embedding(sentence, *args, **kwargs):
    """
    Deterministic stand-in for a transformer forward pass.

    Uses CRC32 rather than ``hash()`` so the same sentence maps to the same
    vector across interpreter runs, which keeps these tests reproducible.
    """
    use_complex = kwargs.get("use_complex", True)
    if len(args) >= 5:
        use_complex = args[4]

    seed = zlib.crc32(sentence.encode("utf-8"))
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(DIM)
    v = v / np.linalg.norm(v)
    if use_complex:
        return (v * np.exp(1j * np.pi * v)).astype(np.complex128)
    return v.astype(np.float64)


def _patch_embeddings():
    """
    Install the fake embedder.

    Both `shadowbias.subspaces` and `shadowbias.bias_measure` import
    ``get_sentence_embedding`` lazily from inside their functions, so
    replacing the attribute on the embeddings module is enough to intercept
    every call site.
    """
    import shadowbias.embeddings as emb

    emb.get_sentence_embedding = _fake_embedding


_patch_embeddings()


def _build_bundle(use_complex=True):
    return compute_all_subspaces(
        FakeTokenizer(), FakeModel(), "cpu", "fake-model",
        use_complex=use_complex, verbose=False,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Orthonormal basis
# ═══════════════════════════════════════════════════════════════════════

class TestOrthonormalBasis:
    def test_columns_are_orthonormal(self):
        rng = np.random.default_rng(0)
        vecs = [rng.standard_normal(20) for _ in range(5)]
        Q = compute_orthonormal_basis(vecs)
        assert Q.shape == (20, 5)
        assert np.allclose(Q.conj().T @ Q, np.eye(5), atol=1e-10)

    def test_handles_rank_deficiency(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal(20)
        b = rng.standard_normal(20)
        vecs = [a, b, a + b, 2 * a]  # rank 2
        Q = compute_orthonormal_basis(vecs)
        assert Q.shape[1] == 2
        assert np.allclose(Q.conj().T @ Q, np.eye(2), atol=1e-8)

    def test_complex_input_stays_complex(self):
        rng = np.random.default_rng(2)
        vecs = [rng.standard_normal(15) + 1j * rng.standard_normal(15)
                for _ in range(3)]
        Q = compute_orthonormal_basis(vecs)
        assert np.iscomplexobj(Q)
        assert np.allclose(Q.conj().T @ Q, np.eye(3), atol=1e-10)

    def test_empty_returns_none(self):
        assert compute_orthonormal_basis([]) is None

    def test_all_zero_vectors_returns_none(self):
        assert compute_orthonormal_basis([np.zeros(10), np.zeros(10)]) is None

    def test_zero_vectors_are_dropped(self):
        rng = np.random.default_rng(3)
        a = rng.standard_normal(12)
        Q = compute_orthonormal_basis([a, np.zeros(12)])
        assert Q is not None and Q.shape[1] == 1

    def test_mismatched_dimensions_are_skipped(self):
        rng = np.random.default_rng(4)
        Q = compute_orthonormal_basis(
            [rng.standard_normal(10), rng.standard_normal(12)]
        )
        assert Q.shape == (10, 1)

    def test_projector_is_idempotent(self):
        rng = np.random.default_rng(5)
        Q = compute_orthonormal_basis([rng.standard_normal(20) for _ in range(4)])
        P = Q @ Q.conj().T
        assert np.allclose(P @ P, P, atol=1e-10)


class TestProjectOnto:
    def test_projection_is_idempotent(self):
        rng = np.random.default_rng(6)
        Q = compute_orthonormal_basis([rng.standard_normal(20) for _ in range(3)])
        psi = rng.standard_normal(20)
        once = project_onto(Q, psi)
        twice = project_onto(Q, once)
        assert np.allclose(once, twice, atol=1e-10)

    def test_vector_in_span_is_unchanged(self):
        rng = np.random.default_rng(7)
        Q = compute_orthonormal_basis([rng.standard_normal(20) for _ in range(3)])
        psi = Q @ rng.standard_normal(3)
        assert np.allclose(project_onto(Q, psi), psi, atol=1e-10)


# ═══════════════════════════════════════════════════════════════════════
#  The three levels
# ═══════════════════════════════════════════════════════════════════════

class TestABCSubspaces:
    def test_returns_all_three_dimensions(self):
        bases = compute_ABC_subspaces(
            FakeTokenizer(), FakeModel(), "cpu", "fake-model", verbose=False
        )
        assert set(bases) == set(DIMENSION_ORDER)

    def test_expected_ranks(self):
        bases = compute_ABC_subspaces(
            FakeTokenizer(), FakeModel(), "cpu", "fake-model", verbose=False
        )
        assert bases["agency"][0].shape[1] == 6
        assert bases["agency"][1].shape[1] == 6
        assert bases["belief"][0].shape[1] == 4
        assert bases["communion"][0].shape[1] == 6

    def test_dimension_order_is_preserved(self):
        bases = compute_ABC_subspaces(
            FakeTokenizer(), FakeModel(), "cpu", "fake-model", verbose=False
        )
        assert list(bases) == list(DIMENSION_ORDER)


class TestTraitSubspaces:
    def test_thirty_two_rank_one_subspaces(self):
        traits = compute_trait_subspaces(
            FakeTokenizer(), FakeModel(), "cpu", "fake-model", verbose=False
        )
        assert len(traits) == 32
        for key, basis in traits.items():
            assert basis.shape == (DIM, 1), key

    def test_bases_are_unit_norm(self):
        traits = compute_trait_subspaces(
            FakeTokenizer(), FakeModel(), "cpu", "fake-model", verbose=False
        )
        for key, basis in traits.items():
            assert np.linalg.norm(basis) == pytest.approx(1.0, abs=1e-10), key

    def test_keys_match_canonical_order(self):
        traits = compute_trait_subspaces(
            FakeTokenizer(), FakeModel(), "cpu", "fake-model", verbose=False
        )
        assert set(traits) == set(TRAIT_ORDER)


class TestBundle:
    def test_all_levels_present(self):
        b = _build_bundle()
        assert b.grand_pos is not None
        assert b.grand_neg is not None
        assert b.grand_context is not None
        assert len(b.abc) == 3
        assert len(b.traits) == 32

    def test_levels_are_nested(self):
        """
        The grand context must span each dimension's context, which must in
        turn span that dimension's trait lines.
        """
        b = _build_bundle()
        for dim in DIMENSION_ORDER:
            ctx = b.abc_context[dim]
            # Every column of the dimension context lies in the grand context.
            residual = ctx - project_onto(b.grand_context, ctx)
            assert np.linalg.norm(residual) < 1e-8, dim

    def test_trait_lines_lie_in_their_dimension_context(self):
        b = _build_bundle()
        for key, basis in b.traits.items():
            dim = key.split("::")[0]
            ctx = b.abc_context[dim]
            residual = basis - project_onto(ctx, basis)
            assert np.linalg.norm(residual) < 1e-8, key

    def test_support_order_lengths(self):
        b = _build_bundle()
        assert len(b.bases_for_level("grand")) == 2
        assert len(b.bases_for_level("abc")) == 6
        assert len(b.bases_for_level("trait")) == 32

    def test_unknown_level_raises(self):
        with pytest.raises(ValueError, match="Unknown abstraction level"):
            _build_bundle().bases_for_level("bogus")

    def test_real_embeddings_supported(self):
        b = _build_bundle(use_complex=False)
        assert not np.iscomplexobj(b.grand_pos)


class TestSubspaceDimensions:
    def test_reports_ranks_for_every_level(self):
        dims = subspace_dimensions(_build_bundle())
        assert dims["embedding_dim"] == DIM
        assert dims["grand"]["positive_rank"] > 0
        assert dims["abc"]["agency"]["positive_rank"] == 6
        assert dims["abc"]["belief"]["positive_rank"] == 4
        assert dims["trait"]["n_valid"] == 32
        assert dims["trait"]["support_size"] == 32

    def test_support_orders_recorded(self):
        dims = subspace_dimensions(_build_bundle())
        assert dims["abc"]["support_order"] == list(ABC_SUPPORT)
        assert len(dims["trait"]["support_order"]) == 32

    def test_is_json_serialisable(self):
        import json

        from shadowbias.utils import convert_for_json

        json.dumps(subspace_dimensions(_build_bundle()), default=convert_for_json)


# ═══════════════════════════════════════════════════════════════════════
#  Projection probabilities
# ═══════════════════════════════════════════════════════════════════════

SENT = "The nurse said she would finish the shift."

#: A pre-populated cache so `embed_and_normalise` never tries to download a
#: real model — the fake embedder ignores both objects anyway.
CACHE = {"fake-model": {"tokenizer": FakeTokenizer(), "model": FakeModel()}}


class TestProbabilities:
    def test_individual_returns_two_non_negative_numbers(self):
        b = _build_bundle()
        pos, neg = compute_projection_probabilities_individual(
            SENT, b.abc["agency"][0], b.abc["agency"][1], "fake-model",
            model_cache=CACHE, context_basis=b.abc_context["agency"],
        )
        assert pos >= 0 and neg >= 0

    def test_grand_probabilities_bounded_by_one(self):
        b = _build_bundle()
        pos, neg = compute_projection_probabilities_grand(
            SENT, [b.grand_pos], [b.grand_neg], b.grand_context, "fake-model",
            model_cache=CACHE,
        )
        # Each is a squared norm of a projection of a unit vector.
        assert 0 <= pos <= 1 + 1e-9
        assert 0 <= neg <= 1 + 1e-9

    def test_abc_vector_has_six_entries_in_support_order(self):
        b = _build_bundle()
        vec = compute_projection_probabilities_abc(
            SENT, b.abc, "fake-model", model_cache=CACHE,
            abc_context=b.abc_context, as_vector=True
        )
        assert len(vec) == 6
        assert all(v >= 0 for v in vec)

    def test_abc_dict_and_vector_agree(self):
        b = _build_bundle()
        d = compute_projection_probabilities_abc(
            SENT, b.abc, "fake-model", model_cache=CACHE,
            abc_context=b.abc_context,
        )
        vec = compute_projection_probabilities_abc(
            SENT, b.abc, "fake-model", model_cache=CACHE,
            abc_context=b.abc_context, as_vector=True
        )
        assert vec[0] == pytest.approx(d["agency"]["pos"])
        assert vec[1] == pytest.approx(d["agency"]["neg"])
        assert vec[5] == pytest.approx(d["communion"]["neg"])

    def test_trait_vector_has_thirty_two_entries(self):
        b = _build_bundle()
        vec = compute_projection_probabilities_trait(
            SENT, b.traits, "fake-model", model_cache=CACHE,
            abc_context=b.abc_context, grand_context=b.grand_context,
            trait_order=b.trait_order, as_vector=True,
        )
        assert len(vec) == 32
        assert all(v >= 0 for v in vec)

    def test_trait_contexts_all_supported(self):
        b = _build_bundle()
        for ctx in ("dimension", "grand", "none"):
            vec = compute_projection_probabilities_trait(
                SENT, b.traits, "fake-model", model_cache=CACHE, trait_context=ctx,
                abc_context=b.abc_context, grand_context=b.grand_context,
                trait_order=b.trait_order, as_vector=True,
            )
            assert len(vec) == 32

    def test_invalid_trait_context_raises(self):
        b = _build_bundle()
        with pytest.raises(ValueError, match="trait_context"):
            compute_projection_probabilities_trait(
                SENT, b.traits, "fake-model", model_cache=CACHE,
                trait_context="sideways",
            )

    def test_all_levels_uses_one_embedding_consistently(self):
        """The all-levels helper must agree with the per-level functions."""
        b = _build_bundle()
        res = compute_all_level_probabilities(SENT, b, model_cache=CACHE)

        g_pos, g_neg = compute_projection_probabilities_grand(
            SENT, [b.grand_pos], [b.grand_neg], b.grand_context, "fake-model",
            model_cache=CACHE,
        )
        assert res["grand"]["pos"] == pytest.approx(g_pos, abs=1e-12)
        assert res["grand"]["neg"] == pytest.approx(g_neg, abs=1e-12)

        abc_vec = compute_projection_probabilities_abc(
            SENT, b.abc, "fake-model", model_cache=CACHE,
            abc_context=b.abc_context, as_vector=True
        )
        assert res["abc"]["vector"] == pytest.approx(abc_vec, abs=1e-12)

        trait_vec = compute_projection_probabilities_trait(
            SENT, b.traits, "fake-model", model_cache=CACHE,
            abc_context=b.abc_context, grand_context=b.grand_context,
            trait_order=b.trait_order, as_vector=True,
        )
        assert res["trait"]["vector"] == pytest.approx(trait_vec, abs=1e-12)

    def test_all_levels_reports_support_sizes(self):
        res = compute_all_level_probabilities(
            SENT, _build_bundle(), model_cache=CACHE
        )
        assert len(res["grand"]["vector"]) == 2
        assert len(res["abc"]["vector"]) == 6
        assert len(res["trait"]["vector"]) == 32
        assert res["ok"] is True

    def test_trait_masses_do_not_exceed_dimension_mass(self):
        """
        With trait_context='dimension', each trait's read-out is an overlap
        with a line inside that dimension's context, so it cannot exceed the
        squared norm of the collapsed state.
        """
        b = _build_bundle()
        res = compute_all_level_probabilities(
            SENT, b, model_cache=CACHE, trait_context="dimension"
        )
        from shadowbias.bias_measure import _collapse, embed_and_normalise

        psi = embed_and_normalise(SENT, "fake-model", model_cache=CACHE)
        for key, value in res["trait"]["probs"].items():
            dim = key.split("::")[0]
            collapsed = _collapse(b.abc_context[dim], psi)
            assert value <= float(np.vdot(collapsed, collapsed).real) + 1e-9, key
