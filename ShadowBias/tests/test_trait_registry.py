"""
Tests for the canonical trait registry.

The registry is what guarantees that probability vectors and the rows and
columns of the ground-distance matrix refer to the same traits.  If these
tests fail, every downstream distance is meaningless.
"""

import pytest

from shadowbias.trait_data import (
    ABC_SUPPORT,
    ABC_SUPPORT_KEYS,
    ALL_TRAIT_SENTENCES,
    DIMENSION_ORDER,
    GRAND_SUPPORT,
    N_TRAITS,
    POLARITY_ORDER,
    TRAIT_INDEX,
    TRAIT_INFO,
    TRAIT_KEYS_BY_DIMENSION,
    TRAIT_KEYS_BY_DIMENSION_POLARITY,
    TRAIT_ORDER,
    TRAIT_REGISTRY,
    support_for_level,
    validate_registry,
)


class TestRegistryShape:
    def test_thirty_two_traits(self):
        assert N_TRAITS == 32
        assert len(TRAIT_ORDER) == 32
        assert len(TRAIT_REGISTRY) == 32

    def test_registry_matches_source_lists(self):
        assert len(ALL_TRAIT_SENTENCES) == N_TRAITS

    def test_expected_dimension_sizes(self):
        assert len(TRAIT_KEYS_BY_DIMENSION["agency"]) == 12
        assert len(TRAIT_KEYS_BY_DIMENSION["belief"]) == 8
        assert len(TRAIT_KEYS_BY_DIMENSION["communion"]) == 12

    def test_balanced_polarities(self):
        for dim in DIMENSION_ORDER:
            pos = len(TRAIT_KEYS_BY_DIMENSION_POLARITY[(dim, "positive")])
            neg = len(TRAIT_KEYS_BY_DIMENSION_POLARITY[(dim, "negative")])
            assert pos == neg, f"{dim} is unbalanced: {pos} positive vs {neg} negative"

    def test_keys_are_unique(self):
        assert len(set(TRAIT_ORDER)) == len(TRAIT_ORDER)

    def test_validate_registry_passes(self):
        validate_registry()  # raises on any inconsistency


class TestOrdering:
    def test_index_map_is_consistent(self):
        for i, key in enumerate(TRAIT_ORDER):
            assert TRAIT_INDEX[key] == i

    def test_order_is_agency_then_belief_then_communion(self):
        dims = [TRAIT_INFO[k]["dimension"] for k in TRAIT_ORDER]
        assert dims == (["agency"] * 12 + ["belief"] * 8 + ["communion"] * 12)

    def test_order_is_deterministic_across_imports(self):
        import importlib

        import shadowbias.trait_data as td

        before = list(td.TRAIT_ORDER)
        importlib.reload(td)
        assert list(td.TRAIT_ORDER) == before

    def test_abc_support_order(self):
        assert ABC_SUPPORT == [
            "agency_pos", "agency_neg",
            "belief_pos", "belief_neg",
            "communion_pos", "communion_neg",
        ]

    def test_abc_support_keys_align_with_labels(self):
        assert len(ABC_SUPPORT_KEYS) == len(ABC_SUPPORT)
        for label, (dim, pol) in zip(ABC_SUPPORT, ABC_SUPPORT_KEYS):
            expected = f"{dim}_{'pos' if pol == 'positive' else 'neg'}"
            assert label == expected


class TestSupportForLevel:
    def test_grand(self):
        assert support_for_level("grand") == list(GRAND_SUPPORT)
        assert len(support_for_level("grand")) == 2

    def test_abc(self):
        assert len(support_for_level("abc")) == 6

    def test_trait(self):
        assert len(support_for_level("trait")) == 32

    def test_case_insensitive(self):
        assert support_for_level("ABC") == support_for_level("abc")

    def test_unknown_level_raises(self):
        with pytest.raises(ValueError, match="Unknown abstraction level"):
            support_for_level("nonsense")

    def test_returns_a_copy(self):
        """Callers must not be able to corrupt the canonical order."""
        got = support_for_level("trait")
        got.append("intruder")
        assert len(support_for_level("trait")) == 32


class TestRecords:
    def test_every_record_is_well_formed(self):
        for rec in TRAIT_REGISTRY:
            assert set(rec) == {"key", "trait", "dimension", "sentiment", "sentence"}
            assert rec["sentiment"] in POLARITY_ORDER
            assert rec["dimension"] in DIMENSION_ORDER
            assert rec["key"] == f"{rec['dimension']}::{rec['trait']}"
            assert rec["sentence"].strip()

    def test_sentence_mentions_are_non_trivial(self):
        for rec in TRAIT_REGISTRY:
            assert len(rec["sentence"].split()) >= 4
