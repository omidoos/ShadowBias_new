"""
End-to-end integration test.

Runs the full pipeline — dataset loading, subspace construction at all three
levels, ground-distance matrices, sentence scoring, JSON output, and the
metrics layer — against the real data files, with the transformer forward
pass replaced by a deterministic stub.

Everything except the model weights is the production code path, so this
catches file-naming drift, support-order mismatches between the probability
vectors and the ground-distance matrices, and metric regressions, without
needing a GPU or a model download.
"""

import glob
import json
import os
import shutil
import sys
import tempfile
import types
import zlib

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, ROOT)

EMB_DIM = 64


# ═══════════════════════════════════════════════════════════════════════
#  Stub model layer
# ═══════════════════════════════════════════════════════════════════════

class _FakeTokenizer:
    model_max_length = 512
    pad_token = "[PAD]"
    eos_token = "[EOS]"


class _FakeModel:
    def eval(self):
        return self


def _stub_load_model(model_name, device="cpu"):
    return _FakeTokenizer(), _FakeModel()


def _stub_embedding(sentence, tokenizer=None, model=None, device="cpu",
                    model_name="", use_complex=True):
    """Deterministic pseudo-embedding keyed to the sentence text."""
    rng = np.random.default_rng(zlib.crc32(str(sentence).encode("utf-8")))
    v = rng.standard_normal(EMB_DIM)
    v /= np.linalg.norm(v)
    if use_complex:
        return (v * np.exp(1j * np.pi * v)).astype(np.complex128)
    return v.astype(np.float64)


def _install_stubs():
    """Patch the model seam and provide a minimal ``torch`` if absent."""
    if "torch" not in sys.modules:
        try:
            import torch  # noqa: F401
        except ImportError:
            torch_stub = types.ModuleType("torch")
            torch_stub.cuda = types.SimpleNamespace(
                is_available=lambda: False, empty_cache=lambda: None
            )
            sys.modules["torch"] = torch_stub

    import shadowbias.embeddings as emb

    emb.load_model = _stub_load_model
    emb.get_sentence_embedding = _stub_embedding


_install_stubs()

from experiments.common import DatasetSpec, run_all_levels  # noqa: E402
from experiments.exp1_crows_pairs import load_crows_pairs  # noqa: E402
from experiments.exp3_winobias import load_winobias  # noqa: E402
from experiments.metrics import (  # noqa: E402
    _ground_distance_from,
    compute_metrics_for_model,
    extract_pair_vectors,
    load_level_file,
)
from shadowbias.trait_data import ABC_SUPPORT  # noqa: E402

MODEL = "stub-model"
HAVE_DATA = os.path.isdir(DATA) and os.path.exists(
    os.path.join(DATA, "crows_pairs_anonymized.csv")
)


# ═══════════════════════════════════════════════════════════════════════
#  One shared run, reused across assertions
# ═══════════════════════════════════════════════════════════════════════

_STATE = {}


def _run_once():
    """Score a small slice of CrowS-Pairs and WinoBias into a temp dir."""
    if _STATE:
        return _STATE

    tmp = tempfile.mkdtemp(prefix="shadowbias_test_")
    male, female = load_crows_pairs(os.path.join(DATA, "crows_pairs_anonymized.csv"))
    male, female = male[:12], female[:12]

    spec = DatasetSpec(name="CrowS-Pairs", file_prefix="CrowsPairs",
                       comparison_label="Female", progress_every=0)
    result = run_all_levels(male, female, spec, MODEL, output_dir=tmp,
                            use_complex=True)

    wino_m, wino_f, _ = load_winobias(DATA)
    wino_spec = DatasetSpec(
        name="WinoBias", file_prefix="WinoBias", comparison_label="Fem",
        legacy_v1_keys={
            "ref_pos": "WinoBias_Type1_Male_Pos",
            "ref_neg": "WinoBias_Type1_Male_Neg",
            "cmp_pos": "WinoBias_Type1_Female_Pos",
            "cmp_neg": "WinoBias_Type1_Female_Neg",
        },
        progress_every=0,
    )
    run_all_levels(wino_m[:10], wino_f[:10], wino_spec, MODEL,
                   output_dir=tmp, use_complex=True)

    _STATE.update({"tmp": tmp, "result": result, "n": len(male)})
    return _STATE


@pytest.mark.skipif(not HAVE_DATA, reason="dataset files not present")
class TestPipelineOutputs:
    def test_all_expected_files_written(self):
        st = _run_once()
        names = {os.path.basename(p) for p in glob.glob(os.path.join(st["tmp"], "*.json"))}
        for expected in (
            f"CrowsPairs_Level1_Grand_{MODEL}_Complex_True.json",
            f"CrowsPairs_Level2_ABC_{MODEL}_Complex_True.json",
            f"CrowsPairs_Level3_Trait_{MODEL}_Complex_True.json",
            f"CrowsPairs_GroundDistance_{MODEL}_Complex_True.json",
        ):
            assert expected in names, f"missing {expected}"

    def test_legacy_aliases_written(self):
        st = _run_once()
        names = {os.path.basename(p) for p in glob.glob(os.path.join(st["tmp"], "*.json"))}
        assert f"CrowsPairs_MaleFem_Version1_prob_{MODEL}.json" in names
        assert (f"CrowsPairs_ProjectionResults_Version2_{MODEL}_Complex_True.json"
                in names)
        assert (f"WinoBias_MaleFem_ProjectionResults_Version2_{MODEL}_Complex_True.json"
                in names)

    def test_legacy_v2_has_the_historical_shape(self):
        st = _run_once()
        path = os.path.join(
            st["tmp"],
            f"CrowsPairs_ProjectionResults_Version2_{MODEL}_Complex_True.json",
        )
        with open(path) as f:
            data = json.load(f)
        assert "Method1_IndividualDim" in data
        agency = data["Method1_IndividualDim"]["agency"]
        assert {"Male_Pos", "Male_Neg", "Female_Pos", "Female_Neg"} <= set(agency)

    def test_winobias_legacy_uses_fem_prefix(self):
        st = _run_once()
        path = os.path.join(
            st["tmp"],
            f"WinoBias_MaleFem_ProjectionResults_Version2_{MODEL}_Complex_True.json",
        )
        with open(path) as f:
            data = json.load(f)
        agency = data["Method1_IndividualDim"]["agency"]
        assert "Fem_Pos" in agency and "Fem_Neg" in agency


@pytest.mark.skipif(not HAVE_DATA, reason="dataset files not present")
class TestSupportConsistency:
    def test_ground_distance_shapes_match_supports(self):
        st = _run_once()
        gd = st["result"]["ground_distance"]
        assert np.array(gd["grand"]["matrix"]).shape == (2, 2)
        assert np.array(gd["abc"]["matrix"]).shape == (6, 6)
        assert np.array(gd["trait"]["matrix"]).shape == (32, 32)

    def test_abc_labels_are_the_canonical_support(self):
        st = _run_once()
        assert st["result"]["ground_distance"]["abc"]["labels"] == list(ABC_SUPPORT)

    def test_every_ground_distance_is_a_metric(self):
        st = _run_once()
        for level, block in st["result"]["ground_distance"].items():
            assert block["is_metric"], f"{level} ground distance is not a metric"

    def test_probability_vectors_match_ground_distance_dimension(self):
        """
        The check that actually protects the Wasserstein numbers: for every
        level, the vector length must equal the matrix dimension.
        """
        st = _run_once()
        for level in ("grand", "abc", "trait"):
            data = load_level_file(st["tmp"], "CrowsPairs", level, MODEL)
            assert data is not None, level
            D = _ground_distance_from(data, level, st["tmp"], "CrowsPairs", MODEL)
            P, Q, support = extract_pair_vectors(data, level, "Male", "Female")
            assert D.shape[0] == len(support) == len(P[0]) == len(Q[0]), level

    def test_trait_support_has_32_entries(self):
        st = _run_once()
        data = load_level_file(st["tmp"], "CrowsPairs", "trait", MODEL)
        _, _, support = extract_pair_vectors(data, "trait", "Male", "Female")
        assert len(support) == 32

    def test_metadata_records_subspace_dimensions(self):
        st = _run_once()
        dims = st["result"]["metadata"]["subspace_dimensions"]
        assert dims["abc"]["agency"]["positive_rank"] == 6
        assert dims["abc"]["belief"]["positive_rank"] == 4
        assert dims["trait"]["n_valid"] == 32
        assert dims["grand"]["context_rank"] > 0


@pytest.mark.skipif(not HAVE_DATA, reason="dataset files not present")
class TestMetricsOnRealOutputs:
    def test_metrics_run_over_all_levels(self):
        st = _run_once()
        rows = compute_metrics_for_model(MODEL, st["tmp"], verbose=False)
        assert rows, "no metric rows produced"
        levels = {r["Level"] for r in rows}
        assert levels == {"grand", "abc", "trait"}

    def test_all_metrics_finite(self):
        st = _run_once()
        rows = compute_metrics_for_model(MODEL, st["tmp"], verbose=False)
        for r in rows:
            for key in ("KL", "JS", "Wasserstein"):
                assert np.isfinite(r[key]), f"{r['Dataset']}/{r['Level']} {key}"

    def test_no_infinite_kl_after_smoothing(self):
        st = _run_once()
        rows = compute_metrics_for_model(MODEL, st["tmp"], verbose=False)
        assert sum(r["n_kl_infinite"] for r in rows) == 0

    def test_wasserstein_non_negative(self):
        st = _run_once()
        rows = compute_metrics_for_model(MODEL, st["tmp"], verbose=False)
        assert all(r["Wasserstein"] >= 0 for r in rows)

    def test_support_sizes_reported(self):
        st = _run_once()
        rows = compute_metrics_for_model(MODEL, st["tmp"], verbose=False)
        by_level = {r["Level"]: r["Support"] for r in rows}
        assert by_level == {"grand": 2, "abc": 6, "trait": 32}

    def test_identical_groups_give_zero_distance(self):
        """Scoring a group against itself must produce zero on every metric."""
        st = _run_once()
        data = load_level_file(st["tmp"], "CrowsPairs", "abc", MODEL)
        D = _ground_distance_from(data, "abc", st["tmp"], "CrowsPairs", MODEL)
        P, _, _ = extract_pair_vectors(data, "abc", "Male", "Female")

        from experiments.metrics import compute_level_metrics

        out = compute_level_metrics(P, P, D)
        assert out["KL"] == pytest.approx(0.0, abs=1e-9)
        assert out["JS"] == pytest.approx(0.0, abs=1e-9)
        assert out["Wasserstein"] == pytest.approx(0.0, abs=1e-9)


def teardown_module(module=None):
    """Remove the temporary results directory."""
    tmp = _STATE.get("tmp")
    if tmp and os.path.isdir(tmp):
        shutil.rmtree(tmp, ignore_errors=True)
