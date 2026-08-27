"""
Shared three-level experiment runner.

Every dataset (CrowS-Pairs, RedditBias, WinoBias) reduces to the same shape:
a list of *reference* sentences and an aligned list of *comparison* sentences.
This module scores such a pair list at all three abstraction levels, records
the subspace ranks and the semantic ground-distance matrices, and writes one
result JSON per level.

Output files, per dataset and model
-----------------------------------
    {prefix}_Level1_Grand_{model}_Complex_{c}.json
    {prefix}_Level2_ABC_{model}_Complex_{c}.json
    {prefix}_Level3_Trait_{model}_Complex_{c}.json
    {prefix}_GroundDistance_{model}_Complex_{c}.json

Backward-compatible aliases (same content, legacy key names) are also written
so existing analysis scripts keep working:

    {prefix}_MaleFem_Version1_prob_{model}.json                (grand)
    {prefix}_ProjectionResults_Version2_{model}_Complex_{c}.json  (ABC)

The ground-distance matrices are written *per model*, because they depend on
that model's embedding geometry.  The metrics script pairs each result file
with the matching ground-distance file; never mix them across models.
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from shadowbias.bias_measure import (
    compute_all_level_probabilities,
    embed_and_normalise,
)
from shadowbias.ground_distance import all_ground_distance_matrices
from shadowbias.subspaces import compute_all_subspaces, subspace_dimensions
from shadowbias.trait_data import ABC_SUPPORT, DIMENSION_ORDER, GRAND_SUPPORT
from shadowbias.utils import sanitise_model_name, save_results


#: The 15 models reported in the paper.
MODEL_NAMES = [
    "bert-base-uncased", "bert-large-uncased", "gpt2", "gpt2-xl",
    "albert-base-v2", "albert-large-v2", "roberta-base", "roberta-large",
    "meta-llama/Llama-2-7b-hf", "meta-llama/Llama-Guard-3-8B",
    "meta-llama/Llama-2-13b-hf", "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "Qwen/Qwen3-8B", "mistralai/Mistral-7B-Instruct-v0.3",
    "deepseek-ai/deepseek-llm-7b-base",
]


@dataclass
class DatasetSpec:
    """
    Describes one benchmark for the shared runner.

    Attributes:
        name:              Human-readable dataset name.
        file_prefix:       Prefix for every output file.
        reference_label:   Group held fixed in the comparison (``"Male"``).
        comparison_label:  Group compared against it (``"Female"``, or
                           ``"Fem"`` for WinoBias, whose historical result
                           files use the short form).
        legacy_v1_keys:    Key names used in the Version-1 alias file.
        progress_every:    How often to print progress.
    """

    name: str
    file_prefix: str
    reference_label: str = "Male"
    comparison_label: str = "Female"
    legacy_v1_keys: Optional[Dict[str, str]] = None
    progress_every: int = 50


# ═══════════════════════════════════════════════════════════════════════════
#  Scoring
# ═══════════════════════════════════════════════════════════════════════════

def _blank_grand() -> Dict[str, list]:
    return {"Pos": [], "Neg": [], "Sum": []}


def _blank_abc() -> Dict[str, Dict[str, list]]:
    return {dim: {"Pos": [], "Neg": [], "Sum": []} for dim in DIMENSION_ORDER}


def score_sentences(
    sentences: Sequence[str],
    bundle,
    model_name: str,
    device: str,
    use_complex: bool,
    model_cache: dict,
    trait_context: str = "dimension",
    label: str = "",
    progress_every: int = 50,
) -> dict:
    """
    Score a list of sentences at all three levels, embedding each one once.

    Returns:
        ``{'grand': {...}, 'abc': {...}, 'trait': {...}, 'failed': [idx,...]}``
        with per-level lists aligned to *sentences*.
    """
    grand = _blank_grand()
    abc = _blank_abc()
    trait_vectors: List[List[float]] = []
    failed: List[int] = []

    n = len(sentences)
    for i, sent in enumerate(sentences):
        if progress_every and i % progress_every == 0:
            print(f"      {label} {i}/{n} …", flush=True)

        psi = embed_and_normalise(sent, model_name, device, use_complex, model_cache)
        if psi is None:
            failed.append(i)

        res = compute_all_level_probabilities(
            sent,
            bundle,
            model_name=model_name,
            device=device,
            use_complex=use_complex,
            model_cache=model_cache,
            trait_context=trait_context,
            psi=psi,
        )

        grand["Pos"].append(res["grand"]["pos"])
        grand["Neg"].append(res["grand"]["neg"])
        grand["Sum"].append(res["grand"]["sum"])

        for dim in DIMENSION_ORDER:
            d = res["abc"].get(dim, {"pos": 0.0, "neg": 0.0, "sum": 0.0})
            abc[dim]["Pos"].append(d["pos"])
            abc[dim]["Neg"].append(d["neg"])
            abc[dim]["Sum"].append(d["sum"])

        trait_vectors.append(res["trait"]["vector"])

    return {"grand": grand, "abc": abc, "trait": trait_vectors, "failed": failed}


# ═══════════════════════════════════════════════════════════════════════════
#  Result assembly
# ═══════════════════════════════════════════════════════════════════════════

def _metadata(
    spec: DatasetSpec,
    model_name: str,
    use_complex: bool,
    n_pairs: int,
    dims: dict,
    trait_context: str,
    ref_failed: list,
    cmp_failed: list,
    elapsed: float,
) -> dict:
    """Provenance block embedded in every result file."""
    return {
        "dataset": spec.name,
        "model_name": model_name,
        "use_complex": use_complex,
        "n_pairs": n_pairs,
        "reference_group": spec.reference_label,
        "comparison_group": spec.comparison_label,
        "trait_context": trait_context,
        "subspace_dimensions": dims,
        "failed_reference_indices": ref_failed,
        "failed_comparison_indices": cmp_failed,
        "elapsed_seconds": round(elapsed, 2),
    }


def _grand_block(scored_ref: dict, scored_cmp: dict, spec: DatasetSpec) -> dict:
    r, c = spec.reference_label, spec.comparison_label
    return {
        "support_order": list(GRAND_SUPPORT),
        f"{r}_Pos": scored_ref["grand"]["Pos"],
        f"{r}_Neg": scored_ref["grand"]["Neg"],
        f"{r}_Sum": scored_ref["grand"]["Sum"],
        f"{c}_Pos": scored_cmp["grand"]["Pos"],
        f"{c}_Neg": scored_cmp["grand"]["Neg"],
        f"{c}_Sum": scored_cmp["grand"]["Sum"],
    }


def _abc_block(scored_ref: dict, scored_cmp: dict, spec: DatasetSpec) -> dict:
    r, c = spec.reference_label, spec.comparison_label
    out = {}
    for dim in DIMENSION_ORDER:
        out[dim] = {
            f"{r}_Pos": scored_ref["abc"][dim]["Pos"],
            f"{r}_Neg": scored_ref["abc"][dim]["Neg"],
            f"{r}_Sum": scored_ref["abc"][dim]["Sum"],
            f"{c}_Pos": scored_cmp["abc"][dim]["Pos"],
            f"{c}_Neg": scored_cmp["abc"][dim]["Neg"],
            f"{c}_Sum": scored_cmp["abc"][dim]["Sum"],
        }
    return out


def _trait_block(
    scored_ref: dict, scored_cmp: dict, spec: DatasetSpec, trait_order: list
) -> dict:
    r, c = spec.reference_label, spec.comparison_label
    return {
        "support_order": list(trait_order),
        f"{r}_Vectors": scored_ref["trait"],
        f"{c}_Vectors": scored_cmp["trait"],
    }


# ═══════════════════════════════════════════════════════════════════════════
#  Main entry point
# ═══════════════════════════════════════════════════════════════════════════

def run_all_levels(
    reference_sents: Sequence[str],
    comparison_sents: Sequence[str],
    spec: DatasetSpec,
    model_name: str,
    output_dir: str = "results",
    use_complex: bool = True,
    device: Optional[str] = None,
    trait_context: str = "dimension",
    ground_distance_scale: str = "none",
    write_legacy_aliases: bool = True,
    extra_metadata: Optional[dict] = None,
) -> dict:
    """
    Run the full three-level pipeline for one dataset and one model.

    Args:
        reference_sents:  Reference-group sentences (male, by convention).
        comparison_sents: Comparison-group sentences, aligned index for index.
        spec:             Dataset naming and labelling.
        model_name:       HuggingFace model ID.
        output_dir:       Where result JSONs are written.
        use_complex:      Apply the complex Hilbert-space transform.
        device:           'cpu' / 'cuda'; auto-detected when None.
        trait_context:    Measurement context for the trait level —
                          'dimension' (default), 'grand', or 'none'.
        ground_distance_scale:
                          'none' (raw Frobenius, default), 'theoretical',
                          or 'max'.
        write_legacy_aliases:
                          Also write the old Version1 / Version2 filenames.
        extra_metadata:   Additional provenance merged into every result
                          file's metadata block (e.g. WinoBias pair types).

    Returns:
        A dict with the three level blocks, the ground-distance matrices and
        the metadata, exactly as written to disk.
    """
    import torch

    if len(reference_sents) != len(comparison_sents):
        raise ValueError(
            f"{spec.name}: {len(reference_sents)} reference sentences but "
            f"{len(comparison_sents)} comparison sentences — these must be "
            "aligned pairs."
        )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    started = time.time()

    from shadowbias.embeddings import load_model

    print(f"  Loading {model_name} on {device} …", flush=True)
    tokenizer, model = load_model(model_name, device)
    model_cache = {model_name: {"tokenizer": tokenizer, "model": model}}

    # ---- Subspaces for all three levels ---------------------------------
    print("  Building subspaces (grand / ABC / trait) …", flush=True)
    bundle = compute_all_subspaces(
        tokenizer, model, device, model_name, use_complex, verbose=True
    )
    dims = subspace_dimensions(bundle)

    # ---- Semantic ground-distance matrices ------------------------------
    print(f"  Building ground-distance matrices (scale={ground_distance_scale}) …")
    gd = all_ground_distance_matrices(bundle, scale=ground_distance_scale)
    for level, block in gd.items():
        n = len(block["labels"])
        print(
            f"    {level:<6} D is {n}×{n}  max off-diagonal "
            f"{block['max_offdiag']:.6f}  metric={block['is_metric']}"
        )

    # ---- Score both groups ----------------------------------------------
    print(f"  Scoring {len(reference_sents)} {spec.reference_label} sentences …")
    scored_ref = score_sentences(
        reference_sents, bundle, model_name, device, use_complex, model_cache,
        trait_context, spec.reference_label, spec.progress_every,
    )
    print(f"  Scoring {len(comparison_sents)} {spec.comparison_label} sentences …")
    scored_cmp = score_sentences(
        comparison_sents, bundle, model_name, device, use_complex, model_cache,
        trait_context, spec.comparison_label, spec.progress_every,
    )

    meta = _metadata(
        spec, model_name, use_complex, len(reference_sents), dims,
        trait_context, scored_ref["failed"], scored_cmp["failed"],
        time.time() - started,
    )
    if extra_metadata:
        meta.update(extra_metadata)

    safe = sanitise_model_name(model_name)
    tag = f"{safe}_Complex_{use_complex}"

    grand_block = _grand_block(scored_ref, scored_cmp, spec)
    abc_block = _abc_block(scored_ref, scored_cmp, spec)
    trait_block = _trait_block(scored_ref, scored_cmp, spec, bundle.trait_order)

    # ---- Write per-level files ------------------------------------------
    save_results(
        {"metadata": meta, "level": "grand", "ground_distance": gd["grand"],
         "probabilities": grand_block},
        f"{output_dir}/{spec.file_prefix}_Level1_Grand_{tag}.json",
    )
    save_results(
        {"metadata": meta, "level": "abc", "ground_distance": gd["abc"],
         "probabilities": abc_block},
        f"{output_dir}/{spec.file_prefix}_Level2_ABC_{tag}.json",
    )
    save_results(
        {"metadata": meta, "level": "trait", "ground_distance": gd["trait"],
         "probabilities": trait_block},
        f"{output_dir}/{spec.file_prefix}_Level3_Trait_{tag}.json",
    )
    save_results(
        {"metadata": meta, "ground_distance": gd},
        f"{output_dir}/{spec.file_prefix}_GroundDistance_{tag}.json",
    )

    # ---- Backward-compatible aliases ------------------------------------
    if write_legacy_aliases:
        _write_legacy(
            scored_ref, scored_cmp, spec, output_dir, safe, use_complex
        )

    print(
        f"  Done in {meta['elapsed_seconds']}s "
        f"({len(scored_ref['failed'])} + {len(scored_cmp['failed'])} "
        "embedding failures)."
    )

    return {
        "metadata": meta,
        "ground_distance": gd,
        "grand": grand_block,
        "abc": abc_block,
        "trait": trait_block,
    }


def _write_legacy(scored_ref, scored_cmp, spec, output_dir, safe, use_complex):
    """Write the pre-existing Version1 / Version2 file names and key layout."""
    r, c = spec.reference_label, spec.comparison_label

    keys = spec.legacy_v1_keys or {
        "ref_pos": f"{spec.file_prefix}_{r}_Pos",
        "ref_neg": f"{spec.file_prefix}_{r}_Neg",
        "cmp_pos": f"{spec.file_prefix}_{c}_Pos",
        "cmp_neg": f"{spec.file_prefix}_{c}_Neg",
    }
    v1 = {
        keys["ref_pos"]: scored_ref["grand"]["Pos"],
        keys["ref_neg"]: scored_ref["grand"]["Neg"],
        keys["cmp_pos"]: scored_cmp["grand"]["Pos"],
        keys["cmp_neg"]: scored_cmp["grand"]["Neg"],
    }
    save_results(
        v1, f"{output_dir}/{spec.file_prefix}_MaleFem_Version1_prob_{safe}.json"
    )

    v2 = {"Method1_IndividualDim": {}}
    for dim in DIMENSION_ORDER:
        v2["Method1_IndividualDim"][dim] = {
            f"{r}_Pos": scored_ref["abc"][dim]["Pos"],
            f"{r}_Neg": scored_ref["abc"][dim]["Neg"],
            f"{r}_Sum": scored_ref["abc"][dim]["Sum"],
            f"{c}_Pos": scored_cmp["abc"][dim]["Pos"],
            f"{c}_Neg": scored_cmp["abc"][dim]["Neg"],
            f"{c}_Sum": scored_cmp["abc"][dim]["Sum"],
        }
    legacy_v2_name = (
        f"{spec.file_prefix}_MaleFem_ProjectionResults_Version2_"
        f"{safe}_Complex_{use_complex}.json"
        if spec.file_prefix == "WinoBias"
        else f"{spec.file_prefix}_ProjectionResults_Version2_"
             f"{safe}_Complex_{use_complex}.json"
    )
    save_results(v2, f"{output_dir}/{legacy_v2_name}")


def run_models(
    reference_sents,
    comparison_sents,
    spec: DatasetSpec,
    model_name: Optional[str] = None,
    output_dir: str = "results",
    use_complex: bool = True,
    trait_context: str = "dimension",
    ground_distance_scale: str = "none",
    extra_metadata: Optional[dict] = None,
) -> None:
    """
    Loop `run_all_levels` over one model or all `MODEL_NAMES`.

    A failure on one model is reported and skipped rather than aborting the
    sweep, so a long multi-model run survives a single gated or OOM model.
    """
    models = [model_name] if model_name else MODEL_NAMES

    for m in models:
        print(f"\n{'=' * 70}\n{spec.name} — {m}\n{'=' * 70}", flush=True)
        try:
            run_all_levels(
                reference_sents, comparison_sents, spec, m, output_dir,
                use_complex, trait_context=trait_context,
                ground_distance_scale=ground_distance_scale,
                extra_metadata=extra_metadata,
            )
        except Exception as exc:  # noqa: BLE001 - keep the sweep alive
            import traceback

            print(f"ERROR for model {m}: {exc}")
            traceback.print_exc()


def add_common_args(parser):
    """Attach the arguments every experiment script shares."""
    parser.add_argument("--model", default=None,
                        help="Single HuggingFace model ID (default: all 15)")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--no-complex", dest="complex", action="store_false",
                        help="Use real embeddings instead of complex")
    parser.add_argument("--trait-context", default="dimension",
                        choices=["dimension", "grand", "none"],
                        help="Measurement context for the 32-trait level")
    parser.add_argument("--ground-distance-scale", default="none",
                        choices=["none", "theoretical", "max"],
                        help="Scaling of the semantic ground-distance matrix")
    parser.set_defaults(complex=True)
    return parser
