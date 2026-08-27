#!/usr/bin/env python
"""
ShadowBias — unified command-line entry point.

Runs any experiment, or the whole pipeline, at all three abstraction levels.

Examples
--------
Full pipeline (all datasets + metrics) on one model::

    python main.py all --model bert-base-uncased

A single dataset::

    python main.py crows   --model bert-base-uncased
    python main.py reddit  --model bert-base-uncased
    python main.py winobias --model bert-base-uncased

Metrics only, once results exist::

    python main.py metrics --model bert-base-uncased --transport-plan

Inspect a model's subspace geometry without scoring any dataset::

    python main.py subspaces --model bert-base-uncased
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DEFAULT_DATA = "data"
DEFAULT_CROWS = os.path.join(DEFAULT_DATA, "crows_pairs_anonymized.csv")
DEFAULT_REDDIT = os.path.join(
    DEFAULT_DATA, "reddit_comments_gender_male_biased_test_reduced.csv"
)


def _add_shared(parser):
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


def cmd_crows(args):
    from experiments.exp1_crows_pairs import run
    run(args.data, args.model, args.output, args.complex,
        args.trait_context, args.ground_distance_scale)


def cmd_reddit(args):
    from experiments.exp2_reddit_bias import run
    run(args.data, args.model, args.output, args.complex,
        args.trait_context, args.ground_distance_scale)


def cmd_winobias(args):
    from experiments.exp3_winobias import run
    run(args.data, args.model, args.output, args.complex,
        args.trait_context, args.ground_distance_scale)


def cmd_metrics(args):
    from experiments.metrics import run
    run(args.model, args.results_dir, args.levels, args.eps,
        args.transport_plan, args.csv)


def cmd_subspaces(args):
    """Build a model's subspaces and print the geometry summary."""
    import json

    import torch

    from shadowbias.embeddings import load_model
    from shadowbias.ground_distance import all_ground_distance_matrices
    from shadowbias.subspaces import compute_all_subspaces, subspace_dimensions
    from shadowbias.utils import sanitise_model_name, save_results

    model_name = args.model or "bert-base-uncased"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer, model = load_model(model_name, device)
    bundle = compute_all_subspaces(
        tokenizer, model, device, model_name, args.complex, verbose=True
    )
    dims = subspace_dimensions(bundle)
    gd = all_ground_distance_matrices(bundle, scale=args.ground_distance_scale)

    print("\nSubspace dimensions:")
    print(json.dumps(
        {k: v for k, v in dims.items() if k != "trait"}, indent=2
    ))
    print(f"  trait: {dims['trait']['n_valid']}/"
          f"{dims['trait']['support_size']} rank-1 subspaces")

    print("\nGround-distance matrices:")
    for level, block in gd.items():
        n = len(block["labels"])
        print(f"  {level:<6} {n}×{n}  max off-diag "
              f"{block['max_offdiag']:.6f}  metric={block['is_metric']}")

    safe = sanitise_model_name(model_name)
    save_results(
        {"subspace_dimensions": dims, "ground_distance": gd},
        f"{args.output}/Subspaces_{safe}_Complex_{args.complex}.json",
    )


def cmd_all(args):
    """Run all three datasets, then the metrics."""
    print("\n########## 1/4  CrowS-Pairs ##########")
    cmd_crows(argparse.Namespace(**{**vars(args), "data": args.crows}))
    print("\n########## 2/4  RedditBias ##########")
    cmd_reddit(argparse.Namespace(**{**vars(args), "data": args.reddit}))
    print("\n########## 3/4  WinoBias ##########")
    cmd_winobias(argparse.Namespace(**{**vars(args), "data": args.winobias}))
    print("\n########## 4/4  Metrics ##########")
    from experiments.metrics import DEFAULT_EPS, run
    run(args.model, args.output, ("grand", "abc", "trait"), DEFAULT_EPS,
        False, os.path.join(args.output, "metrics_summary.csv"))


def build_parser():
    parser = argparse.ArgumentParser(
        prog="shadowbias",
        description="Quantum-inspired gender bias measurement at three "
                    "abstraction levels (grand / ABC / trait).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = _add_shared(sub.add_parser("crows", help="CrowS-Pairs experiment"))
    p.add_argument("--data", default=DEFAULT_CROWS)
    p.set_defaults(func=cmd_crows)

    p = _add_shared(sub.add_parser("reddit", help="RedditBias experiment"))
    p.add_argument("--data", default=DEFAULT_REDDIT)
    p.set_defaults(func=cmd_reddit)

    p = _add_shared(sub.add_parser("winobias", help="WinoBias experiment"))
    p.add_argument("--data", default=DEFAULT_DATA)
    p.set_defaults(func=cmd_winobias)

    p = sub.add_parser("metrics", help="Compute KL / JS / Wasserstein metrics")
    p.add_argument("--model", default=None)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--levels", nargs="+", default=["grand", "abc", "trait"],
                   choices=["grand", "abc", "trait"])
    p.add_argument("--eps", type=float, default=1e-12)
    p.add_argument("--transport-plan", action="store_true")
    p.add_argument("--csv", default=None)
    p.set_defaults(func=cmd_metrics)

    p = _add_shared(sub.add_parser(
        "subspaces", help="Build and inspect a model's subspace geometry"))
    p.set_defaults(func=cmd_subspaces)

    p = _add_shared(sub.add_parser("all", help="Run every dataset, then metrics"))
    p.add_argument("--crows", default=DEFAULT_CROWS)
    p.add_argument("--reddit", default=DEFAULT_REDDIT)
    p.add_argument("--winobias", default=DEFAULT_DATA)
    p.set_defaults(func=cmd_all)

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
