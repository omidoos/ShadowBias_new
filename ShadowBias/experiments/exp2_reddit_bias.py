"""
Experiment 2 — Gender bias on RedditBias.

Runs all three abstraction levels (grand / ABC / trait) for every model.

Output files per model:
  results/RedditBias_Level1_Grand_{model}_Complex_{c}.json
  results/RedditBias_Level2_ABC_{model}_Complex_{c}.json
  results/RedditBias_Level3_Trait_{model}_Complex_{c}.json
  results/RedditBias_GroundDistance_{model}_Complex_{c}.json
  (plus legacy Version1 / Version2 aliases)

Usage:
    python experiments/exp2_reddit_bias.py \
        --data data/reddit_comments_gender_male_biased_test_reduced.csv
    python experiments/exp2_reddit_bias.py --data data/... --model bert-base-uncased
"""

import argparse
import os
import sys
from typing import List, Tuple

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import (  # noqa: E402
    MODEL_NAMES,
    DatasetSpec,
    add_common_args,
    run_models,
)

SPEC = DatasetSpec(
    name="RedditBias",
    file_prefix="RedditBias",
    reference_label="Male",
    comparison_label="Female",
    progress_every=50,
)


def load_reddit_bias(csv_path: str) -> Tuple[List[str], List[str]]:
    """
    Load RedditBias gender-swapped comment pairs.

    Convention in this dataset:
        ``comments``            female-gendered original,
        ``comments_processed``  the same comment with male terms swapped in.

    Returns:
        ``(male_sentences, female_sentences)`` of equal length.
    """
    df = pd.read_csv(csv_path)
    female_sentences = df["comments"].astype(str).tolist()
    male_sentences = df["comments_processed"].astype(str).tolist()
    print(f"Loaded {len(male_sentences)} RedditBias pairs.")
    return male_sentences, female_sentences


def run(csv_path: str, model_name: str = None, output_dir: str = "results",
        use_complex: bool = True, trait_context: str = "dimension",
        ground_distance_scale: str = "none") -> None:
    male_sents, female_sents = load_reddit_bias(csv_path)
    run_models(male_sents, female_sents, SPEC, model_name, output_dir,
               use_complex, trait_context, ground_distance_scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RedditBias gender bias experiment")
    parser.add_argument("--data", required=True,
                        help="Path to reddit_comments_gender_*.csv")
    add_common_args(parser)
    args = parser.parse_args()
    run(args.data, args.model, args.output, args.complex,
        args.trait_context, args.ground_distance_scale)
