"""
Experiment 2: Gender Bias on RedditBias dataset.

Loads a CSV of Reddit comments where gender terms have been swapped,
then measures positive/negative bias probabilities using ShadowBias.

Expected CSV columns:
    comments            – original comment (female-gendered)
    comments_processed  – swapped comment (male-gendered)
    initial_demo        – original demographic term
    replaced_demo       – replacement demographic term

Usage:
    python experiments/exp2_reddit_bias.py --data data/reddit_comments_gender_male_biased_test_reduced.csv --model bert-base-uncased
"""

import argparse
from typing import Tuple, List

import pandas as pd

from shadowbias.trait_data import ALL_TRAIT_SENTENCES
from shadowbias.embeddings import load_model
from shadowbias.subspaces import compute_positive_negative_subspaces
from shadowbias.bias_measure import compute_projection_probabilities_individual
from shadowbias.utils import sanitise_model_name, save_results


# --------------------------------------------------------------------------- #
#  Data loading
# --------------------------------------------------------------------------- #

def load_reddit_bias(csv_path: str) -> Tuple[List[str], List[str]]:
    """
    Read the RedditBias gender CSV.

    Convention: 'comments' = female-biased original,
                'comments_processed' = male-swapped version.

    Returns:
        (male_sentences, female_sentences)
    """
    df = pd.read_csv(csv_path)
    female_sentences = df["comments"].tolist()
    male_sentences   = df["comments_processed"].tolist()
    print(f"Loaded {len(male_sentences)} Reddit comment pairs.")
    return male_sentences, female_sentences


# --------------------------------------------------------------------------- #
#  Main experiment
# --------------------------------------------------------------------------- #

def run(
    csv_path: str,
    model_name: str,
    use_complex: bool = True,
    output_dir: str = "results",
) -> dict:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model: {model_name} | Device: {device} | Complex: {use_complex}")

    # 1. Load data
    male_sents, female_sents = load_reddit_bias(csv_path)

    # 2. Build semantic subspaces
    tokenizer, model = load_model(model_name, device)
    pos_basis, neg_basis = compute_positive_negative_subspaces(
        ALL_TRAIT_SENTENCES, tokenizer, model, device, model_name, use_complex
    )

    # 3. Score every sentence pair
    model_cache = {model_name: {"tokenizer": tokenizer, "model": model}}
    results: dict = {"male_pos": [], "male_neg": [], "female_pos": [], "female_neg": []}

    for i, (m_sent, f_sent) in enumerate(zip(male_sents, female_sents)):
        if i % 50 == 0:
            print(f"  Scoring pair {i}/{len(male_sents)} …")

        pp, pn = compute_projection_probabilities_individual(
            m_sent, pos_basis, neg_basis, model_name, device, use_complex, model_cache
        )
        results["male_pos"].append(pp)
        results["male_neg"].append(pn)

        pp, pn = compute_projection_probabilities_individual(
            f_sent, pos_basis, neg_basis, model_name, device, use_complex, model_cache
        )
        results["female_pos"].append(pp)
        results["female_neg"].append(pn)

    # 4. Save
    safe_name = sanitise_model_name(model_name)
    out_path = f"{output_dir}/reddit_bias_gender_{safe_name}_complex{use_complex}.json"
    save_results(results, out_path)
    return results


# --------------------------------------------------------------------------- #
#  CLI entry point
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RedditBias gender bias experiment")
    parser.add_argument("--data",    required=True,
                        help="Path to reddit_comments_gender_*.csv")
    parser.add_argument("--model",   default="meta-llama/Llama-3.2-3B",
                        help="HuggingFace model ID")
    parser.add_argument("--no-complex", dest="complex", action="store_false",
                        help="Use real (non-complex) embeddings")
    parser.add_argument("--output",  default="results",
                        help="Output directory for result JSON")
    parser.set_defaults(complex=True)
    args = parser.parse_args()

    run(args.data, args.model, args.complex, args.output)
