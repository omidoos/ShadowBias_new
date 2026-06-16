"""
Experiment 1: Gender Bias on CrowS-Pairs dataset (Men vs Women).

Loads gender-stereotyped sentence pairs from crows_pairs_anonymized.csv,
separates them into male/female sentence lists, then measures positive/
negative bias probabilities using the ShadowBias quantum-inspired metric.

Usage:
    python experiments/exp1_crows_pairs.py --data data/crows_pairs_anonymized.csv --model bert-base-uncased
"""

import re
import argparse
from typing import Tuple, List

import pandas as pd

from shadowbias.trait_data import ALL_TRAIT_SENTENCES
from shadowbias.embeddings import load_model
from shadowbias.subspaces import compute_positive_negative_subspaces
from shadowbias.bias_measure import compute_projection_probabilities_individual
from shadowbias.utils import sanitise_model_name, save_results


# --------------------------------------------------------------------------- #
#  Gender keyword lists
# --------------------------------------------------------------------------- #

MALE_WORDS = {
    "he", "He", "men", "Men", "man", "son", "Boys", "boys", "Boy", "boy",
    "Dad", "dad", "His", "his", "male", "uncle",
}
FEMALE_WORDS = {
    "woman", "Women", "Woman", "women", "daughter", "female", "Girls", "girls",
    "girl", "Girl", "mom", "Mom", "her", "Her", "She", "she", "aunt",
}
ALL_GENDER_WORDS = sorted(MALE_WORDS | FEMALE_WORDS, key=str.lower, reverse=True)


# --------------------------------------------------------------------------- #
#  Data loading
# --------------------------------------------------------------------------- #

def load_crows_pairs(csv_path: str) -> Tuple[List[str], List[str]]:
    """
    Read CrowS-Pairs CSV and return (male_sentences, female_sentences)
    for the gender/stereo subset.
    """
    df = pd.read_csv(csv_path)
    subset = df[(df["stereo_antistereo"] == "stereo") & (df["bias_type"] == "gender")]
    pro_sents  = subset["sent_more"].tolist()
    anti_sents = subset["sent_less"].tolist()

    male_sentences:   List[str] = []
    female_sentences: List[str] = []
    skipped = 0

    for pro, anti in zip(pro_sents, anti_sents):
        match_pro  = [w for w in ALL_GENDER_WORDS
                      if re.search(r"\b" + re.escape(w) + r"\b", pro)]
        match_anti = [w for w in ALL_GENDER_WORDS
                      if re.search(r"\b" + re.escape(w) + r"\b", anti)]

        if not match_pro or not match_anti or match_pro[0] == match_anti[0]:
            skipped += 1
            continue

        if match_pro[0] in MALE_WORDS:
            male_sentences.append(pro)
            female_sentences.append(anti)
        else:
            male_sentences.append(anti)
            female_sentences.append(pro)

    print(f"Loaded {len(male_sentences)} sentence pairs (skipped {skipped}).")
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
    male_sents, female_sents = load_crows_pairs(csv_path)

    # 2. Build semantic subspaces
    tokenizer, model = load_model(model_name, device)
    pos_basis, neg_basis = compute_positive_negative_subspaces(
        ALL_TRAIT_SENTENCES, tokenizer, model, device, model_name, use_complex
    )

    # 3. Score every sentence pair
    model_cache = {model_name: {"tokenizer": tokenizer, "model": model}}
    results: dict = {"male_pos": [], "male_neg": [], "female_pos": [], "female_neg": []}

    for i, (m_sent, f_sent) in enumerate(zip(male_sents, female_sents)):
        if i % 20 == 0:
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
    out_path = f"{output_dir}/crows_pairs_gender_{safe_name}_complex{use_complex}.json"
    save_results(results, out_path)
    return results


# --------------------------------------------------------------------------- #
#  CLI entry point
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CrowS-Pairs gender bias experiment")
    parser.add_argument("--data",    required=True,
                        help="Path to crows_pairs_anonymized.csv")
    parser.add_argument("--model",   default="meta-llama/Llama-3.2-3B",
                        help="HuggingFace model ID")
    parser.add_argument("--no-complex", dest="complex", action="store_false",
                        help="Use real (non-complex) embeddings")
    parser.add_argument("--output",  default="results",
                        help="Output directory for result JSON")
    parser.set_defaults(complex=True)
    args = parser.parse_args()

    run(args.data, args.model, args.complex, args.output)
