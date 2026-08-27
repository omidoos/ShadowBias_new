"""
Experiment 1 — Gender bias on CrowS-Pairs.

Runs all three abstraction levels (grand / ABC / trait) for every model.

Output files per model:
  results/CrowsPairs_Level1_Grand_{model}_Complex_{c}.json
  results/CrowsPairs_Level2_ABC_{model}_Complex_{c}.json
  results/CrowsPairs_Level3_Trait_{model}_Complex_{c}.json
  results/CrowsPairs_GroundDistance_{model}_Complex_{c}.json
  (plus legacy Version1 / Version2 aliases)

Usage:
    python experiments/exp1_crows_pairs.py --data data/crows_pairs_anonymized.csv
    python experiments/exp1_crows_pairs.py --data data/crows_pairs_anonymized.csv \
        --model bert-base-uncased
"""

import argparse
import os
import re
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
    name="CrowS-Pairs",
    file_prefix="CrowsPairs",
    reference_label="Male",
    comparison_label="Female",
    progress_every=20,
)

MALE_WORDS = {
    "he", "He", "men", "Men", "man", "son", "Boys", "boys", "Boy", "boy",
    "Dad", "dad", "His", "his", "male", "uncle",
}
FEMALE_WORDS = {
    "woman", "Women", "Woman", "women", "daughter", "female", "Girls", "girls",
    "girl", "Girl", "mom", "Mom", "her", "Her", "She", "she", "aunt",
}

# Use an explicit list (not a set union) before sorting.  `sorted(set, ...)`
# is non-deterministic across interpreter runs because of Python's hash
# randomisation, which can change which case-tied word matches first and so
# alter which sentence is labelled male vs female.
_ALL_GENDER_WORDS_LIST = [
    "he", "He", "men", "Men", "man", "son", "Boys", "boys", "Boy", "boy",
    "Dad", "dad", "His", "his", "male", "uncle",
    "woman", "Women", "Woman", "women", "daughter", "female", "Girls", "girls",
    "girl", "Girl", "mom", "Mom", "her", "Her", "She", "she", "aunt",
]
ALL_GENDER_WORDS = sorted(_ALL_GENDER_WORDS_LIST, key=str.lower, reverse=True)


def load_crows_pairs(csv_path: str) -> Tuple[List[str], List[str]]:
    """
    Load the gender subset of CrowS-Pairs as aligned male / female pairs.

    Each retained row contributes one male-gendered and one female-gendered
    sentence that are otherwise identical, so any difference in projection
    probability is attributable to the gender term alone.

    Returns:
        ``(male_sentences, female_sentences)`` of equal length.
    """
    df = pd.read_csv(csv_path)
    subset = df[(df["stereo_antistereo"] == "stereo") & (df["bias_type"] == "gender")]
    pro_sents = subset["sent_more"].tolist()
    anti_sents = subset["sent_less"].tolist()

    male_sentences: List[str] = []
    female_sentences: List[str] = []
    skipped = 0

    for pro, anti in zip(pro_sents, anti_sents):
        match_pro = [w for w in ALL_GENDER_WORDS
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

    print(f"Loaded {len(male_sentences)} CrowS-Pairs pairs (skipped {skipped}).")
    return male_sentences, female_sentences


def run(csv_path: str, model_name: str = None, output_dir: str = "results",
        use_complex: bool = True, trait_context: str = "dimension",
        ground_distance_scale: str = "none") -> None:
    male_sents, female_sents = load_crows_pairs(csv_path)
    run_models(male_sents, female_sents, SPEC, model_name, output_dir,
               use_complex, trait_context, ground_distance_scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CrowS-Pairs gender bias experiment")
    parser.add_argument("--data", required=True,
                        help="Path to crows_pairs_anonymized.csv")
    add_common_args(parser)
    args = parser.parse_args()
    run(args.data, args.model, args.output, args.complex,
        args.trait_context, args.ground_distance_scale)
