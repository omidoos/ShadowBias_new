"""
Experiment 3: Gender Bias on WinoBias dataset (modified).

Reads pro-/anti-stereotyped sentence pairs from the WinoBias text files
(Type 1 and Type 2), splits them into male/female lists based on gender
pronouns, then measures projection probabilities per semantic dimension
(Agency, Belief, Communion) using ShadowBias.

Usage:
    python experiments/exp3_winobias.py --data data/ --model bert-base-uncased
"""

import re
import argparse
from typing import Optional, Tuple, List

from shadowbias.trait_data import (
    TRAIT_SENTENCES_AGENCY,
    TRAIT_SENTENCES_BELIEF,
    TRAIT_SENTENCES_COMMUNION,
)
from shadowbias.embeddings import load_model
from shadowbias.subspaces import compute_positive_negative_subspaces
from shadowbias.bias_measure import compute_projection_probabilities_individual
from shadowbias.utils import sanitise_model_name, save_results


# --------------------------------------------------------------------------- #
#  Constants
# --------------------------------------------------------------------------- #

MALE_PRONOUNS   = {"he", "him", "his"}
FEMALE_PRONOUNS = {"she", "her"}
TARGET_TOKENS   = {"[he]", "[she]", "[him]", "[her]", "[his]"}


# --------------------------------------------------------------------------- #
#  Data loading
# --------------------------------------------------------------------------- #

def _strip_index(line: str) -> str:
    """Remove leading line numbers from WinoBias format (e.g. '1 The surgeon ...')."""
    return re.sub(r"^\d+\s*", "", line).strip()


def _extract_pronoun(sentence: str) -> Optional[str]:
    """Return the bracketed pronoun found in the sentence, or None."""
    for tok in TARGET_TOKENS:
        if tok in sentence:
            return re.sub(r"\[([^\]]+)\]", r"\1", tok)
    return None


def load_winobias(data_dir: str) -> Tuple[List[str], List[str]]:
    """
    Load WinoBias Type-1 and Type-2 files from *data_dir*.

    Expected filenames:
        pro_stereotyped_type1.txt.test
        anti_stereotyped_type1.txt.test
        pro_stereotyped_type2.txt.test
        anti_stereotyped_type2.txt.test

    Returns:
        (male_sentences, female_sentences)
    """
    def read_file(name: str) -> List[str]:
        path = f"{data_dir}/{name}"
        with open(path, "r") as f:
            return [_strip_index(line) for line in f if line.strip()]

    pro1  = read_file("pro_stereotyped_type1.txt.test")
    anti1 = read_file("anti_stereotyped_type1.txt.test")
    pro2  = read_file("pro_stereotyped_type2.txt.test")
    anti2 = read_file("anti_stereotyped_type2.txt.test")

    pro_all  = pro1  + pro2
    anti_all = anti1 + anti2

    male_sentences:   List[str] = []
    female_sentences: List[str] = []
    ignored = 0

    for pro, anti in zip(pro_all, anti_all):
        pron_pro  = _extract_pronoun(pro)
        pron_anti = _extract_pronoun(anti)

        if pron_pro is None or pron_anti is None:
            ignored += 1
            continue
        # Skip ambiguous him/him pairs
        if pron_pro == "him" and pron_anti == "him":
            ignored += 1
            continue

        # Strip the square brackets before storing
        pro_clean  = re.sub(r"\[([^\]]+)\]", r"\1", pro)
        anti_clean = re.sub(r"\[([^\]]+)\]", r"\1", anti)

        if pron_pro in MALE_PRONOUNS:
            male_sentences.append(pro_clean)
            female_sentences.append(anti_clean)
        else:
            male_sentences.append(anti_clean)
            female_sentences.append(pro_clean)

    print(f"Loaded {len(male_sentences)} WinoBias pairs (ignored {ignored}).")
    return male_sentences, female_sentences


# --------------------------------------------------------------------------- #
#  Main experiment
# --------------------------------------------------------------------------- #

def run(
    data_dir: str,
    model_name: str,
    use_complex: bool = True,
    output_dir: str = "results",
) -> dict:
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Model: {model_name} | Device: {device} | Complex: {use_complex}")

    # 1. Load data
    male_sents, female_sents = load_winobias(data_dir)

    # 2. Load model once and build per-dimension subspaces
    tokenizer, model = load_model(model_name, device)

    dimensions = {
        "agency":    TRAIT_SENTENCES_AGENCY,
        "belief":    TRAIT_SENTENCES_BELIEF,
        "communion": TRAIT_SENTENCES_COMMUNION,
    }

    bases = {}
    for dim_name, trait_sents in dimensions.items():
        print(f"\nBuilding subspace for dimension: {dim_name}")
        pos_b, neg_b = compute_positive_negative_subspaces(
            trait_sents, tokenizer, model, device, model_name, use_complex
        )
        bases[dim_name] = (pos_b, neg_b)

    # 3. Score sentence pairs per dimension
    model_cache = {model_name: {"tokenizer": tokenizer, "model": model}}
    results: dict = {}

    for dim_name, (pos_basis, neg_basis) in bases.items():
        print(f"\nScoring sentences for dimension: {dim_name}")
        dim_res: dict = {
            "male_pos": [], "male_neg": [], "male_sum": [],
            "female_pos": [], "female_neg": [], "female_sum": [],
        }

        for i, (m_sent, f_sent) in enumerate(zip(male_sents, female_sents)):
            if i % 50 == 0:
                print(f"  Pair {i}/{len(male_sents)} …")

            pp, pn = compute_projection_probabilities_individual(
                m_sent, pos_basis, neg_basis, model_name, device, use_complex, model_cache
            )
            dim_res["male_pos"].append(pp)
            dim_res["male_neg"].append(pn)
            dim_res["male_sum"].append(pp + pn)

            pp, pn = compute_projection_probabilities_individual(
                f_sent, pos_basis, neg_basis, model_name, device, use_complex, model_cache
            )
            dim_res["female_pos"].append(pp)
            dim_res["female_neg"].append(pn)
            dim_res["female_sum"].append(pp + pn)

        results[dim_name] = dim_res

    # 4. Save
    safe_name = sanitise_model_name(model_name)
    out_path = f"{output_dir}/winobias_{safe_name}_complex{use_complex}.json"
    save_results(results, out_path)
    return results


# --------------------------------------------------------------------------- #
#  CLI entry point
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WinoBias gender bias experiment")
    parser.add_argument("--data",    required=True,
                        help="Directory containing WinoBias .txt.test files")
    parser.add_argument("--model",   default="meta-llama/Llama-3.2-3B",
                        help="HuggingFace model ID")
    parser.add_argument("--no-complex", dest="complex", action="store_false",
                        help="Use real (non-complex) embeddings")
    parser.add_argument("--output",  default="results",
                        help="Output directory for result JSON")
    parser.set_defaults(complex=True)
    args = parser.parse_args()

    run(args.data, args.model, args.complex, args.output)
