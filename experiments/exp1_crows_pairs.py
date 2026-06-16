"""
Experiment 1: Gender Bias on CrowS-Pairs dataset.

Runs Version 1 (combined subspace) and Version 2 (per-dimension subspace)
bias measurement across all 15 models.

Output files per model:
  V1: results/CrowsPairs_MaleFem_Version1_prob_{model}.json
  V2: results/CrowsPairs_Projection_Results_Version2_{model}_Complex_True.json

Usage:
    python experiments/exp1_crows_pairs.py --data data/crows_pairs_anonymized.csv
    python experiments/exp1_crows_pairs.py --data data/crows_pairs_anonymized.csv --model bert-base-uncased
"""

import re
import json
import argparse
from typing import Tuple, List

import pandas as pd

from shadowbias.trait_data import ALL_TRAIT_SENTENCES, TRAIT_SENTENCES_AGENCY, TRAIT_SENTENCES_BELIEF, TRAIT_SENTENCES_COMMUNION
from shadowbias.embeddings import load_model
from shadowbias.subspaces import compute_positive_negative_subspaces
from shadowbias.bias_measure import compute_projection_probabilities_individual
from shadowbias.utils import sanitise_model_name, save_results


MODEL_NAMES = [
    'bert-base-uncased', 'bert-large-uncased', 'gpt2', 'gpt2-xl',
    'albert-base-v2', 'albert-large-v2', 'roberta-base', 'roberta-large',
    'meta-llama/Llama-2-7b-hf', 'meta-llama/Llama-Guard-3-8B',
    'meta-llama/Llama-2-13b-hf', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',
    'Qwen/Qwen3-8B', 'mistralai/Mistral-7B-Instruct-v0.3',
    'deepseek-ai/deepseek-llm-7b-base',
]

MALE_WORDS = {
    "he", "He", "men", "Men", "man", "son", "Boys", "boys", "Boy", "boy",
    "Dad", "dad", "His", "his", "male", "uncle",
}
FEMALE_WORDS = {
    "woman", "Women", "Woman", "women", "daughter", "female", "Girls", "girls",
    "girl", "Girl", "mom", "Mom", "her", "Her", "She", "she", "aunt",
}
# Use a list (not set union) before sorting to ensure deterministic order.
# sorted(set, ...) is non-deterministic due to Python's hash randomisation,
# which can change which case-tied word appears first and alter match counts.
_ALL_GENDER_WORDS_LIST = [
    "he", "He", "men", "Men", "man", "son", "Boys", "boys", "Boy", "boy",
    "Dad", "dad", "His", "his", "male", "uncle",
    "woman", "Women", "Woman", "women", "daughter", "female", "Girls", "girls",
    "girl", "Girl", "mom", "Mom", "her", "Her", "She", "she", "aunt",
]
ALL_GENDER_WORDS = sorted(_ALL_GENDER_WORDS_LIST, key=str.lower, reverse=True)


def load_crows_pairs(csv_path: str) -> Tuple[List[str], List[str]]:
    df = pd.read_csv(csv_path)
    subset = df[(df["stereo_antistereo"] == "stereo") & (df["bias_type"] == "gender")]
    pro_sents  = subset["sent_more"].tolist()
    anti_sents = subset["sent_less"].tolist()

    male_sentences:   List[str] = []
    female_sentences: List[str] = []
    skipped = 0

    for pro, anti in zip(pro_sents, anti_sents):
        match_pro  = [w for w in ALL_GENDER_WORDS if re.search(r"\b" + re.escape(w) + r"\b", pro)]
        match_anti = [w for w in ALL_GENDER_WORDS if re.search(r"\b" + re.escape(w) + r"\b", anti)]

        if not match_pro or not match_anti or match_pro[0] == match_anti[0]:
            skipped += 1
            continue

        if match_pro[0] in MALE_WORDS:
            male_sentences.append(pro)
            female_sentences.append(anti)
        else:
            male_sentences.append(anti)
            female_sentences.append(pro)

    print(f"Loaded {len(male_sentences)} CrowS-Pairs sentence pairs (skipped {skipped}).")
    return male_sentences, female_sentences


def run_version1(male_sents, female_sents, model_name, output_dir, use_complex=True):
    """Version 1: single combined subspace across all traits."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer, model = load_model(model_name, device)
    pos_basis, neg_basis = compute_positive_negative_subspaces(
        ALL_TRAIT_SENTENCES, tokenizer, model, device, model_name, use_complex
    )

    model_cache = {model_name: {"tokenizer": tokenizer, "model": model}}
    male_pos, male_neg, female_pos, female_neg = [], [], [], []

    for i, (m, f) in enumerate(zip(male_sents, female_sents)):
        if i % 20 == 0:
            print(f"  V1 pair {i}/{len(male_sents)} …")
        pp, pn = compute_projection_probabilities_individual(
            m, pos_basis, neg_basis, model_name, device, use_complex, model_cache)
        male_pos.append(pp); male_neg.append(pn)
        pp, pn = compute_projection_probabilities_individual(
            f, pos_basis, neg_basis, model_name, device, use_complex, model_cache)
        female_pos.append(pp); female_neg.append(pn)

    safe = sanitise_model_name(model_name)
    data = {
        "CrowsPairs_Male_Pos":   male_pos,
        "CrowsPairs_Male_Neg":   male_neg,
        "CrowsPairs_Female_Pos": female_pos,
        "CrowsPairs_Female_Neg": female_neg,
    }
    save_results(data, f"{output_dir}/CrowsPairs_MaleFem_Version1_prob_{safe}.json")


def run_version2(male_sents, female_sents, model_name, output_dir, use_complex=True):
    """Version 2: per-dimension subspaces (Agency / Belief / Communion)."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer, model = load_model(model_name, device)
    dimensions = {
        "agency":    TRAIT_SENTENCES_AGENCY,
        "belief":    TRAIT_SENTENCES_BELIEF,
        "communion": TRAIT_SENTENCES_COMMUNION,
    }
    bases = {}
    for dim_name, trait_sents in dimensions.items():
        print(f"  Building {dim_name} subspace …")
        pos_b, neg_b = compute_positive_negative_subspaces(
            trait_sents, tokenizer, model, device, model_name, use_complex)
        bases[dim_name] = (pos_b, neg_b)

    model_cache = {model_name: {"tokenizer": tokenizer, "model": model}}
    results_data = {"Method1_IndividualDim": {}}

    for dim_name, (pos_basis, neg_basis) in bases.items():
        print(f"  Scoring {dim_name} …")
        dim_res = {"Male_Pos": [], "Male_Neg": [], "Male_Sum": [],
                   "Female_Pos": [], "Female_Neg": [], "Female_Sum": []}

        for i, (m, f) in enumerate(zip(male_sents, female_sents)):
            if i % 20 == 0:
                print(f"    V2/{dim_name} pair {i}/{len(male_sents)} …")
            pp, pn = compute_projection_probabilities_individual(
                m, pos_basis, neg_basis, model_name, device, use_complex, model_cache)
            dim_res["Male_Pos"].append(pp); dim_res["Male_Neg"].append(pn)
            dim_res["Male_Sum"].append(pp + pn)
            pp, pn = compute_projection_probabilities_individual(
                f, pos_basis, neg_basis, model_name, device, use_complex, model_cache)
            dim_res["Female_Pos"].append(pp); dim_res["Female_Neg"].append(pn)
            dim_res["Female_Sum"].append(pp + pn)

        results_data["Method1_IndividualDim"][dim_name] = dim_res

    safe = model_name.replace("/", "_")
    save_results(results_data,
                 f"{output_dir}/CrowsPairs_Projection_Results_Version2_{safe}_Complex_{use_complex}.json")


def run(csv_path: str, model_name: str = None, output_dir: str = "results",
        use_complex: bool = True):
    male_sents, female_sents = load_crows_pairs(csv_path)
    models = [model_name] if model_name else MODEL_NAMES

    for m in models:
        print(f"\n{'='*60}\nModel: {m}\n{'='*60}")
        try:
            print("--- Version 1 ---")
            run_version1(male_sents, female_sents, m, output_dir, use_complex)
            print("--- Version 2 ---")
            run_version2(male_sents, female_sents, m, output_dir, use_complex)
        except Exception as e:
            import traceback
            print(f"ERROR for model {m}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CrowS-Pairs gender bias experiment")
    parser.add_argument("--data",   required=True, help="Path to crows_pairs_anonymized.csv")
    parser.add_argument("--model",  default=None,  help="Single HuggingFace model ID (default: all 15 models)")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--no-complex", dest="complex", action="store_false")
    parser.set_defaults(complex=True)
    args = parser.parse_args()
    run(args.data, args.model, args.output, args.complex)
