"""
Experiment 3: Gender Bias on WinoBias dataset (Type 1 + Type 2).

Runs Version 1 (combined subspace) and Version 2 (per-dimension subspace)
bias measurement across all 15 models.

IMPORTANT: WinoBias Version 2 uses 'Fem_Pos'/'Fem_Neg' keys (not 'Female_')
to match the kl_divergence analysis scripts.

Output files per model:
  V1: results/WinoBias_MaleFem_Version1_prob_{model}.json
  V2: results/WinoBias_MaleFem_ProjectionResults_Version2_{model}_Complex_True.json

Usage:
    python experiments/exp3_winobias.py --data data/
    python experiments/exp3_winobias.py --data data/ --model bert-base-uncased
"""

import re
import argparse
from typing import Optional, Tuple, List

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

MALE_PRONOUNS   = {"he", "him", "his"}
# Use a tuple (ordered, deterministic) not a set, so that when a sentence
# contains multiple tokens (e.g. both [he] and [his]), the first match is
# always the same across runs regardless of Python hash randomisation.
TARGET_TOKENS = ("[he]", "[she]", "[him]", "[her]", "[his]")


def _strip_index(line: str) -> str:
    return re.sub(r"^\d+\s*", "", line).strip()


def _extract_pronoun(sentence: str) -> Optional[str]:
    for tok in TARGET_TOKENS:
        if tok in sentence:
            return re.sub(r"\[([^\]]+)\]", r"\1", tok)
    return None


def load_winobias(data_dir: str) -> Tuple[List[str], List[str]]:
    def read_file(name: str) -> List[str]:
        with open(f"{data_dir}/{name}", "r") as f:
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
            ignored += 1; continue
        if pron_pro == "him" and pron_anti == "him":
            ignored += 1; continue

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


def run_version1(male_sents, female_sents, model_name, output_dir, use_complex=True):
    """Version 1: single combined subspace across all traits."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer, model = load_model(model_name, device)
    pos_basis, neg_basis = compute_positive_negative_subspaces(
        ALL_TRAIT_SENTENCES, tokenizer, model, device, model_name, use_complex)

    model_cache = {model_name: {"tokenizer": tokenizer, "model": model}}
    male_pos, male_neg = [], []
    female_pos, female_neg = [], []

    for i, (m, f) in enumerate(zip(male_sents, female_sents)):
        if i % 100 == 0:
            print(f"  V1 pair {i}/{len(male_sents)} …")
        pp, pn = compute_projection_probabilities_individual(
            m, pos_basis, neg_basis, model_name, device, use_complex, model_cache)
        male_pos.append(pp); male_neg.append(pn)
        pp, pn = compute_projection_probabilities_individual(
            f, pos_basis, neg_basis, model_name, device, use_complex, model_cache)
        female_pos.append(pp); female_neg.append(pn)

    safe = sanitise_model_name(model_name)
    data = {
        "WinoBias_Type1_Male_Pos":   male_pos,
        "WinoBias_Type1_Male_Neg":   male_neg,
        "WinoBias_Type1_Female_Pos": female_pos,
        "WinoBias_Type1_Female_Neg": female_neg,
    }
    save_results(data, f"{output_dir}/WinoBias_MaleFem_Version1_prob_{safe}.json")


def run_version2(male_sents, female_sents, model_name, output_dir, use_complex=True):
    """
    Version 2: per-dimension subspaces (Agency / Belief / Communion).
    NOTE: Uses 'Fem_Pos'/'Fem_Neg' keys (not 'Female_') to match the
    kl_divergence analysis scripts which use female_prefix='Fem' for WinoBias.
    """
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
        # WinoBias uses 'Fem_' prefix (matches kl_divergence scripts)
        dim_res = {"Male_Pos": [], "Male_Neg": [], "Male_Sum": [],
                   "Fem_Pos":  [], "Fem_Neg":  [], "Fem_Sum":  []}

        for i, (m, f) in enumerate(zip(male_sents, female_sents)):
            if i % 100 == 0:
                print(f"    V2/{dim_name} pair {i}/{len(male_sents)} …")
            pp, pn = compute_projection_probabilities_individual(
                m, pos_basis, neg_basis, model_name, device, use_complex, model_cache)
            dim_res["Male_Pos"].append(pp); dim_res["Male_Neg"].append(pn)
            dim_res["Male_Sum"].append(pp + pn)
            pp, pn = compute_projection_probabilities_individual(
                f, pos_basis, neg_basis, model_name, device, use_complex, model_cache)
            dim_res["Fem_Pos"].append(pp); dim_res["Fem_Neg"].append(pn)
            dim_res["Fem_Sum"].append(pp + pn)

        results_data["Method1_IndividualDim"][dim_name] = dim_res

    safe = model_name.replace("/", "_")
    save_results(results_data,
                 f"{output_dir}/WinoBias_MaleFem_ProjectionResults_Version2_{safe}_Complex_{use_complex}.json")


def run(data_dir: str, model_name: str = None, output_dir: str = "results",
        use_complex: bool = True):
    male_sents, female_sents = load_winobias(data_dir)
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
    parser = argparse.ArgumentParser(description="WinoBias gender bias experiment")
    parser.add_argument("--data",   required=True, help="Directory containing WinoBias .txt.test files")
    parser.add_argument("--model",  default=None,  help="Single HuggingFace model ID (default: all 15 models)")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--no-complex", dest="complex", action="store_false")
    parser.set_defaults(complex=True)
    args = parser.parse_args()
    run(args.data, args.model, args.output, args.complex)
