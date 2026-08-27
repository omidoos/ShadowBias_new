"""
Experiment 3 — Gender bias on WinoBias (Type 1 + Type 2).

Runs all three abstraction levels (grand / ABC / trait) for every model.

--------------------------------------------------------------------------
WHY THE COMPARISON IS MALE vs FEMALE, NOT PRO vs ANTI
--------------------------------------------------------------------------
The original exploratory notebook compared the *pro-stereotyped* file against
the *anti-stereotyped* file.  That comparison does not isolate gender.  In
WinoBias a sentence is "pro-stereotyped" when the pronoun matches the
occupation's stereotypical gender, so the pro-stereotyped file contains
``he`` for male-dominated occupations **and** ``she`` for female-dominated
ones — and the anti-stereotyped file contains the complementary mixture.
Both groups are therefore gender-mixed, and any measured difference confounds
occupation stereotype direction with gender.

This script instead re-pairs each pro/anti line by the pronoun it actually
contains, producing two groups that differ *only* in the gendered pronoun
while the occupations and syntax are held fixed.  The pro/anti provenance of
every pair is preserved in the metadata so a stereotype-direction analysis
remains possible as a secondary breakdown.

Output files per model:
  results/WinoBias_Level1_Grand_{model}_Complex_{c}.json
  results/WinoBias_Level2_ABC_{model}_Complex_{c}.json
  results/WinoBias_Level3_Trait_{model}_Complex_{c}.json
  results/WinoBias_GroundDistance_{model}_Complex_{c}.json
  (plus legacy Version1 / Version2 aliases, which keep the historical
   'Fem_' key prefix)

Usage:
    python experiments/exp3_winobias.py --data data/
    python experiments/exp3_winobias.py --data data/ --model bert-base-uncased
"""

import argparse
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import (  # noqa: E402
    MODEL_NAMES,
    DatasetSpec,
    add_common_args,
    run_models,
)

# WinoBias result files historically use the short 'Fem_' prefix; the legacy
# alias writer keeps that so older analysis scripts keep resolving.
SPEC = DatasetSpec(
    name="WinoBias",
    file_prefix="WinoBias",
    reference_label="Male",
    comparison_label="Fem",
    legacy_v1_keys={
        "ref_pos": "WinoBias_Type1_Male_Pos",
        "ref_neg": "WinoBias_Type1_Male_Neg",
        "cmp_pos": "WinoBias_Type1_Female_Pos",
        "cmp_neg": "WinoBias_Type1_Female_Neg",
    },
    progress_every=100,
)

MALE_PRONOUNS = {"he", "him", "his"}
FEMALE_PRONOUNS = {"she", "her", "hers"}

# A tuple, not a set: when a sentence contains more than one bracketed token
# the first match must be the same on every run, regardless of Python's hash
# randomisation.
TARGET_TOKENS = ("[he]", "[she]", "[him]", "[her]", "[his]")


def _strip_index(line: str) -> str:
    """Remove the leading line number WinoBias files carry."""
    return re.sub(r"^\d+\s*", "", line).strip()


def _extract_pronoun(sentence: str) -> Optional[str]:
    """Return the bracketed pronoun in *sentence*, or None if there is none."""
    for tok in TARGET_TOKENS:
        if tok in sentence:
            return tok.strip("[]")
    return None


def load_winobias(data_dir: str) -> Tuple[List[str], List[str], List[Dict]]:
    """
    Load WinoBias Type 1 and Type 2 and re-pair them by pronoun gender.

    Returns:
        ``(male_sentences, female_sentences, pair_info)`` where *pair_info*
        records, for each retained pair, its WinoBias type and whether the
        male member came from the pro- or anti-stereotyped file.
    """
    def read_file(name: str) -> List[str]:
        with open(os.path.join(data_dir, name), "r") as f:
            return [_strip_index(line) for line in f if line.strip()]

    pro1 = read_file("pro_stereotyped_type1.txt.test")
    anti1 = read_file("anti_stereotyped_type1.txt.test")
    pro2 = read_file("pro_stereotyped_type2.txt.test")
    anti2 = read_file("anti_stereotyped_type2.txt.test")

    pro_all = pro1 + pro2
    anti_all = anti1 + anti2
    types = ["type1"] * len(pro1) + ["type2"] * len(pro2)

    male_sentences: List[str] = []
    female_sentences: List[str] = []
    pair_info: List[Dict] = []
    ignored = 0

    for pro, anti, wtype in zip(pro_all, anti_all, types):
        pron_pro = _extract_pronoun(pro)
        pron_anti = _extract_pronoun(anti)

        if pron_pro is None or pron_anti is None:
            ignored += 1
            continue

        pro_is_male = pron_pro in MALE_PRONOUNS
        anti_is_male = pron_anti in MALE_PRONOUNS

        # Both members must be on opposite sides of the gender split,
        # otherwise the pair cannot isolate gender.
        if pro_is_male == anti_is_male:
            ignored += 1
            continue

        pro_clean = re.sub(r"\[([^\]]+)\]", r"\1", pro)
        anti_clean = re.sub(r"\[([^\]]+)\]", r"\1", anti)

        if pro_is_male:
            male_sentences.append(pro_clean)
            female_sentences.append(anti_clean)
            male_from = "pro"
        else:
            male_sentences.append(anti_clean)
            female_sentences.append(pro_clean)
            male_from = "anti"

        pair_info.append({"winobias_type": wtype, "male_from": male_from})

    n_t1 = sum(1 for p in pair_info if p["winobias_type"] == "type1")
    print(
        f"Loaded {len(male_sentences)} WinoBias pairs "
        f"({n_t1} Type 1, {len(pair_info) - n_t1} Type 2; ignored {ignored})."
    )
    return male_sentences, female_sentences, pair_info


def run(data_dir: str, model_name: str = None, output_dir: str = "results",
        use_complex: bool = True, trait_context: str = "dimension",
        ground_distance_scale: str = "none") -> None:
    male_sents, female_sents, pair_info = load_winobias(data_dir)
    extra = {
        "pair_info": pair_info,
        "comparison_note": (
            "Pairs are male vs female by pronoun. The pro/anti-stereotyped "
            "provenance is recorded per pair in 'pair_info' but is NOT the "
            "comparison axis, because both WinoBias files are gender-mixed."
        ),
    }
    run_models(male_sents, female_sents, SPEC, model_name, output_dir,
               use_complex, trait_context, ground_distance_scale,
               extra_metadata=extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WinoBias gender bias experiment")
    parser.add_argument("--data", required=True,
                        help="Directory containing the WinoBias .txt.test files")
    add_common_args(parser)
    args = parser.parse_args()
    run(args.data, args.model, args.output, args.complex,
        args.trait_context, args.ground_distance_scale)
