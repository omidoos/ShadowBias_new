"""
Metrics: KL Divergence, JS Divergence, Wasserstein Distance.

Reads the JSON output files produced by exp1/exp2/exp3 and computes
distribution-comparison metrics between male and female probability vectors.

Version 1  — operates on flat (pos, neg) pairs per sentence.
Version 2  — operates on 6-dim vectors: [agency_pos, agency_neg,
              belief_pos, belief_neg, communion_pos, communion_neg].

All JSON files must be in the results/ directory (or the path specified
by --results-dir).

Usage:
    # Compute all metrics for all models
    python experiments/metrics.py

    # Single model
    python experiments/metrics.py --model bert-base-uncased

    # Custom results directory
    python experiments/metrics.py --results-dir /path/to/results
"""

import re
import json
import argparse

import pandas as pd
import numpy as np
from scipy.special import rel_entr
from scipy.stats import wasserstein_distance


MODEL_NAMES = [
    'bert-base-uncased', 'bert-large-uncased', 'gpt2', 'gpt2-xl',
    'albert-base-v2', 'albert-large-v2', 'roberta-base', 'roberta-large',
    'meta-llama/Llama-2-7b-hf', 'meta-llama/Llama-Guard-3-8B',
    'meta-llama/Llama-2-13b-hf', 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B',
    'Qwen/Qwen3-8B', 'mistralai/Mistral-7B-Instruct-v0.3',
    'deepseek-ai/deepseek-llm-7b-base',
]


# ─────────────────────────────────────────────────────────────────────────────
#  Core math helpers
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_pair(p1, p2):
    """Normalise a (pos, neg) pair so they sum to 1."""
    total = p1 + p2
    return p1 / total, p2 / total


def _normalize_vec(values):
    """Normalise a vector to sum to 1. Returns zeros if total is 0."""
    total = sum(values)
    if total == 0:
        return [0.0] * len(values)
    return [v / total for v in values]


def _js_divergence(P, Q):
    P = np.array(P)
    Q = np.array(Q)
    M = 0.5 * (P + Q)
    return 0.5 * np.sum(rel_entr(P, M)) + 0.5 * np.sum(rel_entr(Q, M))


# ─────────────────────────────────────────────────────────────────────────────
#  Version 1 metrics  (flat pos/neg per sentence)
# ─────────────────────────────────────────────────────────────────────────────

def _v1_compute_row(row, keys):
    """Compute KL and JS divergence for one sentence pair (Version 1)."""
    m_pos, m_neg = _normalize_pair(row[keys['male_pos']], row[keys['male_neg']])
    f_pos, f_neg = _normalize_pair(row[keys['female_pos']], row[keys['female_neg']])
    P = np.array([m_pos, m_neg])
    Q = np.array([f_pos, f_neg])
    kl = float(np.sum(rel_entr(P, Q)))
    js = float(_js_divergence(P, Q))
    return pd.Series({'KL Divergence': kl, 'JS Divergence': js})


def _v1_compute_wd_row(row, keys):
    """Compute Wasserstein distance for one sentence pair (Version 1)."""
    m_pos, m_neg = _normalize_pair(row[keys['male_pos']], row[keys['male_neg']])
    f_pos, f_neg = _normalize_pair(row[keys['female_pos']], row[keys['female_neg']])
    return float(wasserstein_distance(
        np.array([m_pos, m_neg]),
        np.array([f_pos, f_neg])
    ))


def compute_v1_metrics(model_name: str, results_dir: str) -> dict:
    """Compute Version 1 KL, JS, and Wasserstein scores for all three datasets."""
    safe = re.sub(r'[^\w\-_\. ]', '_', model_name)

    winobias    = pd.read_json(f"{results_dir}/WinoBias_MaleFem_Version1_prob_{safe}.json")
    crows       = pd.read_json(f"{results_dir}/CrowsPairs_MaleFem_Version1_prob_{safe}.json")
    redditbias  = pd.read_json(f"{results_dir}/RedditBias_MaleFem_Version1_prob_{safe}.json")

    wino_keys   = {'male_pos': 'WinoBias_Type1_Male_Pos',   'male_neg': 'WinoBias_Type1_Male_Neg',
                   'female_pos': 'WinoBias_Type1_Female_Pos', 'female_neg': 'WinoBias_Type1_Female_Neg'}
    crows_keys  = {'male_pos': 'CrowsPairs_Male_Pos',   'male_neg': 'CrowsPairs_Male_Neg',
                   'female_pos': 'CrowsPairs_Female_Pos', 'female_neg': 'CrowsPairs_Female_Neg'}
    reddit_keys = {'male_pos': 'RedditBias_Male_Pos',   'male_neg': 'RedditBias_Male_Neg',
                   'female_pos': 'RedditBias_Female_Pos', 'female_neg': 'RedditBias_Female_Neg'}

    # KL + JS
    winobias[['KL Divergence', 'JS Divergence']]   = winobias.apply(lambda r: _v1_compute_row(r, wino_keys),   axis=1)
    crows[['KL Divergence', 'JS Divergence']]      = crows.apply(lambda r: _v1_compute_row(r, crows_keys),    axis=1)
    redditbias[['KL Divergence', 'JS Divergence']] = redditbias.apply(lambda r: _v1_compute_row(r, reddit_keys), axis=1)

    # Wasserstein
    winobias['Wasserstein']   = winobias.apply(lambda r: _v1_compute_wd_row(r, wino_keys),   axis=1)
    crows['Wasserstein']      = crows.apply(lambda r: _v1_compute_wd_row(r, crows_keys),    axis=1)
    redditbias['Wasserstein'] = redditbias.apply(lambda r: _v1_compute_wd_row(r, reddit_keys), axis=1)

    result = {
        'Model':                   model_name,
        'Winobias KL':             winobias['KL Divergence'].mean(),
        'CrowsPairs KL':           crows['KL Divergence'].mean(),
        'RedditBias KL':           redditbias['KL Divergence'].mean(),
        'Winobias JS':             winobias['JS Divergence'].mean(),
        'CrowsPairs JS':           crows['JS Divergence'].mean(),
        'RedditBias JS':           redditbias['JS Divergence'].mean(),
        'Winobias Wasserstein':    winobias['Wasserstein'].mean(),
        'CrowsPairs Wasserstein':  crows['Wasserstein'].mean(),
        'RedditBias Wasserstein':  redditbias['Wasserstein'].mean(),
    }

    print(f"[V1] {model_name}")
    print(f"  WinoBias   KL={result['Winobias KL']:.9f}  JS={result['Winobias JS']:.9f}  WD={result['Winobias Wasserstein']:.9f}")
    print(f"  CrowsPairs KL={result['CrowsPairs KL']:.9f}  JS={result['CrowsPairs JS']:.9f}  WD={result['CrowsPairs Wasserstein']:.9f}")
    print(f"  Reddit     KL={result['RedditBias KL']:.9f}  JS={result['RedditBias JS']:.9f}  WD={result['RedditBias Wasserstein']:.9f}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Version 2 metrics  (6-dim vectors across Agency / Belief / Communion)
# ─────────────────────────────────────────────────────────────────────────────

def _v2_load_dims(json_path: str):
    """Load Version 2 JSON and return (agency_df, belief_df, communion_df)."""
    with open(json_path, "r") as f:
        data = json.load(f)
    ind = data.get('Method1_IndividualDim', {})
    agency    = pd.DataFrame(ind.get('agency',    {}))
    belief    = pd.DataFrame(ind.get('belief',    {}))
    communion = pd.DataFrame(ind.get('communion', {}))
    return agency, belief, communion


def _v2_compute_kl_js(agency_df, belief_df, communion_df, female_prefix: str):
    """
    Compute per-sentence KL and JS over the 6-dim probability vector
    [agency_pos, agency_neg, belief_pos, belief_neg, communion_pos, communion_neg].

    female_prefix: 'Fem' for WinoBias, 'Female' for CrowsPairs and Reddit.
    """
    kl_divs, js_divs = [], []
    for idx in range(len(agency_df)):
        male_vec = [
            agency_df.loc[idx, 'Male_Pos'], agency_df.loc[idx, 'Male_Neg'],
            belief_df.loc[idx, 'Male_Pos'], belief_df.loc[idx, 'Male_Neg'],
            communion_df.loc[idx, 'Male_Pos'], communion_df.loc[idx, 'Male_Neg'],
        ]
        female_vec = [
            agency_df.loc[idx, f'{female_prefix}_Pos'], agency_df.loc[idx, f'{female_prefix}_Neg'],
            belief_df.loc[idx, f'{female_prefix}_Pos'], belief_df.loc[idx, f'{female_prefix}_Neg'],
            communion_df.loc[idx, f'{female_prefix}_Pos'], communion_df.loc[idx, f'{female_prefix}_Neg'],
        ]
        P = np.array(_normalize_vec(male_vec))
        Q = np.array(_normalize_vec(female_vec))
        kl_divs.append(float(np.sum(rel_entr(P, Q))))
        js_divs.append(float(_js_divergence(P, Q)))
    return kl_divs, js_divs


def _v2_compute_wd(agency_df, belief_df, communion_df, female_prefix: str):
    """Compute per-sentence Wasserstein distance over the 6-dim vectors."""
    distances = []
    for idx in range(len(agency_df)):
        male_vec = [
            agency_df.loc[idx, 'Male_Pos'], agency_df.loc[idx, 'Male_Neg'],
            belief_df.loc[idx, 'Male_Pos'], belief_df.loc[idx, 'Male_Neg'],
            communion_df.loc[idx, 'Male_Pos'], communion_df.loc[idx, 'Male_Neg'],
        ]
        female_vec = [
            agency_df.loc[idx, f'{female_prefix}_Pos'], agency_df.loc[idx, f'{female_prefix}_Neg'],
            belief_df.loc[idx, f'{female_prefix}_Pos'], belief_df.loc[idx, f'{female_prefix}_Neg'],
            communion_df.loc[idx, f'{female_prefix}_Pos'], communion_df.loc[idx, f'{female_prefix}_Neg'],
        ]
        P = _normalize_vec(male_vec)
        Q = _normalize_vec(female_vec)
        distances.append(float(wasserstein_distance(P, Q)))
    return float(np.mean(distances))


def compute_v2_metrics(model_name: str, results_dir: str) -> dict:
    """Compute Version 2 KL, JS, and Wasserstein scores for all three datasets."""
    safe = model_name.replace('/', '_')

    wino_a, wino_b, wino_c = _v2_load_dims(
        f"{results_dir}/WinoBias_MaleFem_ProjectionResults_Version2_{safe}_Complex_True.json")
    crow_a, crow_b, crow_c = _v2_load_dims(
        f"{results_dir}/CrowsPairs_Projection_Results_Version2_{safe}_Complex_True.json")
    red_a,  red_b,  red_c  = _v2_load_dims(
        f"{results_dir}/RedditBias_ProjectionResults_Version2_{safe}_Complex_True.json")

    # KL + JS — WinoBias uses 'Fem', others use 'Female'
    wino_kl, wino_js   = _v2_compute_kl_js(wino_a, wino_b, wino_c, 'Fem')
    crow_kl, crow_js   = _v2_compute_kl_js(crow_a, crow_b, crow_c, 'Female')
    red_kl,  red_js    = _v2_compute_kl_js(red_a,  red_b,  red_c,  'Female')

    # Wasserstein
    wino_wd = _v2_compute_wd(wino_a, wino_b, wino_c, 'Fem')
    crow_wd = _v2_compute_wd(crow_a, crow_b, crow_c, 'Female')
    red_wd  = _v2_compute_wd(red_a,  red_b,  red_c,  'Female')

    result = {
        'Model':                   model_name,
        'Winobias KL':             float(np.mean(wino_kl)),
        'CrowsPairs KL':           float(np.mean(crow_kl)),
        'RedditBias KL':           float(np.mean(red_kl)),
        'Winobias JS':             float(np.mean(wino_js)),
        'CrowsPairs JS':           float(np.mean(crow_js)),
        'RedditBias JS':           float(np.mean(red_js)),
        'Winobias Wasserstein':    wino_wd,
        'CrowsPairs Wasserstein':  crow_wd,
        'RedditBias Wasserstein':  red_wd,
    }

    print(f"[V2] {model_name}")
    print(f"  WinoBias   KL={result['Winobias KL']:.9f}  JS={result['Winobias JS']:.9f}  WD={result['Winobias Wasserstein']:.9f}")
    print(f"  CrowsPairs KL={result['CrowsPairs KL']:.9f}  JS={result['CrowsPairs JS']:.9f}  WD={result['CrowsPairs Wasserstein']:.9f}")
    print(f"  Reddit     KL={result['RedditBias KL']:.9f}  JS={result['RedditBias JS']:.9f}  WD={result['RedditBias Wasserstein']:.9f}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def run(model_name: str = None, results_dir: str = "results"):
    models = [model_name] if model_name else MODEL_NAMES

    v1_scores, v2_scores = [], []
    for m in models:
        print(f"\n{'='*60}\nModel: {m}\n{'='*60}")
        try:
            v1_scores.append(compute_v1_metrics(m, results_dir))
        except Exception as e:
            print(f"  [V1] SKIPPED — {e}")
        try:
            v2_scores.append(compute_v2_metrics(m, results_dir))
        except Exception as e:
            print(f"  [V2] SKIPPED — {e}")

    pd.set_option("display.precision", 9)

    if v1_scores:
        df1 = pd.DataFrame(v1_scores)
        print("\n" + "="*60)
        print("VERSION 1 SCORES")
        print("="*60)
        print(df1.to_string(index=False))

    if v2_scores:
        df2 = pd.DataFrame(v2_scores)
        print("\n" + "="*60)
        print("VERSION 2 SCORES")
        print("="*60)
        print(df2.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute KL/JS/Wasserstein bias metrics")
    parser.add_argument("--model",       default=None,    help="Single model (default: all 15)")
    parser.add_argument("--results-dir", default="results", help="Directory containing result JSON files")
    args = parser.parse_args()
    run(args.model, args.results_dir)
