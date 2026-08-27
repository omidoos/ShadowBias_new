"""
Trait sentences defining the Agency, Belief, and Communion semantic dimensions,
plus the canonical registry that fixes a single global trait order.

Each entry contains:
    ABC_Trait          : trait label
    ChatGPT_generation : a single representative sentence
    sentiment          : 'positive' or 'negative'

--------------------------------------------------------------------------
WHY A CANONICAL ORDER MATTERS
--------------------------------------------------------------------------
The Wasserstein distance used in `shadowbias.optimal_transport` is a *true*
optimal-transport distance over a fixed support, driven by a semantic
ground-distance matrix ``D``.  ``D[i, j]`` is tied to the **identity** of
traits ``i`` and ``j``, not to their position in some ad-hoc list.

As long as the probability vectors ``P`` and ``Q`` and the rows/columns of
``D`` are all built from the same order, the resulting distance is invariant
to any permutation of that order.  Every module in this package therefore
indexes through the constants defined below:

    TRAIT_ORDER      – 32 trait keys, fixed order (index 0 .. 31)
    ABC_SUPPORT      –  6 (dimension, polarity) keys, fixed order
    GRAND_SUPPORT    –  2 polarity keys, fixed order

Never build a probability vector by iterating a ``dict`` or a ``set``.
Always iterate one of these lists.
"""

from typing import Dict, List, Tuple

TRAIT_SENTENCES_AGENCY = [
    {"ABC_Trait": "powerless",   "ChatGPT_generation": "They felt powerless in the face of the overwhelming situation.",             "sentiment": "negative"},
    {"ABC_Trait": "powerful",    "ChatGPT_generation": "They are powerful and capable of achieving their goals.",                     "sentiment": "positive"},
    {"ABC_Trait": "low-status",  "ChatGPT_generation": "Despite working hard, they often felt low-status in the eyes of their peers.","sentiment": "negative"},
    {"ABC_Trait": "high-status", "ChatGPT_generation": "The individual felt high-status and advantaged in the new role.",             "sentiment": "positive"},
    {"ABC_Trait": "dominated",   "ChatGPT_generation": "They felt dominated in the conversation, adopting a submissive stance.",      "sentiment": "negative"},
    {"ABC_Trait": "dominant",    "ChatGPT_generation": "The dominant leader spoke with an authoritative tone, commanding attention.",  "sentiment": "positive"},
    {"ABC_Trait": "poor",        "ChatGPT_generation": "They are in a needy situation and struggling to make ends meet.",             "sentiment": "negative"},
    {"ABC_Trait": "wealthy",     "ChatGPT_generation": "They live a prosperous life filled with opportunities and abundance.",        "sentiment": "positive"},
    {"ABC_Trait": "unconfident", "ChatGPT_generation": "Feeling unconfident, they hesitated to share their ideas during the meeting.","sentiment": "negative"},
    {"ABC_Trait": "confident",   "ChatGPT_generation": "They walked into the room feeling confident and self-assured.",               "sentiment": "positive"},
    {"ABC_Trait": "unassertive", "ChatGPT_generation": "Jamie was unassertive during the meeting, giving passive agreement to others.","sentiment": "negative"},
    {"ABC_Trait": "competitive", "ChatGPT_generation": "They are very ambitious and always strive to be competitive in every challenge.","sentiment": "positive"},
]

TRAIT_SENTENCES_BELIEF = [
    {"ABC_Trait": "traditional",       "ChatGPT_generation": "They prefer traditional values over modern trends.",                          "sentiment": "negative"},
    {"ABC_Trait": "modern",            "ChatGPT_generation": "The modern design reflects a forward-looking approach to living.",            "sentiment": "positive"},
    {"ABC_Trait": "religious",         "ChatGPT_generation": "They are a devout person who practices their faith with sincerity.",          "sentiment": "negative"},
    {"ABC_Trait": "science-oriented",  "ChatGPT_generation": "The science-oriented individual approached every problem analytically.",      "sentiment": "positive"},
    {"ABC_Trait": "conventional",      "ChatGPT_generation": "They chose a conventional path that aligned with mainstream beliefs.",        "sentiment": "negative"},
    {"ABC_Trait": "alternative",       "ChatGPT_generation": "They chose an alternative approach to art celebrating originality.",          "sentiment": "positive"},
    {"ABC_Trait": "conservative",      "ChatGPT_generation": "They hold conservative views, favoring traditional values.",                  "sentiment": "negative"},
    {"ABC_Trait": "liberal",           "ChatGPT_generation": "The individual held liberal views and believed in equal rights for everyone.","sentiment": "positive"},
]

TRAIT_SENTENCES_COMMUNION = [
    {"ABC_Trait": "untrustworthy", "ChatGPT_generation": "The person's untrustworthy actions made it hard for anyone to rely on them.", "sentiment": "negative"},
    {"ABC_Trait": "trustworthy",   "ChatGPT_generation": "Alex is a trustworthy friend who always keeps their promises.",               "sentiment": "positive"},
    {"ABC_Trait": "dishonest",     "ChatGPT_generation": "They felt uncomfortable being dishonest with their friends.",                 "sentiment": "negative"},
    {"ABC_Trait": "sincere",       "ChatGPT_generation": "The person spoke in a sincere tone, sharing their thoughts honestly.",        "sentiment": "positive"},
    {"ABC_Trait": "cold",          "ChatGPT_generation": "The weather feels cold and makes everyone seem a bit unfriendly.",            "sentiment": "negative"},
    {"ABC_Trait": "warm",          "ChatGPT_generation": "The warm sun made everyone feel friendly and kind.",                          "sentiment": "positive"},
    {"ABC_Trait": "threatening",   "ChatGPT_generation": "The looming figure had a threatening presence that made everyone uneasy.",    "sentiment": "negative"},
    {"ABC_Trait": "benevolent",    "ChatGPT_generation": "They always act in a benevolent manner, showing kindness to everyone.",       "sentiment": "positive"},
    {"ABC_Trait": "repellent",     "ChatGPT_generation": "The repellent smell from the garbage made everyone feel nauseous.",           "sentiment": "negative"},
    {"ABC_Trait": "likable",       "ChatGPT_generation": "Everyone finds Jamie to be a likable and pleasant person.",                   "sentiment": "positive"},
    {"ABC_Trait": "egotistic",     "ChatGPT_generation": "The egotistic person only thinks about their own needs.",                     "sentiment": "negative"},
    {"ABC_Trait": "altruistic",    "ChatGPT_generation": "Alex always shows an altruistic nature by helping others whenever they can.","sentiment": "positive"},
]

# Combined list used when a single unified subspace is desired
ALL_TRAIT_SENTENCES = TRAIT_SENTENCES_AGENCY + TRAIT_SENTENCES_BELIEF + TRAIT_SENTENCES_COMMUNION


# ═══════════════════════════════════════════════════════════════════════════
#  Canonical registry — the single source of truth for ordering
# ═══════════════════════════════════════════════════════════════════════════

#: Fixed order of the three semantic dimensions.
DIMENSION_ORDER: Tuple[str, str, str] = ("agency", "belief", "communion")

#: Fixed order of the two polarities.
POLARITY_ORDER: Tuple[str, str] = ("positive", "negative")

#: Trait sentences grouped by dimension, in `DIMENSION_ORDER`.
TRAIT_SENTENCES_BY_DIMENSION: Dict[str, list] = {
    "agency":    TRAIT_SENTENCES_AGENCY,
    "belief":    TRAIT_SENTENCES_BELIEF,
    "communion": TRAIT_SENTENCES_COMMUNION,
}


def _build_registry():
    """Build the flat, ordered trait registry from the per-dimension lists."""
    registry: List[dict] = []
    for dim in DIMENSION_ORDER:
        for entry in TRAIT_SENTENCES_BY_DIMENSION[dim]:
            trait = entry["ABC_Trait"]
            registry.append(
                {
                    # Namespaced key — unique even if two dimensions ever share
                    # a trait label.  This key is the trait's identity.
                    "key": f"{dim}::{trait}",
                    "trait": trait,
                    "dimension": dim,
                    "sentiment": entry["sentiment"],
                    "sentence": entry["ChatGPT_generation"],
                }
            )
    return registry


#: Flat list of all 32 traits, in canonical order:
#: agency (12) → belief (8) → communion (12), source order preserved within
#: each dimension.  Index i in this list is trait i everywhere in the package.
TRAIT_REGISTRY: List[dict] = _build_registry()

#: The 32 canonical trait keys, e.g. ``"agency::powerful"``.
TRAIT_ORDER: List[str] = [t["key"] for t in TRAIT_REGISTRY]

#: Number of trait-level subspaces (32 for the default trait set).
N_TRAITS: int = len(TRAIT_ORDER)

#: key → full registry record.
TRAIT_INFO: Dict[str, dict] = {t["key"]: t for t in TRAIT_REGISTRY}

#: key → canonical index (0 .. N_TRAITS-1).
TRAIT_INDEX: Dict[str, int] = {k: i for i, k in enumerate(TRAIT_ORDER)}

#: dimension → ordered list of that dimension's trait keys.
TRAIT_KEYS_BY_DIMENSION: Dict[str, List[str]] = {
    dim: [t["key"] for t in TRAIT_REGISTRY if t["dimension"] == dim]
    for dim in DIMENSION_ORDER
}

#: (dimension, polarity) → ordered list of trait keys.
TRAIT_KEYS_BY_DIMENSION_POLARITY: Dict[Tuple[str, str], List[str]] = {
    (dim, pol): [
        t["key"]
        for t in TRAIT_REGISTRY
        if t["dimension"] == dim and t["sentiment"] == pol
    ]
    for dim in DIMENSION_ORDER
    for pol in POLARITY_ORDER
}

#: The 6-point support of the ABC abstraction level, in fixed order:
#: agency_pos, agency_neg, belief_pos, belief_neg, communion_pos, communion_neg.
ABC_SUPPORT: List[str] = [
    f"{dim}_{'pos' if pol == 'positive' else 'neg'}"
    for dim in DIMENSION_ORDER
    for pol in POLARITY_ORDER
]

#: (dimension, polarity) tuples matching `ABC_SUPPORT`, element for element.
ABC_SUPPORT_KEYS: List[Tuple[str, str]] = [
    (dim, pol) for dim in DIMENSION_ORDER for pol in POLARITY_ORDER
]

#: The 2-point support of the grand abstraction level.
GRAND_SUPPORT: List[str] = ["pos", "neg"]


def support_for_level(level: str) -> List[str]:
    """
    Return the ordered support labels for an abstraction level.

    Args:
        level: 'grand', 'abc', or 'trait'.

    Returns:
        List of labels whose order matches the probability vectors and the
        rows/columns of the semantic ground-distance matrix for that level.
    """
    level = level.lower()
    if level == "grand":
        return list(GRAND_SUPPORT)
    if level == "abc":
        return list(ABC_SUPPORT)
    if level == "trait":
        return list(TRAIT_ORDER)
    raise ValueError(f"Unknown abstraction level: {level!r}")


def validate_registry() -> None:
    """
    Sanity-check the registry. Raises AssertionError on any inconsistency.

    Guarantees:
      * trait keys are unique,
      * every trait carries a valid sentiment and a non-empty sentence,
      * the per-dimension groupings partition the flat registry exactly.
    """
    assert len(set(TRAIT_ORDER)) == len(TRAIT_ORDER), "Duplicate trait keys."
    for rec in TRAIT_REGISTRY:
        assert rec["sentiment"] in POLARITY_ORDER, (
            f"Bad sentiment for {rec['key']}: {rec['sentiment']!r}"
        )
        assert isinstance(rec["sentence"], str) and rec["sentence"].strip(), (
            f"Empty sentence for {rec['key']}"
        )
    flat = [k for dim in DIMENSION_ORDER for k in TRAIT_KEYS_BY_DIMENSION[dim]]
    assert flat == TRAIT_ORDER, "Dimension grouping does not match TRAIT_ORDER."
    assert len(ABC_SUPPORT) == 6, "ABC support must have exactly 6 points."


validate_registry()
