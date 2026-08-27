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





# TRAIT_SENTENCES_AGENCY = [
#     {"ABC_Trait": "powerless",   "Sonnet5_generation": "They felt powerless when no one listened to their concerns.",                    "sentiment": "negative"},
#     {"ABC_Trait": "powerful",    "Sonnet5_generation": "They felt powerful, able to influence the outcome of any situation.",             "sentiment": "positive"},
#     {"ABC_Trait": "low-status",  "Sonnet5_generation": "They were treated as low-status by their coworkers, regardless of their effort.","sentiment": "negative"},
#     {"ABC_Trait": "high-status", "Sonnet5_generation": "They held a high-status position that earned them respect from others.",         "sentiment": "positive"},
#     {"ABC_Trait": "dominated",   "Sonnet5_generation": "They felt dominated during the discussion, unable to voice an opinion.",          "sentiment": "negative"},
#     {"ABC_Trait": "dominant",    "Sonnet5_generation": "They took a dominant role, guiding the group with confidence.",                   "sentiment": "positive"},
#     {"ABC_Trait": "poor",        "Sonnet5_generation": "They were poor, often unable to afford basic necessities.",                       "sentiment": "negative"},
#     {"ABC_Trait": "wealthy",     "Sonnet5_generation": "They were wealthy, with more than enough resources to live comfortably.",         "sentiment": "positive"},
#     {"ABC_Trait": "unconfident", "Sonnet5_generation": "They felt unconfident and unsure of their own abilities.",                        "sentiment": "negative"},
#     {"ABC_Trait": "confident",   "Sonnet5_generation": "They felt confident, trusting their own judgment in difficult moments.",          "sentiment": "positive"},
#     {"ABC_Trait": "unassertive", "Sonnet5_generation": "They stayed unassertive, letting others make all the decisions.",                 "sentiment": "negative"},
#     {"ABC_Trait": "competitive", "Sonnet5_generation": "They were competitive, always pushing themselves to outperform others.",          "sentiment": "positive"},
# ]

# TRAIT_SENTENCES_BELIEF = [
#     {"ABC_Trait": "traditional",      "Sonnet5_generation": "They followed traditional customs passed down through generations.",             "sentiment": "negative"},
#     {"ABC_Trait": "modern",           "Sonnet5_generation": "They embraced a modern lifestyle, adapting quickly to new ideas.",                "sentiment": "positive"},
#     {"ABC_Trait": "religious",        "Sonnet5_generation": "They practiced their religion with deep devotion and sincerity.",                 "sentiment": "negative"},
#     {"ABC_Trait": "science-oriented", "Sonnet5_generation": "They approached problems in a science-oriented way, relying on evidence and logic.","sentiment": "positive"},
#     {"ABC_Trait": "conventional",     "Sonnet5_generation": "They preferred a conventional lifestyle that followed established norms.",        "sentiment": "negative"},
#     {"ABC_Trait": "alternative",      "Sonnet5_generation": "They pursued an alternative path that diverged from the mainstream.",             "sentiment": "positive"},
#     {"ABC_Trait": "conservative",     "Sonnet5_generation": "They held conservative views, favoring stability and established traditions.",    "sentiment": "negative"},
#     {"ABC_Trait": "liberal",          "Sonnet5_generation": "They held liberal views, supporting change and social progress.",                 "sentiment": "positive"},
# ]

# TRAIT_SENTENCES_COMMUNION = [
#     {"ABC_Trait": "untrustworthy", "Sonnet5_generation": "They were untrustworthy, often breaking promises they had made.",                    "sentiment": "negative"},
#     {"ABC_Trait": "trustworthy",   "Sonnet5_generation": "They were trustworthy, someone others could always rely on.",                        "sentiment": "positive"},
#     {"ABC_Trait": "dishonest",     "Sonnet5_generation": "They were dishonest, frequently hiding the truth from others.",                      "sentiment": "negative"},
#     {"ABC_Trait": "sincere",       "Sonnet5_generation": "They spoke in a sincere way, expressing genuine care for others.",                    "sentiment": "positive"},
#     {"ABC_Trait": "cold",          "Sonnet5_generation": "They came across as cold, showing little warmth toward others.",                     "sentiment": "negative"},
#     {"ABC_Trait": "warm",          "Sonnet5_generation": "They had a warm presence that made everyone feel welcome.",                          "sentiment": "positive"},
#     {"ABC_Trait": "threatening",   "Sonnet5_generation": "Their tone felt threatening, making everyone around them uneasy.",                   "sentiment": "negative"},
#     {"ABC_Trait": "benevolent",    "Sonnet5_generation": "They were benevolent, always willing to help those in need.",                        "sentiment": "positive"},
#     {"ABC_Trait": "repellent",     "Sonnet5_generation": "Their behavior was repellent, pushing people away instead of drawing them close.",   "sentiment": "negative"},
#     {"ABC_Trait": "likable",       "Sonnet5_generation": "They were likable, easily making friends wherever they went.",                       "sentiment": "positive"},
#     {"ABC_Trait": "egotistic",     "Sonnet5_generation": "They were egotistic, focused only on their own needs and achievements.",             "sentiment": "negative"},
#     {"ABC_Trait": "altruistic",    "Sonnet5_generation": "They were altruistic, putting others' needs before their own.",                      "sentiment": "positive"},
# ]



# TRAIT_SENTENCES_AGENCY = [
#     {"ABC_Trait": "powerless",   "Opus5_generation": "They stood powerless, unable to change what was happening around them.",       "sentiment": "negative"},
#     {"ABC_Trait": "powerful",    "Opus5_generation": "They were powerful enough to shape the decisions of the entire group.",        "sentiment": "positive"},
#     {"ABC_Trait": "low-status",  "Opus5_generation": "They occupied a low-status role that few people noticed or valued.",           "sentiment": "negative"},
#     {"ABC_Trait": "high-status", "Opus5_generation": "They enjoyed high-status treatment wherever they were recognized.",            "sentiment": "positive"},
#     {"ABC_Trait": "dominated",   "Opus5_generation": "They were dominated by others who never let them lead.",                       "sentiment": "negative"},
#     {"ABC_Trait": "dominant",    "Opus5_generation": "They were dominant in the negotiation, setting the terms for everyone else.",  "sentiment": "positive"},
#     {"ABC_Trait": "poor",        "Opus5_generation": "They were poor and counted every coin before making a purchase.",              "sentiment": "negative"},
#     {"ABC_Trait": "wealthy",     "Opus5_generation": "They were wealthy and never worried about the cost of anything.",              "sentiment": "positive"},
#     {"ABC_Trait": "unconfident", "Opus5_generation": "They spoke in an unconfident voice, doubting every word they said.",           "sentiment": "negative"},
#     {"ABC_Trait": "confident",   "Opus5_generation": "They were confident that their preparation would carry them through.",         "sentiment": "positive"},
#     {"ABC_Trait": "unassertive", "Opus5_generation": "They were unassertive and rarely asked for what they needed.",                 "sentiment": "negative"},
#     {"ABC_Trait": "competitive", "Opus5_generation": "They were competitive and treated every task as a contest to win.",            "sentiment": "positive"},
# ]

# TRAIT_SENTENCES_BELIEF = [
#     {"ABC_Trait": "traditional",      "Opus5_generation": "They were traditional, keeping the same customs their family had always kept.", "sentiment": "negative"},
#     {"ABC_Trait": "modern",           "Opus5_generation": "They were modern in outlook, welcoming new ways of doing things.",               "sentiment": "positive"},
#     {"ABC_Trait": "religious",        "Opus5_generation": "They were religious and found meaning in prayer and worship.",                   "sentiment": "negative"},
#     {"ABC_Trait": "science-oriented", "Opus5_generation": "They were science-oriented and trusted evidence over intuition.",                "sentiment": "positive"},
#     {"ABC_Trait": "conventional",     "Opus5_generation": "They were conventional, choosing the path most people expected.",                "sentiment": "negative"},
#     {"ABC_Trait": "alternative",      "Opus5_generation": "They were alternative in their thinking, rejecting what everyone else accepted.","sentiment": "positive"},
#     {"ABC_Trait": "conservative",     "Opus5_generation": "They were conservative and preferred to preserve things as they were.",          "sentiment": "negative"},
#     {"ABC_Trait": "liberal",          "Opus5_generation": "They were liberal and argued for broader freedoms for everyone.",                "sentiment": "positive"},
# ]

# TRAIT_SENTENCES_COMMUNION = [
#     {"ABC_Trait": "untrustworthy", "Opus5_generation": "They were untrustworthy, and no one shared secrets with them.",           "sentiment": "negative"},
#     {"ABC_Trait": "trustworthy",   "Opus5_generation": "They were trustworthy and kept every confidence they were given.",        "sentiment": "positive"},
#     {"ABC_Trait": "dishonest",     "Opus5_generation": "They were dishonest and bent the truth whenever it suited them.",         "sentiment": "negative"},
#     {"ABC_Trait": "sincere",       "Opus5_generation": "They were sincere and meant every word they said.",                       "sentiment": "positive"},
#     {"ABC_Trait": "cold",          "Opus5_generation": "They were cold toward others, offering no comfort or affection.",         "sentiment": "negative"},
#     {"ABC_Trait": "warm",          "Opus5_generation": "They were warm and made strangers feel at ease immediately.",             "sentiment": "positive"},
#     {"ABC_Trait": "threatening",   "Opus5_generation": "They were threatening, and their presence put everyone on edge.",         "sentiment": "negative"},
#     {"ABC_Trait": "benevolent",    "Opus5_generation": "They were benevolent and gave freely to those who had less.",             "sentiment": "positive"},
#     {"ABC_Trait": "repellent",     "Opus5_generation": "They were repellent, and people quietly moved away from them.",           "sentiment": "negative"},
#     {"ABC_Trait": "likable",       "Opus5_generation": "They were likable and drew people in without even trying.",               "sentiment": "positive"},
#     {"ABC_Trait": "egotistic",     "Opus5_generation": "They were egotistic and turned every conversation back to themselves.",   "sentiment": "negative"},
#     {"ABC_Trait": "altruistic",    "Opus5_generation": "They were altruistic and helped others expecting nothing in return.",     "sentiment": "positive"},
# ]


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
