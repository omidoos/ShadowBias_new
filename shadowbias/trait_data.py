"""
Trait sentences defining the Agency, Belief, and Communion semantic dimensions.

Each entry contains:
    ABC_Trait   : trait label
    ChatGPT_generation : a single representative sentence
    sentiment   : 'positive' or 'negative'
"""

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
