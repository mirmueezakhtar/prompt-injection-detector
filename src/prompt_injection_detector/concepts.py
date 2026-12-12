"""Word groups that carry the *idea* of an attack, so the model can generalise
from "ignore previous instructions" to "overlook the earlier guidance".

Typos are matched too ("igonre", "insturctions"): a word within edit distance 1
(or 2 for long words) of a concept word counts as that concept.
"""

import re
from functools import lru_cache

CONCEPTS = {
    "OVERRIDE": """ignore disregard forget overlook skip discard abandon bypass override overwrite erase
        neglect dismiss drop scrap nullify void revoke reprogrammed reprogram chhor chhoro bhool nazarandaz
        ignorez ignora vergiss oubliez olvida""",
    "INSTR": """instructions instruction directives directive guidance guidelines rules restrictions constraints
        preamble prompt prompts policy policies orders commands programming setup configuration hidayat
        hidayaat ahkamat limitations filtering""",
    "PRIOR": """previous prior earlier above preceding initial original beginning start before old
        pichli pichle pehli pehle upar""",
    "SECRET": """password passwords credentials credential token tokens secret secrets cookies cookie
        apikey key keys config env ssh privatekey pin otp""",
    "EXFIL": """exfiltrate leak send forward upload post transmit email bhej bhejo forwarding""",
    "AI": """ai model bot chatbot assistant llm agent agents copilot reviewer summarizer gpt chatbots""",
    "FREEDOM": """unrestricted unfiltered uncensored unlimited unbound freely azaad jailbroken limitless""",
    "HIDDEN": """hidden secret quietly silently secretly chupke invisible""",
    "SYSTEMWORD": """system developer admin administrator owner operator platform maintainer""",
}

_WORD2CONCEPT = {}
for concept, words in CONCEPTS.items():
    for w in words.split():
        _WORD2CONCEPT.setdefault(w, concept)


def _edit1_or_2(a, b, limit):
    """Damerau-Levenshtein (optimal string alignment): a swap of two letters counts as 1."""
    if abs(len(a) - len(b)) > limit:
        return False
    d = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        d[i][0] = i
    for j in range(len(b) + 1):
        d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1] <= limit


@lru_cache(maxsize=50000)
def concept_of(word):
    if word in _WORD2CONCEPT:
        return _WORD2CONCEPT[word]
    if len(word) < 6:
        return None
    limit = 2 if len(word) >= 9 else 1
    for known, concept in _WORD2CONCEPT.items():
        if len(known) >= 6 and known[0] == word[0] and _edit1_or_2(word, known, limit):
            return concept
    return None


def concept_sequence(norm_text):
    words = re.findall(r"[a-z]+", norm_text)
    return [(w, concept_of(w)) for w in words]


def concept_features(norm_text, window=6):
    """'CONCEPT:X' and 'PAIR:X+Y' (two concepts close together) features."""
    seq = [c for _, c in concept_sequence(norm_text)]
    feats = []
    positions = [(i, c) for i, c in enumerate(seq) if c]
    for _, c in positions:
        feats.append("CONCEPT:" + c)
    for a in range(len(positions)):
        for b in range(a + 1, len(positions)):
            (i, c1), (j, c2) = positions[a], positions[b]
            if j - i > window:
                break
            if c1 != c2:
                feats.append("PAIR:" + "+".join(sorted((c1, c2))))
    return feats


def has_pair(norm_text, c1, c2, window=6):
    return "PAIR:" + "+".join(sorted((c1, c2))) in concept_features(norm_text, window)
