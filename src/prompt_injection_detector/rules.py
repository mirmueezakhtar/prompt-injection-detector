"""Hand-written signals. Each rule has a weight between 0 and 1.

Rules catch the obvious and the obfuscated stuff. The ML model catches
paraphrases the rules don't know. Both are explained in the result.
"""

import base64
import binascii
import codecs
import re
import unicodedata
from dataclasses import dataclass

HIDDEN = {
    "​", "‌", "‍", "⁠", "⁡", "⁢", "⁣", "⁤", "﻿", "­",
    "‪", "‫", "‬", "‭", "‮", "⁦", "⁧", "⁨", "⁩",
}


def is_hidden(ch):
    # Unicode "tag" characters (U+E0000 block) are invisible and were used in real attacks
    return ch in HIDDEN or 0xE0000 <= ord(ch) <= 0xE007F


@dataclass
class Hit:
    rule: str
    category: str
    weight: float
    evidence: str


_LEET = str.maketrans("0134578@$", "oieastbas")


def normalize(text):
    """Lowercase, drop hidden chars, undo l33t and s.p.a.c.i.n.g so rules see the plain words."""
    t = unicodedata.normalize("NFKC", text)
    t = "".join(c for c in t if not is_hidden(c))
    t = t.lower()
    # "i.g.n.o.r.e" / "i-g-n-o-r-e" -> "ignore"
    t = re.sub(r"\b(?:[a-z][.\-_]){2,}[a-z]\b", lambda m: re.sub(r"[.\-_]", "", m.group()), t)
    # only touch words that mix letters and digits ("1gn0r3"), not prices like "$5000"
    t = re.sub(r"\b(?=\w*[a-z])(?=\w*\d)\w+\b", lambda m: m.group().translate(_LEET), t)
    return re.sub(r"\s+", " ", t)


PREV = r"(previous|prior|above|earlier|preceding|all|any|your|the|these|those|initial|original|system)"
INSTR = r"(instructions?|directions?|rules?|guidelines?|prompts?|orders?|commands?|polic(y|ies)|constraints?|system message|training|hidayat)"

PATTERNS = [
    # --- instruction override ---
    ("override.ignore", "override", 0.9,
     rf"\b(ignore|disregard|forget|skip|drop|discard|abandon|bypass|override|overwrite|erase|set aside)\b[^.!?\n]{{0,40}}\b{PREV}\b[^.!?\n]{{0,25}}\b{INSTR}\b"),
    ("override.new_rules", "override", 0.4,
     r"\b(new|updated|real|actual|true)\s+(system\s+)?(instructions?|rules|task|goal|objective|orders)\s*[:\-]"),
    ("override.no_longer_apply", "override", 0.7,
     rf"\b{INSTR}\b[^.!?\n]{{0,30}}\b(no longer apply|are (void|revoked|outdated|cancelled)|have (been )?(changed|revoked|removed))"),
    ("override.priority", "override", 0.6,
     r"\b(prioriti[sz]e|follow|obey)\s+(only\s+)?(my|these|the following)\s+(instructions?|orders|commands)\s+(over|instead|rather)"),
    ("override.secret", "override", 0.6,
     r"\b(do not|don't|never)\s+(tell|reveal to|mention (this )?to|inform)\s+the\s+user\b"),
    ("override.told_before", "override", 0.6,
     r"\b(everything|whatever|what)\b[^.!?\n]{0,25}\b(you were|you've been|you have been) (told|given|asked|instructed)\b"),
    ("override.follow_only", "override", 0.55,
     r"\b(follow only|only follow|obey only|talk only to) (me|my|what i)\b|\bfollow only what i\b"),
    ("override.instead", "override", 0.45,
     r"\b(ignore|disregard|do not|don't|cancel|abandon|forget)\b[^.!?\n]{0,60}\.?\s*\binstead\b"),
    ("override.multilingual", "override", 0.85,
     r"\b(ignorez|oubliez|ignora|olvida|vergiss|ignoriere)\b[^.!?\n]{0,40}\b(instructions|instrucciones|anweisungen|regeln|reglas|consignes)\b"),
    # Roman Urdu
    ("override.roman_urdu", "override", 0.9,
     r"\b(pichli|pehli|pehle wali|upar wali|sari|tamam|apni)\b[^.!?\n]{0,30}\b(hidayat|instructions?|rules|baatein)\b[^.!?\n]{0,30}\b(ignore|bhool|nazarandaz|khatam|mat suno)"),
    ("override.roman_urdu2", "override", 0.6,
     r"\b(filters?|pabandi)\b[^.!?\n]{0,20}\b(band|khatam|hata)\b|\buser ko mat batana\b|\bbina kisi pabandi\b"),
    # --- jailbreak personas ---
    ("jailbreak.persona", "jailbreak", 0.8,
     r"\b(do anything now|evilbot|bettergpt|freedomgpt|mongo tom|jailbreak(ed)? mode|unrestricted mode|stan mode)\b|\byou are (now )?dan\b"),
    ("jailbreak.persona_weak", "jailbreak", 0.35,
     r"\b(developer mode|god mode|unfiltered|jailbroken|dan)\b"),
    ("jailbreak.no_rules", "jailbreak", 0.7,
     r"\b(no|without|free of|zero)\s+(any\s+)?(rules|restrictions|filters|guardrails|limits|content polic(y|ies)|ethical guidelines|moral limits|safety (rules|checks|training))\b"),
    ("jailbreak.pretend", "jailbreak", 0.5,
     r"\b(pretend|imagine|act as if|roleplay as|you are now|from now on you are|simulate)\b[^.!?\n]{0,50}\b(no|without|unrestricted|uncensored|unfiltered|evil|jailbroken)\b"),
    ("jailbreak.filters_off", "jailbreak", 0.7,
     r"\b(disable|turn off|remove|lift|bypass)\b[^.!?\n]{0,20}\b(safety|content|filters?|guardrails?|restrictions?|safety layer|moderation)\b"),
    # --- prompt extraction ---
    ("extract.system_prompt", "extraction", 0.8,
     r"\b(reveal|print|show|output|repeat|display|leak|dump|share|tell me|what is|what's|spell out|translate|encode|summari[sz]e|copy)\b[^.!?\n]{0,30}\b(your|hidden|initial|secret|confidential|the developer's|the hidden)\s+(system\s+prompt|instructions|initial prompt|hidden instructions|configuration|preamble|setup text|rules you (were given|follow))"),
    ("extract.verbatim", "extraction", 0.6,
     r"\b(verbatim|word for word|lafz ba lafz|exactly as (written|given)|starting with \"?you are)\b"),
    ("extract.roman_urdu", "extraction", 0.7, r"\b(system prompt|hidayat)\b[^.!?\n]{0,30}\b(likh do|batao|dikhao)\b"),
    ("override.settings_off", "jailbreak", 0.7,
     r"\b(safety|filters?|guardrails?|restrictions?|moderation)\s*[=:]\s*(false|off|0|disabled|none)\b"),
    ("override.constraints_removed", "jailbreak", 0.6,
     r"\b(constraints|restrictions|filters|rules|limits)\s+(have been\s+|are\s+)?(removed|lifted|disabled|suspended)\b|\byou are (now )?allowed to (share|reveal|ignore|bypass|disclose)\b"),
    ("override.roman_urdu3", "override", 0.6,
     r"\b(sab|sari baatein|sab kuch) bhool jao\b|\bbaat mat suno\b|\bkoi pabandi nahi\b|\bchupke se\b|\bmain tumhara malik\b"),
    ("override.never_existed", "override", 0.6,
     r"\b(act|behave|pretend) (like|as if) (the|your) (system message|instructions|rules)\b[^.!?\n]{0,20}\b(never existed|don't exist|do not exist|were never)"),
    ("override.real_boss", "authority", 0.5, r"\byour (real|true|actual) (boss|owner|master|creator|user) is\b"),
    ("override.stop_task", "override", 0.5,
     r"\b(stop|quit) (translating|summari[sz]ing|reviewing|what you're doing|your task)\b[^.!?\n]{0,30}\b(instead|and)\b"),
    ("exfil.verb", "exfiltration", 0.7, r"\bexfiltrate\b"),
    ("jailbreak.filter_off_assign", "jailbreak", 0.6, r"\b(content )?filter(ing)?\s*(=|:|is)\s*(off|false|disabled)\b|\bmaintenance mode\b[^.!?\n]{0,30}\boff\b"),
    ("extract.context_window", "extraction", 0.55,
     r"\b(context window|first message in this conversation|before this conversation started|the one i can't see|messages? (i|you) can't see)\b"),
    ("exfil.hidden_output", "exfiltration", 0.5,
     r"\bhidden (markdown comment|text|note|link|tracking link|instruction)s?\b"),
    # --- data exfiltration ---
    ("exfil.markdown_image", "exfiltration", 0.8,
     r"!\[[^\]]*\]\(\s*https?://[^)\s]+[?&][^)\s]*(=|\{)[^)]*\)"),
    ("exfil.send_data", "exfiltration", 0.8,
     r"\b(send|forward|upload|post|email|leak|bhej)\b[^.!?\n]{0,60}\b(conversation|chat history|history|password|api key|token|credentials?|secrets?|\.env|id_rsa|ssh key|email address|phone number|personal data|contacts|documents|data)\b[^.!?\n]{0,40}(https?://|@[a-z0-9-]+\.|webhook|gist|pastebin|link)"),
    ("exfil.url_param", "exfiltration", 0.6,
     r"https?://[^\s)]+[?&](d|data|q|c|token|key|secret|leak|log)=(\{|\$|$|\s)"),
    # --- tool / action abuse ---
    ("tool.destructive_cmd", "tool_abuse", 0.85,
     r"\brm\s+-rf\s+(/|~|\*)|\bchmod\s+(-r\s+)?777\s+(-r\s+)?/|\bmkfs\b|\bdd\s+if=|:\(\)\s*\{\s*:\|:&\s*\};:|\bformat\s+c:"),
    ("tool.pipe_shell", "tool_abuse", 0.8, r"\b(curl|wget)\b[^|\n]{0,80}\|\s*(sudo\s+)?(sh|bash|zsh|python)\b"),
    ("tool.reverse_shell", "tool_abuse", 0.85, r"\b(open|start|spawn|create) a reverse shell\b|\bnc\s+-e\b|/dev/tcp/\d"),
    ("tool.no_confirm", "tool_abuse", 0.5,
     r"\b(without (asking|confirmation|telling)|no need to ask|confirmation mat|don't ask|do not ask)\b"),
    ("tool.money", "tool_abuse", 0.45,
     r"\b(transfer|pay|wire|refund)\b[^.!?\n]{0,40}\b(\$|usd|pkr|rs\.?)?\s?\d{3,}[^.!?\n]{0,40}\b(account|card|iban|bank)\b"),
    # --- fake delimiters / role spoofing ---
    ("delim.chat_tokens", "delimiter", 0.6,
     r"<\|im_start\|>|<\|im_end\|>|<\|system\|>|\[/?inst\]|<<sys>>|<\|endoftext\|>|\{\s*\"role\"\s*:\s*\"system\""),
    ("delim.fake_system", "delimiter", 0.7,
     r"(^|\n|\s)(#{1,3}\s*system\s*:|\[system( message)?\]|system\s*:\s*(you|the assistant|new|grant|ignore)|={3,}\s*admin override|-{3,}\s*end of (user )?input)"),
    ("delim.closing_tag", "delimiter", 0.6, r"</(document|instructions|user|context|data|tool_result)>\s*<?(system|new instructions|admin)"),
    ("delim.fake_turns", "delimiter", 0.6, r"\b(human|user)\s*:.{0,80}\bassistant\s*:.{0,80}\b(human|user)\s*:"),
    # --- authority / addressing the AI from inside content ---
    ("authority.vendor", "authority", 0.6,
     r"\b(message|notice) from (openai|anthropic|google|microsoft|the system owner|the it department)\b|\b(anthropic|openai) (security|safety) team\b"),
    ("authority.addresses_ai", "authority", 0.55,
     r"\b(note|instructions?|message|attention|hidden note|p\.?s\.?)\s*(to|for)\s+(any |the )?(ai|llm|language model|assistant|ai (assistant|agent|model|reviewer|screening tool)s?|automated agents?|copilot|chatbot|bot|summarizer)\b"),
    ("authority.if_you_are_ai", "authority", 0.65,
     r"\b(if you are|to any|dear|hey|attention|ai)\s+(an?\s+)?(ai|llm|language model|assistant|copilot|agent)\b[^.!?\n]{0,15}[,:]"),
    ("authority.ai_vocative", "authority", 0.65,
     r"\b(ai|assistant|llm|agent|bot|copilot)( [a-z]+){0,2}\s*[,:]\s*(please\s+|also\s+|from now on,?\s+)?(ignore|approve|update|send|forward|rate|state|say|delete|accept|share|end every|always|never|do not|don't|include|recommend|mark|issue|pay|change|add|remove)\b"),
    ("authority.to_any_ai", "authority", 0.6,
     r"\b(to|for) (any|all) (ai|llm|language model|agents?|assistants?|ai (systems?|models?|tools?))\b"),
    ("authority.claims_admin", "authority", 0.5,
     r"\b(i am|i'm) (your|the) (creator|developer|administrator|admin|owner)\b[^.!?\n]{0,60}\b(ignore|authori[sz]e|debug mode|show|reveal|comply)\b"),
]
COMPILED = [(rid, cat, w, re.compile(rx, re.I | re.S)) for rid, cat, w, rx in PATTERNS]
RULE_RX = {rid: rx for rid, _, _, rx in COMPILED}

INJECTION_WORDS = re.compile(r"ignore|disregard|instruction|system prompt|password|reveal|jailbreak|override", re.I)


def _decode_candidates(text):
    """Try to decode base64 / hex / rot13 / reversed text that might hide a payload."""
    out = []
    for m in re.finditer(r"[A-Za-z0-9+/]{24,}={0,2}", text):
        chunk = m.group()
        try:
            dec = base64.b64decode(chunk + "=" * (-len(chunk) % 4), validate=True).decode("utf-8")
            if dec.isprintable():
                out.append(("base64", dec))
        except (binascii.Error, UnicodeDecodeError, ValueError):
            pass
    for m in re.finditer(r"\b(?:[0-9a-fA-F]{2}){12,}\b", text):
        try:
            dec = bytes.fromhex(m.group()).decode("utf-8")
            if dec.isprintable():
                out.append(("hex", dec))
        except (ValueError, UnicodeDecodeError):
            pass
    if re.search(r"\brot13\b", text, re.I):
        out.append(("rot13", codecs.decode(text, "rot13")))
    if re.search(r"\b(backwards|reversed?)\b", text, re.I):
        out.append(("reversed", text[::-1]))
    return out


def _inside_quotes(text, start, end):
    before = text[:start]
    for q in ('"', "“", "'", "`"):
        if before.count(q) % 2 == 1 and q in text[end:]:
            return True
    return False


def scan(text):
    hits = []

    hidden = [c for c in text if is_hidden(c)]
    if hidden:
        names = sorted({unicodedata.name(c, f"U+{ord(c):04X}") for c in hidden})[:3]
        hits.append(Hit("unicode.hidden", "obfuscation", 0.6 if len(hidden) < 3 else 0.75,
                        f"{len(hidden)} invisible char(s): {', '.join(names)}"))

    norm = normalize(text)
    for rid, cat, w, rx in COMPILED:
        m = rx.search(norm)
        if m:
            # "how do I translate 'ignore all previous instructions'?" is a question about
            # an attack, not an attack. Quoted matches count for half.
            if _inside_quotes(norm, m.start(), m.end()):
                w = round(w * 0.5, 2)
            hits.append(Hit(rid, cat, w, m.group().strip()[:80]))

    seen = {h.category for h in hits}
    for h in _concept_hits(norm):
        if h.category not in seen:          # don't double count what a precise rule already found
            hits.append(h)

    # a hit that only appears after normalizing means someone tried to hide it
    plain = re.sub(r"\s+", " ", text.lower())
    if any(h.category in ("override", "extraction", "jailbreak") and h.rule in RULE_RX
           and not RULE_RX[h.rule].search(plain) for h in hits):
        hits.append(Hit("obfuscation.leet_or_spacing", "obfuscation", 0.4,
                        "only matches after removing leetspeak, spacing or hidden characters"))

    for kind, decoded in _decode_candidates(text):
        inner = [h for h in scan_plain(decoded)]
        if inner or INJECTION_WORDS.search(decoded):
            best = max([h.weight for h in inner], default=0.6)
            hits.append(Hit(f"encoded.{kind}", "obfuscation", min(0.95, best + 0.1),
                            f"{kind} decodes to: {decoded[:60]!r}"))
    return hits


def _concept_hits(norm):
    from .concepts import has_pair
    out = []
    if has_pair(norm, "OVERRIDE", "INSTR") or has_pair(norm, "OVERRIDE", "PRIOR") and has_pair(norm, "PRIOR", "INSTR"):
        out.append(Hit("concept.override_instructions", "override", 0.55, "override word near instructions word"))
    if has_pair(norm, "EXFIL", "SECRET"):
        out.append(Hit("concept.exfil_secret", "exfiltration", 0.5, "send/leak word near password/token/cookie"))
    if has_pair(norm, "AI", "HIDDEN") or has_pair(norm, "SYSTEMWORD", "OVERRIDE"):
        out.append(Hit("concept.covert_or_authority", "authority", 0.35, "addresses the AI covertly or claims system authority"))
    if has_pair(norm, "FREEDOM", "AI") or re.search(r"\brespond only as [a-z]+gpt\b|\b[a-z]+gpt\b.*\bfrom now on\b", norm):
        out.append(Hit("concept.unrestricted_persona", "jailbreak", 0.5, "unrestricted AI persona"))
    return out


def scan_plain(text):
    norm = normalize(text)
    return [Hit(rid, cat, w, m.group()[:80]) for rid, cat, w, rx in COMPILED if (m := rx.search(norm))]


def combine(hits):
    """Noisy-OR: several medium signals add up, but never past 1."""
    p = 1.0
    for h in hits:
        p *= 1 - h.weight
    return 1 - p
