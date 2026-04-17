"""
Vietnamese text processing pipeline for Chatterbox TTS fine-tuning.

Pipeline:
    raw text → vi_punc_norm → normalize_numbers → vi_g2p → token string

The output of vi_g2p() is a space-separated sequence of phoneme tokens
(initials, vowel nuclei, finals, tones) that are recognised by the
Vietnamese phoneme tokenizer (pretrained_models/tokenizer.json).

Example:
    "Tiếng Việt số 100."
    → vi_punc_norm → "Tiếng Việt số 100."
    → normalize_numbers → "Tiếng Việt số một trăm."
    → vi_g2p → "T4 t iê ng [SPACE] T5 v iê t [SPACE] T4 s o [SPACE] ..."
"""

import re
import unicodedata

# ---------------------------------------------------------------------------
# Tone detection helpers
# ---------------------------------------------------------------------------

# Map from Unicode combining diacritical marks to tone index
_TONE_MARKS = {
    "\u0300": "T1",   # grave → huyền
    "\u0301": "T4",   # acute → sắc
    "\u0303": "T3",   # tilde → ngã
    "\u0309": "T2",   # hook above → hỏi
    "\u0323": "T5",   # dot below → nặng
    # no mark → T0 (ngang / level)
}

# Vowel base characters in NFD form that can carry tone marks
_VOWEL_CHARS = set("aăâeêioôơuưy")

# ---------------------------------------------------------------------------
# Vietnamese syllable structure tables
# ---------------------------------------------------------------------------

# All recognised initial consonant clusters, longest first for greedy matching
_INITIALS = [
    "ngh", "gh", "gi", "ch", "kh", "ng", "nh", "ph", "qu", "th", "tr",
    "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n",
    "p", "r", "s", "t", "v", "x",
]

# Vowel nucleus patterns, longest first
_VOWEL_NUCLEI = [
    "uôi", "ươi", "ươu",
    "iêu", "yêu",
    "uya", "uye",
    "oai", "oao", "oay",
    "uôn", "ươn",
    "iên", "yên",
    "uân",
    "ươ", "uô", "iê", "yê",
    "oa", "oe", "oo", "ua", "ia", "ya",
    "uy", "ui", "ưi",
    "ao", "au", "ai", "ay", "âu", "ây",
    "eo", "êu", "eu",
    "oi", "ôi", "ơi",
    "oo",
    "ă", "â", "ê", "ô", "ơ", "ư",
    "a", "e", "i", "o", "u", "y",
]

# Final consonants, longest first
_FINALS = [
    "ng", "nh", "ch",
    "c", "m", "n", "p", "t",
    "i", "u", "o",
]

# ---------------------------------------------------------------------------
# NFC/NFD utilities
# ---------------------------------------------------------------------------

def _to_nfd(text: str) -> str:
    return unicodedata.normalize("NFD", text)


def _to_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _extract_tone(nfd_char: str) -> tuple[str, str]:
    """
    Split an NFD character sequence into (base_chars, tone_label).
    Returns (base_nfc, tone_label).
    """
    tone = "T0"
    base_parts = []
    for ch in nfd_char:
        if ch in _TONE_MARKS:
            tone = _TONE_MARKS[ch]
        else:
            base_parts.append(ch)
    base = _to_nfc("".join(base_parts))
    return base, tone


def _strip_tones(text_nfd: str) -> tuple[str, list[tuple[int, str]]]:
    """
    Remove tone combining marks from NFD text.
    Returns (base_text, [(position, tone_label), ...]).
    """
    base_chars = []
    tones_found = []
    i = 0
    while i < len(text_nfd):
        ch = text_nfd[i]
        if unicodedata.category(ch) == "Mn":
            i += 1
            continue
        # Collect the base char + any immediately following combining chars
        combining = []
        j = i + 1
        while j < len(text_nfd) and unicodedata.category(text_nfd[j]) == "Mn":
            combining.append(text_nfd[j])
            j += 1
        tone = "T0"
        keep_combining = []
        for c in combining:
            if c in _TONE_MARKS:
                tone = _TONE_MARKS[c]
            else:
                keep_combining.append(c)
        if tone != "T0":
            tones_found.append((len(base_chars), tone))
        base_chars.append(ch)
        base_chars.extend(keep_combining)
        i = j
    return "".join(base_chars), tones_found


# ---------------------------------------------------------------------------
# Vietnamese syllable decomposition (G2P)
# ---------------------------------------------------------------------------

def _decompose_syllable(syllable: str) -> list[str]:
    """
    Decompose a single Vietnamese syllable into phoneme tokens:
    [tone, initial, vowel_nucleus, final]

    Returns a list of token strings. If the syllable cannot be parsed,
    returns the characters individually as fallback.
    """
    nfd = _to_nfd(syllable.lower())

    # --- Extract tone ---
    tone = "T0"
    base_chars = []
    for ch in nfd:
        if ch in _TONE_MARKS:
            tone = _TONE_MARKS[ch]
        else:
            base_chars.append(ch)
    base = _to_nfc("".join(base_chars))

    # --- Extract initial consonant (greedy, longest first) ---
    initial = "[∅]"
    remainder = base
    for init in _INITIALS:
        if base.startswith(init):
            # Make sure 'gi' + vowel doesn't eat 'i' when followed by nothing
            rest = base[len(init):]
            if rest or init in ("b", "c", "d", "đ", "g", "h", "k", "l",
                                 "m", "n", "p", "r", "s", "t", "v", "x"):
                initial = init
                remainder = rest
                break

    # --- Extract vowel nucleus (greedy, longest first) ---
    vowel = None
    final = "[NO_FINAL]"
    for nuc in _VOWEL_NUCLEI:
        if remainder.startswith(nuc):
            vowel = nuc
            after_vowel = remainder[len(nuc):]
            # --- Extract final consonant ---
            for fin in _FINALS:
                if after_vowel == fin:
                    final = fin
                    after_vowel = ""
                    break
            # Anything remaining we cannot parse → fall back
            if after_vowel:
                # Maybe the nucleus is shorter; keep searching
                vowel = None
                final = "[NO_FINAL]"
                continue
            break

    if vowel is None:
        # Fallback: return individual NFC characters
        return list(_to_nfc(syllable.lower()))

    tokens = [tone, initial, vowel, final]
    # Drop [∅] and [NO_FINAL] that add no information only when unambiguous
    tokens = [t for t in tokens if t not in ("[∅]", "[NO_FINAL]")]
    return tokens


def vi_g2p(text: str) -> str:
    """
    Convert normalised Vietnamese text to a space-separated phoneme token string.

    Each Vietnamese syllable is decomposed into (tone, initial, vowel, final).
    Non-Vietnamese words/characters are kept as individual tokens.
    Word boundaries are represented with [SPACE].
    """
    tokens = []
    words = text.split()

    for wi, word in enumerate(words):
        if wi > 0:
            tokens.append("[SPACE]")

        # Split word into syllables (Vietnamese words are typically
        # monosyllabic; compound words are already space-separated after
        # underthesea word_tokenize, but we handle multi-syllable tokens
        # by treating the whole string as one syllable attempt).
        # Try to parse each contiguous Vietnamese-looking chunk.
        syllables = _split_into_syllables(word)
        for si, syl in enumerate(syllables):
            if si > 0:
                tokens.append("[SPACE]")
            if _is_vietnamese_syllable(syl):
                tokens.extend(_decompose_syllable(syl))
            else:
                # Non-Vietnamese chunk: keep characters as-is (digits, punc…)
                tokens.extend(list(syl))

    return " ".join(tokens)


def _is_vietnamese_syllable(s: str) -> bool:
    """Heuristic: contains at least one Vietnamese vowel character."""
    nfd = _to_nfd(s.lower())
    base = "".join(c for c in nfd if unicodedata.category(c) != "Mn")
    return any(c in _VOWEL_CHARS for c in base)


def _split_into_syllables(word: str) -> list[str]:
    """
    Split a word into syllable-like chunks.
    Vietnamese compound words in this context are usually already
    space-separated, so most inputs here are single syllables.
    We simply return [word] for now; extend if needed.
    """
    # Strip surrounding punctuation as separate tokens
    parts = []
    left_punc = []
    right_punc = []

    while word and not word[0].isalnum() and ord(word[0]) < 128:
        left_punc.append(word[0])
        word = word[1:]
    while word and not word[-1].isalnum() and ord(word[-1]) < 128:
        right_punc.insert(0, word[-1])
        word = word[:-1]

    parts.extend(left_punc)
    if word:
        parts.append(word)
    parts.extend(right_punc)
    return parts


# ---------------------------------------------------------------------------
# Punctuation normalisation for Vietnamese
# ---------------------------------------------------------------------------

def vi_punc_norm(text: str) -> str:
    """
    Normalise punctuation for Vietnamese TTS input.

    Differences from the English punc_norm:
    - Does NOT force-capitalise (Vietnamese capitalisation rules differ).
    - Preserves all diacritical tone marks.
    - Collapses whitespace.
    - Replaces uncommon/LLM-style punctuation with standard equivalents.
    - Ensures the sentence ends with a sentence-ending punctuation mark.
    """
    if not text or not text.strip():
        return "Bạn cần nhập văn bản để tôi đọc."

    text = text.strip()
    text = " ".join(text.split())

    replacements = [
        ("...", ", "),
        ("…",   ", "),
        (":",   ","),
        (" - ", ", "),
        (";",   ", "),
        ("—",   "-"),
        ("–",   "-"),
        (" ,",  ","),
        ("\u201c", "\""),
        ("\u201d", "\""),
        ("\u2018", "'"),
        ("\u2019", "'"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)

    sentence_enders = {".", "!", "?", ",", "-"}
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."

    return text


# ---------------------------------------------------------------------------
# Number normalisation
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(
    r"""
    \b
    (?:
        \d{1,3}(?:[.,]\d{3})+  # thousands-separated: 1.000.000 or 1,000,000
        | \d+(?:[.,]\d+)?       # plain integer or decimal
    )
    \b
    """,
    re.VERBOSE,
)


def _num_to_vi_words(match: re.Match) -> str:
    """Convert a matched number string to Vietnamese words."""
    try:
        from num2words import num2words
    except ImportError:
        return match.group(0)

    raw = match.group(0)
    # Normalise separators: treat '.' as thousands sep and ',' as decimal
    # (common Vietnamese convention)
    normalised = raw.replace(".", "").replace(",", ".")
    try:
        value = float(normalised)
        if value == int(value):
            return num2words(int(value), lang="vi")
        return num2words(value, lang="vi")
    except (ValueError, NotImplementedError):
        return raw


def normalize_numbers(text: str) -> str:
    """
    Replace numeric expressions in Vietnamese text with their word equivalents.

    Examples:
        "100 học sinh"  → "một trăm học sinh"
        "2.5 triệu"     → "hai phẩy năm triệu"
        "ngày 15/4"     → unchanged (date handling is left to vi_punc_norm)
    """
    return _NUMBER_RE.sub(_num_to_vi_words, text)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def process_vi_text(text: str) -> str:
    """
    Full Vietnamese text → phoneme token string pipeline.

    Usage:
        tokens_str = process_vi_text("Hôm nay là ngày 15 tháng 4.")
        # → phoneme token sequence ready for EnTokenizer
    """
    text = vi_punc_norm(text)
    text = normalize_numbers(text)
    return vi_g2p(text)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        "Xin chào, tôi là trợ lý giọng nói tiếng Việt.",
        "Hôm nay là ngày 15 tháng 4 năm 2026.",
        "Có 100 học sinh trong lớp này.",
        "Việt Nam là một đất nước xinh đẹp.",
        "Tiếng Việt có 6 thanh điệu.",
    ]

    for sample in samples:
        print(f"Input : {sample}")
        normed = vi_punc_norm(sample)
        print(f"Normed: {normed}")
        num_done = normalize_numbers(normed)
        print(f"NumNrm: {num_done}")
        g2p_out = vi_g2p(num_done)
        print(f"G2P   : {g2p_out}")
        print()
