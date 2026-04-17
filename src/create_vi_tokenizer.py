"""
Script to generate a Vietnamese phoneme-based tokenizer.json for Chatterbox fine-tuning.

Run once before training:
    python src/create_vi_tokenizer.py

This creates pretrained_models/tokenizer.json with a phoneme inventory
designed specifically for Vietnamese. Update new_vocab_size in src/config.py
to match the printed value after running this script.
"""

import json
import os

OUTPUT_DIR = "pretrained_models"
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "tokenizer.json")


# ---------------------------------------------------------------------------
# Vietnamese phoneme inventory
# ---------------------------------------------------------------------------

SPECIAL_TOKENS = [
    "[START]",
    "[STOP]",
    "[UNK]",
    "[SPACE]",
    "[PAD]",
    "[SEP]",
    "[CLS]",
    "[MASK]",
]

# Initial consonants (âm đầu). "[∅]" = syllable with no initial consonant.
INITIALS = [
    "[∅]",
    "b", "c", "ch", "d", "đ",
    "g", "gh", "gi", "h",
    "k", "kh", "l", "m",
    "n", "ng", "ngh", "nh",
    "p", "ph", "qu",
    "r", "s", "t", "th", "tr",
    "v", "x",
]

# Vowel nuclei (âm chính / vần)
VOWELS = [
    "a", "ă", "â",
    "e", "ê",
    "i",
    "o", "ô", "ơ",
    "u", "ư",
    "y",
    # Diphthongs / triphthongs that appear as nuclei
    "ia", "iê", "ươ", "ưa", "ua", "uô",
    "oa", "oe", "oo",
    "uy", "ui", "ưi",
    "ai", "ao", "au", "ay", "âu", "ây",
    "oi", "ôi", "ơi", "oo",
    "eo", "êu",
    "eu",
]

# Final consonants (âm cuối) — including semivowel finals i/u
FINALS = [
    "[NO_FINAL]",
    "c", "ch",
    "m",
    "n", "ng", "nh",
    "p",
    "t",
    "i", "u", "o",
]

# Tones (thanh điệu)
TONES = [
    "T0",  # ngang (level / flat)
    "T1",  # huyền (falling)
    "T2",  # hỏi (dipping-rising)
    "T3",  # ngã (broken)
    "T4",  # sắc (rising)
    "T5",  # nặng (heavy)
]

# Punctuation
PUNCTUATION = [
    ".", ",", "!", "?",
    "-", "–", "—",
    "\"", "'", """, """, "'", "'",
    ";", ":", "(", ")", "[", "]",
    "/", "%", "…",
]

# Digits
DIGITS = [str(i) for i in range(10)]

# Uppercase Latin letters (for foreign words / abbreviations)
LATIN_UPPER = [chr(c) for c in range(ord("A"), ord("Z") + 1)]

# Lowercase Latin letters (for foreign words)
LATIN_LOWER = [chr(c) for c in range(ord("a"), ord("z") + 1)]


def build_vocab() -> dict:
    """Build the full vocabulary mapping token → id."""
    all_tokens = []

    # Order matters: special tokens first (required by EnTokenizer)
    all_tokens.extend(SPECIAL_TOKENS)
    all_tokens.extend(INITIALS)
    all_tokens.extend(VOWELS)
    all_tokens.extend(FINALS)
    all_tokens.extend(TONES)
    all_tokens.extend(PUNCTUATION)
    all_tokens.extend(DIGITS)
    all_tokens.extend(LATIN_UPPER)
    all_tokens.extend(LATIN_LOWER)

    # Deduplicate while preserving order
    seen = set()
    unique_tokens = []
    for tok in all_tokens:
        if tok not in seen:
            seen.add(tok)
            unique_tokens.append(tok)

    vocab = {tok: idx for idx, tok in enumerate(unique_tokens)}
    return vocab


def build_tokenizer_json(vocab: dict) -> dict:
    """
    Build a HuggingFace tokenizers-compatible tokenizer.json for use
    with EnTokenizer (tokenizers.Tokenizer.from_file).

    Uses a WordLevel model so that multi-character tokens (e.g. 'ch', 'ng', 'iê')
    are looked up as whole words after pre-tokenization splits on spaces.
    """
    unk_token = "[UNK]"

    tokenizer_dict = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": vocab[tok],
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for tok in SPECIAL_TOKENS
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "WhitespaceSplit"
        },
        "post_processor": None,
        "decoder": {
            "type": "WordPiece",
            "prefix": "##",
            "cleanup": True,
        },
        "model": {
            "type": "WordLevel",
            "vocab": vocab,
            "unk_token": unk_token,
        },
    }
    return tokenizer_dict


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    vocab = build_vocab()
    tokenizer_dict = build_tokenizer_json(vocab)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(tokenizer_dict, f, ensure_ascii=False, indent=2)

    vocab_size = len(vocab)
    print(f"Vietnamese phoneme tokenizer saved to: {OUTPUT_PATH}")
    print(f"Total vocabulary size: {vocab_size}")
    print()
    print("=" * 60)
    print(f"Please update 'new_vocab_size' in 'src/config.py' to: {vocab_size}")
    print("=" * 60)

    # Quick sanity check: required special tokens
    for tok in ["[START]", "[STOP]", "[UNK]", "[SPACE]"]:
        assert tok in vocab, f"Missing required special token: {tok}"
    print("\nSanity check passed: all required special tokens present.")


if __name__ == "__main__":
    main()
