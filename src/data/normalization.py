"""Urdu text normalization and tokenization utilities."""

import re
import unicodedata
from typing import List


def normalize_urdu_text(text: str, remove_punctuation: bool = False) -> str:
    """Normalize Urdu text by stripping diacritics and standardizing Alef/Yeh forms.

    Args:
        text: Raw Urdu input string.
        remove_punctuation: Whether to strip non-word punctuation characters.

    Returns:
        Cleaned and normalized Urdu string.
    """
    if not isinstance(text, str):
        return ""

    # Decompose Unicode and strip combining diacritical marks (harakat)
    text = "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )
    text = unicodedata.normalize("NFC", text)

    # Standardize Alef and Yeh variants
    text = re.sub(r"[آأإ]", "ا", text)
    text = re.sub(r"[ى]", "ی", text)

    if remove_punctuation:
        text = re.sub(r"[^\w\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_urdu(text: str) -> List[str]:
    """Tokenize normalized Urdu text into whitespace-delimited tokens."""
    if not text:
        return []
    return text.split()
