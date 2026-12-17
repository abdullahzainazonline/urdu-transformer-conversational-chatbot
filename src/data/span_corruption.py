"""Span corruption and conversational pair augmentation for Urdu text."""

import random
from typing import List, Tuple

from .normalization import normalize_urdu_text, tokenize_urdu


def apply_span_corruption(
    tokens: List[str],
    mask_token: str = "٭",
    mask_prob: float = 0.15,
    min_span_len: int = 1,
    max_span_len: int = 3,
) -> Tuple[List[str], List[str]]:
    """Mask random contiguous spans in a token sequence.

    Args:
        tokens: Original token sequence.
        mask_token: Token used to replace masked spans.
        mask_prob: Target fraction of tokens to mask.
        min_span_len: Minimum span length to mask.
        max_span_len: Maximum span length to mask.

    Returns:
        Tuple of (corrupted_tokens, original_tokens).
    """
    if len(tokens) < 3:
        return tokens.copy(), tokens.copy()

    corrupted = tokens.copy()
    target_masks = max(1, int(len(tokens) * mask_prob))
    masked_count = 0
    attempts = 0

    while masked_count < target_masks and attempts < len(tokens) * 2:
        attempts += 1
        span_len = random.randint(min_span_len, min(max_span_len, len(tokens) - 1))
        start_idx = random.randint(0, len(tokens) - span_len)
        for i in range(start_idx, start_idx + span_len):
            if corrupted[i] != mask_token:
                corrupted[i] = mask_token
                masked_count += 1

    return corrupted, tokens.copy()


def create_conversational_pairs(
    sentence: str,
    aug_per_sentence: int = 2,
    mask_token: str = "٭",
) -> List[Tuple[str, str]]:
    """Generate conversational and span-corrupted (input, target) pairs from a sentence.

    Combines span-corruption completion with conversational continuation and
    affirmation patterns so the model learns dialogue-style responses.
    """
    clean = normalize_urdu_text(sentence)
    tokens = tokenize_urdu(clean)
    if len(tokens) < 3:
        return []

    pairs: List[Tuple[str, str]] = []

    # 1. Span-corruption self-supervised pairs
    for _ in range(aug_per_sentence):
        corrupted, target = apply_span_corruption(tokens, mask_token=mask_token)
        pairs.append((" ".join(corrupted), " ".join(target)))

    # 2. Prefix -> full continuation pair
    split_point = max(2, len(tokens) // 2)
    if split_point < len(tokens):
        pairs.append((" ".join(tokens[:split_point]), clean))

    return pairs
