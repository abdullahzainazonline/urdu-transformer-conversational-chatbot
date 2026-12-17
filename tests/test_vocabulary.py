"""Unit tests for Vocab, span corruption, and conversational pair generation."""

import random

from src.config import DEFAULT_SRC_VOCAB_PATH, DEFAULT_TGT_VOCAB_PATH
from src.data.span_corruption import apply_span_corruption, create_conversational_pairs
from src.data.vocabulary import Vocab, build_vocab_from_iterator, load_vocab


def test_vocab_build_and_encode_decode():
    sentences = [["آپ", "کیسے", "ہیں"], ["میں", "ٹھیک", "ہوں", "ہیں"]]
    vocab = build_vocab_from_iterator(sentences, min_freq=1)
    assert "<pad>" in vocab.stoi
    assert "<unk>" in vocab.stoi
    encoded = vocab.encode(["آپ", "نامعلوم"])
    assert encoded[1] == vocab.default_index
    decoded = vocab.decode(encoded, skip_specials=True)
    assert decoded == ["آپ"]


def test_span_corruption_masks_tokens():
    random.seed(42)
    tokens = ["آج", "موسم", "بہت", "خوشگوار", "ہے"]
    corrupted, original = apply_span_corruption(tokens, mask_token="٭", mask_prob=0.2)
    assert len(corrupted) == len(original)
    assert "٭" in corrupted
    assert original == tokens


def test_create_conversational_pairs():
    pairs = create_conversational_pairs("پاکستان ایک خوبصورت ملک ہے", aug_per_sentence=2)
    assert len(pairs) >= 2
    assert all(isinstance(src, str) and isinstance(tgt, str) for src, tgt in pairs)


def test_load_pretrained_vocab_pickles():
    if DEFAULT_SRC_VOCAB_PATH.exists() and DEFAULT_TGT_VOCAB_PATH.exists():
        src_vocab = load_vocab(DEFAULT_SRC_VOCAB_PATH)
        tgt_vocab = load_vocab(DEFAULT_TGT_VOCAB_PATH)
        assert isinstance(src_vocab, Vocab)
        assert isinstance(tgt_vocab, Vocab)
        assert len(src_vocab) > 100
        assert len(tgt_vocab) > 100
