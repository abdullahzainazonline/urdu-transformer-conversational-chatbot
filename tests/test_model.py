"""Unit tests for Transformer architecture, decoding strategies, and checkpoint loading."""

import torch

from src.config import DEFAULT_MODEL_PATH, DEFAULT_SRC_VOCAB_PATH, DEFAULT_TGT_VOCAB_PATH
from src.data.vocabulary import Vocab
from src.inference.decoder import beam_search_decode, greedy_decode, nucleus_sampling_decode
from src.inference.engine import ChatbotEngine
from src.model.transformer import Transformer


def _dummy_vocab() -> Vocab:
    return Vocab(["آپ", "کا", "نام", "کیا", "ہے", "میرا", "احمد", "ہوں"])


def test_transformer_forward_shape():
    vocab = _dummy_vocab()
    model = Transformer(
        src_vocab_size=len(vocab),
        tgt_vocab_size=len(vocab),
        src_pad_idx=vocab.padding_idx,
        tgt_pad_idx=vocab.padding_idx,
        d_model=32,
        num_heads=2,
        num_layers=1,
        d_ff=64,
        max_len=20,
    )
    src = torch.randint(0, len(vocab), (2, 10))
    tgt = torch.randint(0, len(vocab), (2, 8))
    out = model(src, tgt)
    assert out.shape == (2, 8, len(vocab))


def test_decoding_strategies_return_tokens():
    vocab = _dummy_vocab()
    device = torch.device("cpu")
    model = Transformer(
        src_vocab_size=len(vocab),
        tgt_vocab_size=len(vocab),
        src_pad_idx=vocab.padding_idx,
        tgt_pad_idx=vocab.padding_idx,
        d_model=32,
        num_heads=2,
        num_layers=1,
        d_ff=64,
        max_len=20,
    )
    src = torch.tensor([[vocab.get("<sos>"), vocab.get("آپ"), vocab.get("<eos>")]])

    greedy_out = greedy_decode(model, src, vocab, device, max_len=6)
    beam_out = beam_search_decode(model, src, vocab, device, beam_width=2, max_len=6)
    nucleus_out = nucleus_sampling_decode(model, src, vocab, device, max_len=6)

    assert isinstance(greedy_out, list)
    assert isinstance(beam_out, list)
    assert isinstance(nucleus_out, list)


def test_pretrained_checkpoint_loads_and_generates():
    if (
        DEFAULT_MODEL_PATH.exists()
        and DEFAULT_SRC_VOCAB_PATH.exists()
        and DEFAULT_TGT_VOCAB_PATH.exists()
    ):
        engine = ChatbotEngine.from_pretrained()
        reply = engine.generate("آپ کا نام کیا ہے؟", strategy="greedy")
        assert isinstance(reply, str)
        assert len(reply) > 0
