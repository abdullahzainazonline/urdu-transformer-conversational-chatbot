"""High-level inference engine for loading checkpoints and generating Urdu responses."""

from pathlib import Path
from typing import Optional, Union

import torch

from src.config import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SRC_VOCAB_PATH,
    DEFAULT_TGT_VOCAB_PATH,
    ModelConfig,
    get_device,
)
from src.data.normalization import normalize_urdu_text, tokenize_urdu
from src.data.vocabulary import Vocab, load_vocab
from src.model.transformer import Transformer

from .decoder import beam_search_decode, greedy_decode, nucleus_sampling_decode


class ChatbotEngine:
    """Encapsulates vocabulary loading, Transformer initialization, and response generation."""

    def __init__(
        self,
        model: Transformer,
        src_vocab: Vocab,
        tgt_vocab: Vocab,
        device: torch.device,
        max_len: int = 50,
    ) -> None:
        self.model = model
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.device = device
        self.max_len = max_len

    @classmethod
    def from_pretrained(
        cls,
        model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
        src_vocab_path: Union[str, Path] = DEFAULT_SRC_VOCAB_PATH,
        tgt_vocab_path: Union[str, Path] = DEFAULT_TGT_VOCAB_PATH,
        config: Optional[ModelConfig] = None,
        device: Optional[torch.device] = None,
    ) -> "ChatbotEngine":
        """Load pre-trained weights and vocabularies from disk."""
        cfg = config or ModelConfig()
        dev = device or get_device()

        src_vocab = load_vocab(src_vocab_path)
        tgt_vocab = load_vocab(tgt_vocab_path)

        model = Transformer(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            src_pad_idx=src_vocab.get("<pad>"),
            tgt_pad_idx=tgt_vocab.get("<pad>"),
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_layers,
            d_ff=cfg.d_ff,
            max_len=cfg.max_len,
            dropout=cfg.dropout,
        ).to(dev)

        state = torch.load(model_path, map_location=dev)
        if isinstance(state, dict) and "model_state" in state:
            state = state["model_state"]
        model.load_state_dict(state)
        model.eval()

        return cls(model=model, src_vocab=src_vocab, tgt_vocab=tgt_vocab, device=dev, max_len=cfg.max_len)

    def encode_input(self, text: str) -> torch.Tensor:
        """Normalize, tokenize, and pad an Urdu input string into a tensor."""
        clean = normalize_urdu_text(text)
        tokens = ["<sos>"] + tokenize_urdu(clean)[: self.max_len - 2] + ["<eos>"]
        ids = [self.src_vocab.get(tok) for tok in tokens]
        ids += [self.src_vocab.get("<pad>")] * (self.max_len - len(ids))
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def generate(
        self,
        text: str,
        strategy: str = "beam",
        beam_width: int = 5,
        temperature: float = 0.8,
        top_p: float = 0.9,
    ) -> str:
        """Generate an Urdu response using the selected decoding strategy."""
        clean = normalize_urdu_text(text)
        if not clean:
            return "معاف کیجیے، براہ کرم درست اردو متن درج کریں۔"

        src_tensor = self.encode_input(clean)
        strategy_key = strategy.lower().strip()

        if strategy_key in ("greedy", "گریڈی"):
            tokens = greedy_decode(self.model, src_tensor, self.tgt_vocab, self.device, max_len=self.max_len)
        elif strategy_key in ("nucleus", "top_p", "نیوکلیس"):
            tokens = nucleus_sampling_decode(
                self.model,
                src_tensor,
                self.tgt_vocab,
                self.device,
                temperature=temperature,
                top_p=top_p,
                max_len=self.max_len,
            )
        else:
            tokens = beam_search_decode(
                self.model,
                src_tensor,
                self.tgt_vocab,
                self.device,
                beam_width=beam_width,
                max_len=self.max_len,
            )

        response = " ".join(tok for tok in tokens if tok != "<eos>").strip()
        return response or "معاف کیجیے، میں ابھی اس کا جواب نہیں دے سکا۔"
