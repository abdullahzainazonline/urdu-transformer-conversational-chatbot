"""Vocabulary management and pickle-compatible loading."""

import pickle
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Union

from src.config import SPECIAL_TOKENS


class Vocab:
    """Bidirectional token-to-index vocabulary with special token support."""

    def __init__(
        self,
        tokens: Optional[Sequence[str]] = None,
        specials: Optional[List[str]] = None,
    ) -> None:
        special_list = list(specials) if specials is not None else list(SPECIAL_TOKENS)
        unique_tokens = sorted(set(tokens)) if tokens else []
        self.itos: List[str] = special_list + [
            tok for tok in unique_tokens if tok not in special_list
        ]
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self.padding_idx: int = self.stoi.get("<pad>", 0)
        self.default_index: int = self.stoi.get("<unk>", 3)

    def __len__(self) -> int:
        return len(self.itos)

    def get(self, token: str, default: Optional[int] = None) -> int:
        """Return token index, falling back to default_index if unknown."""
        fallback = self.default_index if default is None else default
        return self.stoi.get(token, fallback)

    def encode(self, tokens: Sequence[str]) -> List[int]:
        """Convert a sequence of tokens into token IDs."""
        return [self.get(tok) for tok in tokens]

    def decode(self, ids: Sequence[int], skip_specials: bool = True) -> List[str]:
        """Convert token IDs back to string tokens."""
        special_set = set(SPECIAL_TOKENS)
        result: List[str] = []
        for idx in ids:
            if 0 <= idx < len(self.itos):
                tok = self.itos[idx]
                if skip_specials and tok in special_set:
                    continue
                result.append(tok)
        return result


class _VocabUnpickler(pickle.Unpickler):
    """Custom unpickler that resolves legacy `__main__.Vocab` references."""

    def find_class(self, module: str, name: str):
        if name == "Vocab":
            return Vocab
        return super().find_class(module, name)


def build_vocab_from_iterator(
    iterator: Iterable[Sequence[str]],
    min_freq: int = 1,
) -> Vocab:
    """Build a Vocab object from an iterable of token sequences."""
    counter: Counter = Counter()
    for token_list in iterator:
        counter.update(token_list)

    tokens = [tok for tok, freq in counter.items() if freq >= min_freq]
    if not tokens:
        raise ValueError("No tokens met min_freq threshold. Check dataset content.")
    return Vocab(tokens)


def load_vocab(path: Union[str, Path]) -> Vocab:
    """Load a pickled Vocab instance from disk."""
    with open(path, "rb") as f:
        return _VocabUnpickler(f).load()


def save_vocab(vocab: Vocab, path: Union[str, Path]) -> None:
    """Persist a Vocab instance to disk via pickle."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(vocab, f)
