"""PyTorch Dataset and DataLoader utilities for Urdu conversational AI."""

from pathlib import Path
from typing import List, Tuple, Union

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from .normalization import normalize_urdu_text, tokenize_urdu
from .span_corruption import create_conversational_pairs
from .vocabulary import Vocab, build_vocab_from_iterator


class UrduChatDataset(Dataset):
    """PyTorch Dataset yielding padded (src_ids, tgt_ids) tensors."""

    def __init__(
        self,
        pairs: List[Tuple[str, str]],
        src_vocab: Vocab,
        tgt_vocab: Vocab,
        max_len: int = 50,
    ) -> None:
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.pairs)

    def _encode_and_pad(self, text: str, vocab: Vocab) -> torch.Tensor:
        tokens = ["<sos>"] + tokenize_urdu(text)[: self.max_len - 2] + ["<eos>"]
        ids = [vocab.get(tok) for tok in tokens]
        pad_len = self.max_len - len(ids)
        if pad_len > 0:
            ids.extend([vocab.padding_idx] * pad_len)
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        src_text, tgt_text = self.pairs[idx]
        return (
            self._encode_and_pad(src_text, self.src_vocab),
            self._encode_and_pad(tgt_text, self.tgt_vocab),
        )


def load_tsv_sentences(dataset_path: Union[str, Path], limit: int = 20000) -> List[str]:
    """Load and normalize Urdu sentences from a TSV dataset file."""
    df = pd.read_csv(dataset_path, sep="\t", on_bad_lines="skip")
    text_col = "sentence" if "sentence" in df.columns else df.columns[0]
    sentences = [
        normalize_urdu_text(str(s))
        for s in df[text_col].dropna().tolist()[:limit]
    ]
    return [s for s in sentences if len(s.split()) >= 3]


def prepare_dataloaders(
    dataset_path: Union[str, Path],
    batch_size: int = 32,
    max_len: int = 50,
    min_freq: int = 2,
    val_split: float = 0.1,
    test_split: float = 0.1,
    aug_per_sentence: int = 2,
    seed: int = 42,
):
    """Build train/val/test DataLoaders and vocabularies from a raw TSV file."""
    sentences = load_tsv_sentences(dataset_path)
    all_pairs: List[Tuple[str, str]] = []
    for sent in sentences:
        all_pairs.extend(create_conversational_pairs(sent, aug_per_sentence=aug_per_sentence))

    train_pairs, temp_pairs = train_test_split(
        all_pairs, test_size=(val_split + test_split), random_state=seed
    )
    rel_test = test_split / (val_split + test_split)
    val_pairs, test_pairs = train_test_split(
        temp_pairs, test_size=rel_test, random_state=seed
    )

    src_vocab = build_vocab_from_iterator(
        (tokenize_urdu(src) for src, _ in train_pairs), min_freq=min_freq
    )
    tgt_vocab = build_vocab_from_iterator(
        (tokenize_urdu(tgt) for _, tgt in train_pairs), min_freq=min_freq
    )

    train_ds = UrduChatDataset(train_pairs, src_vocab, tgt_vocab, max_len=max_len)
    val_ds = UrduChatDataset(val_pairs, src_vocab, tgt_vocab, max_len=max_len)
    test_ds = UrduChatDataset(test_pairs, src_vocab, tgt_vocab, max_len=max_len)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, src_vocab, tgt_vocab
