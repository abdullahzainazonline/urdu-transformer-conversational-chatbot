"""Training and validation loop for the Urdu Transformer chatbot."""

from pathlib import Path
from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.vocabulary import Vocab
from src.inference.decoder import greedy_decode
from src.model.transformer import Transformer

from .metrics import compute_perplexity, evaluate_predictions


class Trainer:
    """Manages teacher-forced training, validation, and BLEU checkpointing."""

    def __init__(
        self,
        model: Transformer,
        src_vocab: Vocab,
        tgt_vocab: Vocab,
        device: torch.device,
        learning_rate: float = 3e-4,
    ) -> None:
        self.model = model.to(device)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.device = device
        self.criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.padding_idx)
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)

    def train_epoch(self, loader: DataLoader) -> float:
        """Run one epoch of teacher-forced training."""
        self.model.train()
        total_loss = 0.0

        for src, tgt in loader:
            src = src.to(self.device)
            tgt = tgt.to(self.device)

            tgt_input = tgt[:, :-1]
            tgt_labels = tgt[:, 1:]

            self.optimizer.zero_grad()
            logits = self.model(src, tgt_input)
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)), tgt_labels.reshape(-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()

        return total_loss / max(len(loader), 1)

    @torch.no_grad()
    def evaluate(
        self, loader: DataLoader, max_decode_samples: int = 100
    ) -> Tuple[Dict[str, float], List[Tuple[str, str]]]:
        """Evaluate loss and generation metrics on a validation/test DataLoader."""
        self.model.eval()
        total_loss = 0.0
        preds: List[str] = []
        refs: List[str] = []
        samples: List[Tuple[str, str]] = []

        for src, tgt in loader:
            src = src.to(self.device)
            tgt = tgt.to(self.device)
            logits = self.model(src, tgt[:, :-1])
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1)
            )
            total_loss += loss.item()

            if len(preds) < max_decode_samples:
                for i in range(src.size(0)):
                    if len(preds) >= max_decode_samples:
                        break
                    pred_tokens = greedy_decode(
                        self.model, src[i : i + 1], self.tgt_vocab, self.device
                    )
                    ref_tokens = self.tgt_vocab.decode(
                        tgt[i].tolist(), skip_specials=True
                    )
                    pred_str = " ".join(pred_tokens)
                    ref_str = " ".join(ref_tokens)
                    preds.append(pred_str)
                    refs.append(ref_str)
                    if len(samples) < 5:
                        samples.append((pred_str, ref_str))

        avg_loss = total_loss / max(len(loader), 1)
        metrics = evaluate_predictions(preds, refs, avg_loss=avg_loss)
        metrics["loss"] = avg_loss
        return metrics, samples

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        checkpoint_path: Union[str, Path],
    ) -> List[Dict[str, float]]:
        """Train for `epochs` and save the best checkpoint by validation BLEU."""
        best_bleu = -1.0
        history: List[Dict[str, float]] = []
        ckpt_path = Path(checkpoint_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader)
            val_metrics, _ = self.evaluate(val_loader)
            record = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "train_ppl": compute_perplexity(train_loss),
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            history.append(record)

            print(
                f"Epoch {epoch}/{epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val BLEU: {val_metrics['bleu']:.4f} | "
                f"Val chrF: {val_metrics['chrf']:.4f} | "
                f"Val PPL: {val_metrics['perplexity']:.2f}"
            )

            if val_metrics["bleu"] > best_bleu:
                best_bleu = val_metrics["bleu"]
                torch.save(self.model.state_dict(), ckpt_path)
                print(f"  -> Saved new best checkpoint to {ckpt_path} (BLEU={best_bleu:.4f})")

        return history
