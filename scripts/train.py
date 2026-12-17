"""CLI entry point for training the Urdu Transformer Chatbot."""

import argparse
import random

import numpy as np
import torch

from src.config import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_SRC_VOCAB_PATH,
    DEFAULT_TGT_VOCAB_PATH,
    ModelConfig,
    TrainConfig,
    get_device,
)
from src.data.dataset import prepare_dataloaders
from src.data.vocabulary import save_vocab
from src.model.transformer import Transformer
from src.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Urdu Transformer Chatbot")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to TSV dataset")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size, help="Batch size")
    parser.add_argument("--lr", type=float, default=TrainConfig.learning_rate, help="Learning rate")
    parser.add_argument("--save-path", default=str(DEFAULT_MODEL_PATH), help="Output checkpoint path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_cfg = TrainConfig()
    model_cfg = ModelConfig()

    random.seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    torch.manual_seed(train_cfg.seed)

    device = get_device()
    print(f"Preparing dataloaders from {args.dataset} on {device}...")
    train_loader, val_loader, test_loader, src_vocab, tgt_vocab = prepare_dataloaders(
        dataset_path=args.dataset,
        batch_size=args.batch_size,
        max_len=model_cfg.max_len,
        min_freq=train_cfg.min_freq,
        val_split=train_cfg.val_split,
        test_split=train_cfg.test_split,
        aug_per_sentence=train_cfg.aug_per_sentence,
        seed=train_cfg.seed,
    )

    save_vocab(src_vocab, DEFAULT_SRC_VOCAB_PATH)
    save_vocab(tgt_vocab, DEFAULT_TGT_VOCAB_PATH)

    model = Transformer(
        src_vocab_size=len(src_vocab),
        tgt_vocab_size=len(tgt_vocab),
        src_pad_idx=src_vocab.padding_idx,
        tgt_pad_idx=tgt_vocab.padding_idx,
        d_model=model_cfg.d_model,
        num_heads=model_cfg.num_heads,
        num_layers=model_cfg.num_layers,
        d_ff=model_cfg.d_ff,
        max_len=model_cfg.max_len,
        dropout=model_cfg.dropout,
    )

    trainer = Trainer(model, src_vocab, tgt_vocab, device=device, learning_rate=args.lr)
    trainer.fit(train_loader, val_loader, epochs=args.epochs, checkpoint_path=args.save_path)

    test_metrics, samples = trainer.evaluate(test_loader)
    print("\nTest Set Evaluation:")
    for key, val in test_metrics.items():
        print(f"  {key.upper()}: {val:.4f}")

    print("\nSample Predictions:")
    for pred, ref in samples:
        print(f"  Pred: {pred}")
        print(f"  Ref : {ref}\n")


if __name__ == "__main__":
    main()
