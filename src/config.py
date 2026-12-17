"""Centralized configuration, hyperparameters, and project paths."""

from dataclasses import dataclass
from pathlib import Path
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_DATASET_PATH = DATA_RAW_DIR / "final_main_dataset.tsv"
DEFAULT_SRC_VOCAB_PATH = DATA_PROCESSED_DIR / "src_vocab.pkl"
DEFAULT_TGT_VOCAB_PATH = DATA_PROCESSED_DIR / "tgt_vocab.pkl"
DEFAULT_MODEL_PATH = MODELS_DIR / "best_transformer_urdu.pth"
DEFAULT_REPORT_PATH = REPORTS_DIR / "evaluation_report.txt"

SPECIAL_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>", "٭"]


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters matching the trained Transformer checkpoint."""

    d_model: int = 256
    num_heads: int = 2
    num_layers: int = 2
    d_ff: int = 1024
    max_len: int = 50
    dropout: float = 0.1


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters and reproducibility settings."""

    seed: int = 42
    batch_size: int = 32
    learning_rate: float = 3e-4
    epochs: int = 10
    min_freq: int = 2
    val_split: float = 0.1
    test_split: float = 0.1
    mask_prob: float = 0.15
    max_span_len: int = 3
    aug_per_sentence: int = 2


def get_device() -> torch.device:
    """Return CUDA device if available, otherwise CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
