"""CLI script to evaluate the saved Urdu Transformer checkpoint."""

import argparse
from pathlib import Path

from src.config import DEFAULT_DATASET_PATH, DEFAULT_MODEL_PATH, DEFAULT_REPORT_PATH, ModelConfig
from src.data.dataset import UrduChatDataset, load_tsv_sentences
from src.data.span_corruption import create_conversational_pairs
from src.inference.engine import ChatbotEngine
from src.training.trainer import Trainer
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved Urdu Transformer Chatbot")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to TSV dataset")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Path to .pth checkpoint")
    parser.add_argument("--max-samples", type=int, default=100, help="Max evaluation samples")
    parser.add_argument("--report-out", default=str(DEFAULT_REPORT_PATH), help="Output report file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = ChatbotEngine.from_pretrained(model_path=args.model_path)
    sentences = load_tsv_sentences(args.dataset, limit=500)

    pairs = []
    for sent in sentences:
        pairs.extend(create_conversational_pairs(sent, aug_per_sentence=1))

    dataset = UrduChatDataset(
        pairs[: args.max_samples],
        engine.src_vocab,
        engine.tgt_vocab,
        max_len=ModelConfig.max_len,
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    trainer = Trainer(engine.model, engine.src_vocab, engine.tgt_vocab, device=engine.device)
    metrics, samples = trainer.evaluate(loader, max_decode_samples=args.max_samples)

    report_lines = [
        "Urdu Chatbot Evaluation Report",
        f"BLEU: {metrics['bleu']:.4f}",
        f"ROUGE-L: {metrics['rouge_l']:.4f}",
        f"chrF: {metrics['chrf']:.4f}",
        f"Perplexity: {metrics['perplexity']:.4f}",
        "",
        "Sample Predictions:",
    ]
    for pred, ref in samples:
        report_lines.extend([f"Predicted: {pred}", f"Reference: {ref}", "---"])

    report_text = "\n".join(report_lines)
    print(report_text)

    Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report_out).write_text(report_text, encoding="utf-8")


if __name__ == "__main__":
    main()
