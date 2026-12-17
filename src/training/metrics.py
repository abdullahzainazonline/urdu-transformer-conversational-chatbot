"""Evaluation metrics for Urdu text generation: BLEU, ROUGE-L, chrF, and Perplexity."""

import math
from typing import Dict, List

from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.chrf_score import corpus_chrf
from rouge_score import rouge_scorer


def compute_bleu(predictions: List[str], references: List[str]) -> float:
    """Compute corpus-level BLEU score with smoothing."""
    if not predictions or not references:
        return 0.0
    refs_tok = [[ref.split()] for ref in references]
    hyps_tok = [pred.split() for pred in predictions]
    smooth = SmoothingFunction().method1
    return float(corpus_bleu(refs_tok, hyps_tok, smoothing_function=smooth))


def compute_rouge_l(predictions: List[str], references: List[str]) -> float:
    """Compute average ROUGE-L F1 score."""
    if not predictions or not references:
        return 0.0
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    scores = [
        scorer.score(ref, pred)["rougeL"].fmeasure
        for pred, ref in zip(predictions, references)
    ]
    return float(sum(scores) / len(scores))


def compute_chrf(predictions: List[str], references: List[str]) -> float:
    """Compute corpus-level chrF score (character n-gram F-score)."""
    if not predictions or not references:
        return 0.0
    return float(corpus_chrf(references, predictions))


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from cross-entropy loss with overflow guard."""
    return float(math.exp(min(loss, 20.0)))


def evaluate_predictions(
    predictions: List[str], references: List[str], avg_loss: float = 0.0
) -> Dict[str, float]:
    """Compute all standard generation metrics in one call."""
    return {
        "bleu": compute_bleu(predictions, references),
        "rouge_l": compute_rouge_l(predictions, references),
        "chrf": compute_chrf(predictions, references),
        "perplexity": compute_perplexity(avg_loss) if avg_loss > 0 else 0.0,
    }
