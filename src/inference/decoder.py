"""Decoding strategies for Urdu Transformer inference: Greedy, Beam Search, and Nucleus (Top-p)."""

from typing import List, Tuple

import torch
import torch.nn.functional as F

from src.data.vocabulary import Vocab
from src.model.transformer import Transformer


def _ids_to_tokens(ids: List[int], tgt_vocab: Vocab) -> List[str]:
    """Convert generated token IDs into clean output tokens."""
    pad_idx = tgt_vocab.get("<pad>")
    sos_idx = tgt_vocab.get("<sos>")
    eos_idx = tgt_vocab.get("<eos>")
    tokens: List[str] = []
    for idx in ids:
        if idx == eos_idx:
            break
        if idx not in (pad_idx, sos_idx) and 0 <= idx < len(tgt_vocab):
            tokens.append(tgt_vocab.itos[idx])
    return tokens


@torch.no_grad()
def greedy_decode(
    model: Transformer,
    src: torch.Tensor,
    tgt_vocab: Vocab,
    device: torch.device,
    max_len: int = 50,
) -> List[str]:
    """Autoregressive greedy decoding (argmax at each step)."""
    model.eval()
    src = src.to(device)
    src_mask = (src != model.src_pad_idx).unsqueeze(1).unsqueeze(2)
    enc_output = model.encode(src, src_mask)

    sos_idx = tgt_vocab.get("<sos>")
    eos_idx = tgt_vocab.get("<eos>")
    tgt = torch.tensor([[sos_idx]], dtype=torch.long, device=device)

    for _ in range(max_len):
        _, tgt_mask = model.generate_mask(src, tgt)
        logits = model.decode(tgt, enc_output, src_mask, tgt_mask)
        next_token = torch.argmax(logits[:, -1, :], dim=-1).item()
        if next_token == eos_idx:
            break
        tgt = torch.cat([tgt, torch.tensor([[next_token]], device=device)], dim=1)

    return _ids_to_tokens(tgt[0].tolist(), tgt_vocab)


@torch.no_grad()
def beam_search_decode(
    model: Transformer,
    src: torch.Tensor,
    tgt_vocab: Vocab,
    device: torch.device,
    beam_width: int = 5,
    max_len: int = 50,
    length_penalty: float = 0.7,
) -> List[str]:
    """Beam search decoding with repetition prevention and length normalization."""
    model.eval()
    src = src.to(device)
    src_mask = (src != model.src_pad_idx).unsqueeze(1).unsqueeze(2)
    enc_output = model.encode(src, src_mask)

    sos_idx = tgt_vocab.get("<sos>")
    eos_idx = tgt_vocab.get("<eos>")
    beams: List[Tuple[torch.Tensor, float]] = [
        (torch.tensor([sos_idx], dtype=torch.long, device=device), 0.0)
    ]
    completed: List[Tuple[torch.Tensor, float]] = []

    for _ in range(max_len):
        new_beams: List[Tuple[torch.Tensor, float]] = []
        for seq, score in beams:
            if seq[-1].item() == eos_idx:
                completed.append((seq, score))
                continue

            input_seq = seq.unsqueeze(0)
            _, tgt_mask = model.generate_mask(src, input_seq)
            logits = model.decode(input_seq, enc_output, src_mask, tgt_mask)
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            top_probs, top_indices = probs.topk(min(beam_width * 2, probs.size(-1)))

            for i in range(top_indices.size(1)):
                next_tok = top_indices[0, i].item()
                # Prevent 3+ consecutive identical tokens
                if len(seq) >= 2 and seq[-1].item() == next_tok and seq[-2].item() == next_tok:
                    continue
                prob = max(top_probs[0, i].item(), 1e-12)
                new_seq = torch.cat([seq, torch.tensor([next_tok], device=device)])
                new_score = score - torch.log(torch.tensor(prob)).item()
                new_beams.append((new_seq, new_score))

        if not new_beams:
            break
        beams = sorted(
            new_beams,
            key=lambda x: x[1] / (len(x[0]) ** length_penalty),
        )[:beam_width]
        if len(completed) >= beam_width:
            break

    candidates = completed if completed else beams
    best_seq = min(
        candidates, key=lambda x: x[1] / (len(x[0]) ** length_penalty)
    )[0]
    return _ids_to_tokens(best_seq.tolist(), tgt_vocab)


@torch.no_grad()
def nucleus_sampling_decode(
    model: Transformer,
    src: torch.Tensor,
    tgt_vocab: Vocab,
    device: torch.device,
    temperature: float = 0.8,
    top_p: float = 0.9,
    max_len: int = 50,
) -> List[str]:
    """Nucleus (top-p) sampling with temperature scaling for diverse responses."""
    model.eval()
    src = src.to(device)
    src_mask = (src != model.src_pad_idx).unsqueeze(1).unsqueeze(2)
    enc_output = model.encode(src, src_mask)

    sos_idx = tgt_vocab.get("<sos>")
    eos_idx = tgt_vocab.get("<eos>")
    tgt = torch.tensor([[sos_idx]], dtype=torch.long, device=device)

    for _ in range(max_len):
        _, tgt_mask = model.generate_mask(src, tgt)
        logits = model.decode(tgt, enc_output, src_mask, tgt_mask)[:, -1, :]
        scaled_logits = logits / max(temperature, 1e-5)
        probs = F.softmax(scaled_logits, dim=-1)

        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_mask = cumulative_probs > top_p
        sorted_mask[..., 1:] = sorted_mask[..., :-1].clone()
        sorted_mask[..., 0] = False

        sorted_probs[sorted_mask] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)

        sampled_sorted_idx = torch.multinomial(sorted_probs, num_samples=1)
        next_token = sorted_indices.gather(-1, sampled_sorted_idx).item()
        if next_token == eos_idx:
            break
        tgt = torch.cat([tgt, torch.tensor([[next_token]], device=device)], dim=1)

    return _ids_to_tokens(tgt[0].tolist(), tgt_vocab)
