# Transformer Architecture & Pipeline Design

## Model Overview

This project implements a **Transformer Encoder-Decoder** from scratch using PyTorch primitives (`nn.Module`, `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`) without relying on `torch.nn.Transformer`.

### Hyperparameters (Default)

| Component | Value |
|---|---|
| Embedding Dimension (`d_model`) | 256 |
| Attention Heads (`num_heads`) | 2 |
| Encoder Layers (`num_layers`) | 2 |
| Decoder Layers (`num_layers`) | 2 |
| Feed-Forward Dimension (`d_ff`) | 1024 |
| Dropout | 0.1 |
| Max Sequence Length (`max_len`) | 50 |
| Special Tokens | `<pad>`, `<sos>`, `<eos>`, `<unk>`, `٭` |

## Data Processing Pipeline

1. **Urdu Unicode Normalization** (`src/data/normalization.py`):
   - Unicode NFD/NFC normalization and diacritic (`harakat`, category `Mn`) stripping.
   - Alef standardization (`آ`, `أ`, `إ` -> `ا`).
   - Yeh standardization (`ى` -> `ی`).
   - Whitespace collapsing.
2. **Span Corruption & Conversational Augmentation** (`src/data/span_corruption.py`):
   - Masks contiguous spans of 1–4 tokens using the mask token `٭` (or `<MASK>`).
   - Generates conversational Q&A and continuation pairs to improve dialogue fluency beyond pure fill-in-the-blank completion.
3. **Vocabulary** (`src/data/vocabulary.py`):
   - Custom `Vocab` class with `itos` and `stoi` mappings and custom `Unpickler` support for seamless loading of `src_vocab.pkl` and `tgt_vocab.pkl`.

## Decoding Strategies (`src/inference/decoder.py`)

- **Greedy Decoding**: Selects `argmax` at each step; fast and deterministic.
- **Beam Search**: Tracks top-$k$ hypotheses by cumulative log-probability with repetition prevention.
- **Nucleus Sampling (Top-$p$)**: Samples from the smallest token set whose cumulative probability exceeds $p$, scaled by `temperature` for natural, diverse responses.
