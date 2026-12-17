# 💬 Urdu Transformer Conversational Chatbot

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13%2B-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-RTL%20UI-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Urdu Conversational AI** built from scratch in PyTorch using a custom **Transformer Encoder-Decoder** with Multi-Head Attention, Sinusoidal Positional Encoding, Span Corruption, and interactive **Streamlit (RTL)**, **Gradio**, and **Terminal REPL** interfaces.

---

## ✨ Key Features

- **From-Scratch PyTorch Transformer**: Custom `MultiHeadAttention`, `PositionalEncoding`, `EncoderLayer`, `DecoderLayer`, and causal/padding masks (`src/model/`).
- **Urdu Text Pipeline**: Unicode NFD/NFC normalization, diacritic (`harakat`) stripping, Alef/Yeh standardization, span corruption, and conversational pair augmentation (`src/data/`).
- **Three Decoding Strategies**:
  - **Beam Search** (with repetition prevention and length normalization)
  - **Nucleus (Top-p) Sampling** (with temperature scaling for diverse, natural replies)
  - **Greedy Decoding** (fast deterministic baseline)
- **Interactive Interfaces**:
  - **Streamlit RTL Web App** (`app.py`): Nastaliq Urdu font, right-to-left chat bubbles, quick sample prompts, live decoding sliders, and evaluation report viewer.
  - **Gradio Web UI** (`src/ui/gradio_app.py`): Interactive browser playground with RTL inputs and example prompts.
  - **Terminal REPL** (`scripts/chat_cli.py`): Lightweight interactive CLI chat session.
- **Automated Evaluation**: BLEU, ROUGE-L, chrF, and Perplexity (`src/training/metrics.py`).

---

## 📁 Project Structure

```text
urdu-transformer-conversational-chatbot/
├── app.py                              # Interactive Streamlit RTL Chatbot UI
├── pyproject.toml                      # Project metadata & pytest configuration
├── requirements.txt                    # Python dependencies
├── src/
│   ├── config.py                       # Centralized hyperparameters & paths
│   ├── data/
│   │   ├── normalization.py            # Urdu Unicode normalization & tokenization
│   │   ├── vocabulary.py               # Vocab class & pickle-compatible loader
│   │   ├── span_corruption.py          # Span corruption & conversational pairs
│   │   └── dataset.py                  # PyTorch Dataset & DataLoader builders
│   ├── model/
│   │   ├── attention.py                # Scaled Dot-Product & Multi-Head Attention
│   │   ├── layers.py                   # PositionalEncoding, FFN, Encoder & Decoder layers
│   │   └── transformer.py              # Full Transformer Encoder-Decoder
│   ├── inference/
│   │   ├── decoder.py                  # Greedy, Beam Search, & Nucleus (Top-p) decoding
│   │   └── engine.py                   # High-level ChatbotEngine
│   ├── training/
│   │   ├── metrics.py                  # BLEU, ROUGE-L, chrF, Perplexity
│   │   └── trainer.py                  # Teacher-forced Trainer with BLEU checkpointing
│   └── ui/
│       └── gradio_app.py               # Interactive Gradio Web UI
├── scripts/
│   ├── chat_cli.py                     # Interactive terminal REPL chatbot
│   ├── train.py                        # CLI training & test evaluation
│   └── evaluate.py                     # CLI evaluation report generator
├── tests/
│   ├── test_normalization.py           # Normalization & tokenization tests
│   ├── test_vocabulary.py              # Vocabulary & span corruption tests
│   └── test_model.py                   # Architecture, decoding & checkpoint tests
├── data/
│   ├── raw/final_main_dataset.tsv      # 20,000 Urdu sentences corpus
│   └── processed/                      # Pre-built src/tgt/char vocabularies (.pkl)
├── models/
│   └── best_transformer_urdu.pth       # Pre-trained PyTorch Transformer checkpoint
├── notebooks/                          # Exploration, baseline & final training notebooks
├── reports/
│   └── evaluation_report.txt           # Recorded metrics & qualitative examples
└── docs/                               # Architecture, fixes, improvements & links
```

---

## 🚀 Quick Start

### 1. Installation

```bash
git clone https://github.com/abdullahzainazonline/urdu-transformer-conversational-chatbot.git
cd urdu-transformer-conversational-chatbot
pip install -r requirements.txt
```

### 2. Launch Interactive Streamlit UI (Recommended)

```bash
streamlit run app.py
```

### 3. Launch Interactive Gradio UI

```bash
python -m src.ui.gradio_app
```

### 4. Interactive Terminal Chat (CLI REPL)

```bash
python -m scripts.chat_cli --strategy beam --beam-width 5
```

---

## 🏋️ Training & Evaluation

Train the Transformer from scratch on `data/raw/final_main_dataset.tsv`:

```bash
python -m scripts.train --epochs 10 --batch-size 32 --lr 3e-4
```

Evaluate the saved checkpoint (`models/best_transformer_urdu.pth`) and regenerate `reports/evaluation_report.txt`:

```bash
python -m scripts.evaluate --max-samples 100
```

Run the test suite:

```bash
pytest
```

---

## 🧠 Model Architecture & Evaluation

| Parameter | Value |
|---|---|
| `d_model` | 256 |
| `num_heads` | 2 |
| `num_layers` | 2 Encoder / 2 Decoder |
| `d_ff` | 1024 |
| `max_len` | 50 |
| `dropout` | 0.1 |

Recorded baseline metrics (see [reports/evaluation_report.txt](reports/evaluation_report.txt)):
- **BLEU**: `0.0441`
- **chrF**: `0.1780`
- **Perplexity**: `2.3600`

> **Note**: The legacy Keras/TensorFlow checkpoint `model_checkpoint_v2.h5` (320 MB) is excluded via `.gitignore` due to GitHub's 100 MB file size limit; the active PyTorch checkpoint is tracked at `models/best_transformer_urdu.pth`.

---

## 📚 Documentation & Links

- [Architecture & Pipeline Design](docs/architecture.md)
- [Improvements Summary](docs/improvements_summary.md)
- [Bug Fixes & Changelog](docs/fixes_and_changelog.md)
- [Blog Post & Demo Links](docs/links_and_resources.md)
