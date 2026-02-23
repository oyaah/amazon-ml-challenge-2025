# Amazon ML Challenge 2025 — Product Price Prediction

Submission for the **Amazon ML Challenge 2025**, a machine learning competition focused on predicting product prices from catalog text and product images.

The task: given a product's `catalog_content` (raw text) and `image_link`, predict its `price`. Evaluation metric is **SMAPE** (Symmetric Mean Absolute Percentage Error).

---

## Approach

The pipeline is built around a key insight: raw catalog text is noisy and long, so it needs cleanup before being fed into a multimodal model. Rather than fine-tuning a large model end-to-end, we extract frozen embeddings from LLaVA and train a compact MLP regressor on top. Training happens in log-price space for numerical stability, with SMAPE evaluated in original price space to stay aligned with the competition metric.

### Pipeline Stages

**1. Stage A — Rule-based Text Preprocessing** (`text_preprocessing.py`)
- Strips HTML tags, unicode artifacts, URLs, and marketing filler
- Normalizes whitespace and casing
- Extracts lightweight signals: pack quantity, bullet-point structure

**2. Stage B — LLM Text Condensing** (`llm_condenser.py`)
- Uses `google/flan-t5-base` to summarize cleaned text
- Reduces long catalog descriptions to short, information-dense text (~150 tokens)
- Makes downstream multimodal encoding more focused and less noisy

**3. Embedding Extraction** (`embedding_extractor.py`)
- Uses frozen `llava-hf/llava-1.5-7b-hf` (LLaVA 1.5 7B)
- Combines the condensed text + product image → single 4096-dimensional embedding
- Robust image handling: falls back to a placeholder when URLs are broken or unreachable
- Embeddings are cached to disk so subsequent runs skip this expensive step

**4. MLP Regressor** (`model.py`)
- 5-layer MLP: `4096 → 2048 → 1024 → 512 → 256 → 128 → 1`
- Output is a log-price prediction (inverse-transformed at inference)
- Dropout (0.3) + gradient clipping for stable training

**5. Loss & Metrics** (`losses.py`)
- Smooth SMAPE for differentiable training gradients
- Hybrid loss: `0.7 × SMAPE + 0.3 × normalized MSE`
- SMAPE helper for evaluation reporting in original price space

**6. Training** (`train.py`)
- Cosine annealing LR scheduler with warm restarts
- Early stopping (patience=15, min_delta=0.001)
- Best checkpoint saved based on validation SMAPE
- Generates `test_out.csv` submission file

---

## Repository Structure

```
amazon-ml-challenge-2025/
├── config.py               # Central config: paths, model settings, hyperparameters
├── text_preprocessing.py   # Stage A: rule-based text cleanup
├── llm_condenser.py        # Stage B: FLAN-T5 text condensing
├── embedding_extractor.py  # LLaVA-based multimodal embedding extraction
├── losses.py               # Smooth SMAPE + hybrid training loss
├── model.py                # MLP model and PricePredictor wrapper
├── train.py                # End-to-end training and submission generation
└── requirements.txt        # Python dependencies
```

---

## Data Layout

```
project_root/
└── dataset/
    ├── train.csv    # id, catalog_content, image_link, price
    └── test.csv     # id, catalog_content, image_link
```

---

## Setup & Usage

```bash
# 1. Create and activate a virtual environment
python -m venv .venv && source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run training + submission generation
python train.py
```

**Outputs:**
- `embeddings/` — cached embeddings (reused on subsequent runs)
- `checkpoints/best_model.pt` — best model checkpoint
- `test_out.csv` — competition submission file

---

## Key Config Options (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `LLAVA_MODEL_ID` | `llava-hf/llava-1.5-7b-hf` | Multimodal encoder |
| `STAGE_B_MODEL` | `google/flan-t5-base` | Text condenser |
| `MLP_HIDDEN_DIMS` | `[2048, 1024, 512, 256, 128]` | MLP architecture |
| `LEARNING_RATE` | `1e-4` | AdamW learning rate |
| `MAX_EPOCHS` | `100` | Max training epochs |
| `PATIENCE` | `15` | Early stopping patience |
| `LOSS_TYPE` | `hybrid` | Loss function |
| `USE_LOG_PRICE` | `True` | Train in log-price space |

---

## Notes

- First run is compute-heavy (LLaVA embedding extraction). GPU strongly recommended.
- Subsequent runs reuse cached `.npy` embeddings and are much faster.
- `dataset/`, `embeddings/`, `checkpoints/` are excluded from version control via `.gitignore`.

---

## License

MIT
