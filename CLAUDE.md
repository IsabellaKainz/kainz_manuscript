# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Psychometrics research project investigating whether semantic similarity scores from large language model encoders can predict empirical item correlations between two personality scales: **NEO-FFI** (60 items, 5 traits) and **PID-5** (36 items, 6 domains/subscales). Analyses are run in both German (original items) and English.

## Environment Setup

Install Python dependencies:
```
pip install -r requirements.txt
```

R dependencies used in analysis: `dplyr`, `ggplot2`, `viridis`, `readr`. Install from CRAN as needed.

Launch notebooks:
```
jupyter notebook
```

Knit R Markdown files via RStudio or `rmarkdown::render("MainAnalysis.Rmd")` in R.

## Pipeline

The workflow is sequential and entirely notebook-driven — no build system:

1. **`cross_encoder.ipynb`** / **`cross_encoder_en.ipynb`** — score all 2160 NEO×PID item pairs (60×36) using 12 pre-trained cross-encoder models; outputs go to `cross_encoder_data/`
2. **`bi_encoders.ipynb`** — compute cosine similarity from `all-MiniLM-L6-v2` embeddings; outputs go to `bi_encoder_data/` and `bi_encoder_data/embeddings/`
3. **`comparison_en_de.ipynb`** — pivot and summarise German vs. English results
4. **`MainAnalysis.Rmd`** — fit quasi-binomial GLMs (`abs(correlation) ~ semantic_similarity`) for each cross-encoder model, extract coefficients and pseudo-R²
5. **`AdditionalAnalysis.Rmd`** — cross-encoder vs. bi-encoder comparison and language comparison

## Key Source Files

| File | Role |
|------|------|
| `functions.py` | Core utilities: `preprocessing()` builds the 2160-pair DataFrame from `scales_items.csv` + `scales_data.csv`; `create_dataframe()` merges model scores with empirical correlations; `_en` and `_rerank` variants handle English items and Cohere API output respectively |
| `scales_items.csv` | Item text for both scales in German and English |
| `scales_data.csv` | Empirical inter-item correlations (the outcome variable) |

## Data Layout

`cross_encoder_data/` holds 24 CSVs (12 models × 2 languages). Each file schema:

```
itemNEO, neo_text, neo_trait, itemPID, pid_text, pid_subscale, pid_domain,
similarity_crossencoder, correlation
```

Files are named `df_<model_shortname>.csv` (German) or `en_df_<model_shortname>.csv` (English).

`bi_encoder_data/` holds the MiniLM results in the same schema plus `embeddings/*.npy` (384-dim vectors for all items).

## Models Used

**Cross-encoders** (HuggingFace, loaded via `sentence_transformers.CrossEncoder`):
- TinyBERT, DistilRoBERTa, RoBERTa-base/large, ModernCE-base/large, EttinX, MiniLM variants (×3), ELECTRA
- Cohere `rerank-multilingual-v3.0` (requires `COHERE_API_KEY` env var)

**Bi-encoder**: `all-MiniLM-L6-v2` via `sentence_transformers.SentenceTransformer`

## Statistical Modeling (R)

Both Rmd files follow the same pattern: read CSVs from the output directories, call `fit_model()` (quasi-binomial GLM), then `extract_model_info()` and `plot_model()` for each model. The outcome is `abs(correlation)`; the predictor is the similarity score (or `1 - similarity` for distance). Pseudo-R² is McFadden's.
