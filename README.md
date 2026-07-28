# Semantic Similarity using Bi-Encoders and Cross-Encoders

## Overview

This repository contains the implementation, datasets, and statistical analyses conducted as part of a project on semantic similarity estimation using transformer-based language models.

**Data availability:** The NEO-FFI and PID-5 questionnaires are copyrighted psychometric instruments and are **not stored in this repository**. `scales_data.csv` and `scales_items.csv` (participant responses and item texts) are required to run `cross_encoder.py`/`bi_encoder.py` and are provided locally, not committed to version control. 

---

# Project Structure

```text

├── functions.py                       # Shared utility functions (preprocessing, dataframe building)
├── utilities.R                        # Shared R functions (mixed-effects model fitting, info extraction)
├── requirements.txt                   # Python dependencies
│
├── cross_encoder.py                   # Generate Cross-Encoder similarity scores (German + English, all 12 models)
├── bi_encoder.py                      # Generate Bi-Encoder similarity scores (German + English, all 3 backbones)
│
├── CrossEncoderAnalysis.Rmd           # Table 2: Cross-Encoder mixed-effects results (DE/EN); exports data/table2_mixedmodel.csv
├── BiEncoderAnalysis.Rmd              # Table 3: Cross-Encoder vs. Bi-Encoder comparison
│
├── additional_plots.py                # Generate Plots (heatmap, barplot (Figure 2) and encoder comparison (Figure 4))
│
├── data/                              # NOT included in the repository (see data availability)
├── bi_encoder_data/                   # Bi-Encoder outputs + embeddings 
├── cross_encoder_data/                # Cross-Encoder outputs 
├── scales_data.csv                    # Rating data 
├── scales_items.csv                   # Scale/item descriptions
│
├── plots/                             # Generated figures
│
│
└── README.md
```

---

# Workflow

1. **Compute similarity scores** (skips any file that already exists in `cross_encoder_data/` / `bi_encoder_data/`, so re-running is safe). Requires `scales_data.csv` and `scales_items.csv` locally
   - `python cross_encoder.py` — all 12 cross-encoder models, German + English
   - `python bi_encoder.py` — all 3 bi-encoder backbones, German + English (merges in the correlation/pid_domain columns from the matching cross-encoder CSV, so run `cross_encoder.py` first)

2. **Run the statistical analysis** (produces the tables; requires `utilities.R`, `nlme`, `dplyr`, `readr`, `tidyr`, `tibble`)
   - `CrossEncoderAnalysis.Rmd` → Table 2, and exports `data/table2_mixedmodel.csv`
   - `BiEncoderAnalysis.Rmd` → Table 3

---

# Statistical model

Both `CrossEncoderAnalysis.Rmd` and `BiEncoderAnalysis.Rmd` use the same model specification, defined once in `utilities.R`:

---

# Installation

Clone the repository and install the required Python packages:

```bash
pip install -r requirements.txt
```

For the R analysis, you will need: `nlme`, `dplyr`, `readr`, `tidyr`, `tibble`, `rmarkdown`, `knitr`.

The Cohere rerank model (`cross_encoder.py`) additionally requires a `COHERE_API_KEY`.

---

