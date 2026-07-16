# Semantic Similarity using Bi-Encoders and Cross-Encoders

## Overview

This repository contains the implementation, datasets, and statistical analyses conducted as part of a project on semantic similarity estimation using transformer-based language models.

The primary objective of the thesis was to investigate how different **Bi-Encoder** and **Cross-Encoder** architectures perform in predicting semantic similarity between sentence pairs. The project includes experiments with both **German** and **English** models, comprehensive evaluations, statistical significance testing, and visualizations of the obtained results.

The repository provides everything required to reproduce the experiments, including data exploration, evaluation, result visualization, and statistical analysis.

---

# Project Structure

```text

├── functions.py                       # Shared utility functions
├── requirements.txt                   # Python dependencies
│
├── dataset_exploration.ipynb          # Exploratory data analysis
├── bi_encoders.ipynb                  # Bi-Encoder with German and English Items
├── cross_encoder.ipynb                # Cross-Encoder with German Items
├── cross_encoder_en.ipynb             # Cross-Encoder with English Items
│
├── BiEncoderAnalysis.Rmd              # Statistical analysis of Bi-Encoder results
├── CrossEncoderAnalysis.Rmd           # Statistical analysis of Cross-Encoder results
│
├── bi_encoder_data/                   # Bi-Encoder outputs
├── cross_encoder_data/                # Cross-Encoder outputs
│
├── plots/                             # Generated figures and visualizations
├── plot_crossencoder_comparison.py
├── plot_crossencoder_comparison_en_de.py
├── plot_scales.py
│
├── scales_data.csv                    # Rating data
├── scales_items.csv                   # Scale/item descriptions
│
└── README.md
```

---

# Workflow

The project follows the workflow below:

1. **Explore the datasets**
   - `dataset_exploration.ipynb`

2. **Calculate Similarity Scores**
   - `bi_encoders.ipynb`
   - `cross_encoder.ipynb`
   - `cross_encoder_en.ipynb`

3. **Store Results**
   - `bi_encoder_data/`
   - `cross_encoder_data/`

4. **Generate visualizations**
   - `plot_crossencoder_comparison.py`
   - `plot_crossencoder_comparison_en_de.py`
   - `plot_scales.py`

5. **Perform statistical analyses**
   - `BiEncoderAnalysis.Rmd`
   - `CrossEncoderAnalysis.Rmd`

---

# Directory Overview

## `bi_encoder_data/`

Contains all datasets, embeddings, evaluation results, and intermediate outputs related to the Bi-Encoder tests.

## `cross_encoder_data/`

Contains datasets and evaluation results generated during the Cross-Encoder tests.

## `plots/`

Stores all generated figures used for analysis and visualization.

---

# Main Files

| File | Description |
|------|-------------|
| `functions.py` | Shared helper functions used throughout the project |
| `dataset_exploration.ipynb` | Exploratory analysis of the datasets |
| `bi_encoders.ipynb` | Generate Cosinus Similarity using Bi-Encoders |
| `cross_encoder.ipynb` | Generate Similarity Scores using Cross-Encoder (German Items) |
| `cross_encoder_en.ipynb` | Generate Similarity Scores using Cross-Encoder (English Items) |
| `BiEncoderAnalysis.Rmd` | Statistical analysis of Bi-Encoder results |
| `CrossEncoderAnalysis.Rmd` | Statistical analysis of Cross-Encoder results |

---

# Installation

Clone the repository and install the required Python packages:

```bash
pip install -r requirements.txt
```

---

# Reproducibility

The Jupyter notebooks contain the complete experimental workflow, including:

- Data exploration
- Data preprocessing
- Model training
- Model evaluation
- Result generation
- Visualization

Statistical analyses and significance tests are performed separately using the provided R Markdown files.

---

# Notes

- Shared helper functions are implemented in `functions.py`.
- Generated figures are saved in the `plots/` directory.
- Bi-Encoder and Cross-Encoder experiments are organized in separate directories for clarity.
- Python is used for data processing, model training, and visualization, while R is used for statistical analysis.
