# Cross-Encoder Comparison

This project investigates the application of cross-encoder language models for evaluating semantic similarity between items from established personality questionnaires, specifically the NEO-FFI and the PID-5. The overarching aim is to examine whether semantic similarity derived from large language models can help explain empirical item correlations and thereby provide insights into the construct validity and structural overlap of personality scale.

## Project Structure

- cross_encoder.ipynb – Jupyter Notebook with model implementation.
- dataset_exploration.ipynb – Jupyter Notebook for analyses and visualizations.
- MainAnalysis.Rmd - Main Analysis 
- scales_data.csv – Raw scale data used for evaluation.
- scales_items.csv – Metadata for individual scale items.
- df_*.csv – Output files containing model predictions for each cross-encoder.

## Models Used

The evaluation covers the following pre-trained cross-encoder models:

1. STS (Semantic Textual Similarity) Models
- stsb-roberta-large
- stsb-roberta-base
- stsb-distilroberta-base
- stsb-TinyBERT-L4

2. Alternative STS Models
- ModernCE-base-sts
- ModernCE-large-sts
- EttinX-sts-m

3. MS MARCO models
- ms-marco-MiniLM-L6-v2
- ms-marco-electra-base
- msmarco-MiniLM-L6-en-de-v1
- msmarco-MiniLM-L12-en-de-v1

4. Multilingual Reranker
- cohere rerank-multilingual-v3.0


## Requirements

- **Python 3.9+**
- **R** 

