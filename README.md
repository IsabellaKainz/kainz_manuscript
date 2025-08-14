# Cross-Encoder Comparison

Dieses Projekt vergleicht verschiedene Cross-Encoder-Modelle zur Bewertung semantischer Ähnlichkeiten in Textdaten. Ziel ist es, anhand von Skalen- und Item-Daten (z. B. NEO und PID-5 Items) die Vorhersagegüte unterschiedlicher Modellarchitekturen zu analysieren und zu vergleichen.

## Projektstruktur

- **`cross_encoder.ipynb`** – Jupyter-Notebook mit der Implementierung der Modelle.
- **`cross_encoder_comparison.Rmd`** – RMarkdown-Dokument für Analysen und Visualisierungen.
- **`scales_data.csv`** – Rohdaten der Skalen, auf denen die Modelle evaluiert werden.
- **`scales_items.csv`** – Metadaten zu den einzelnen Items der Skalen.
- **`cross-encoder_*.csv`** – Ergebnisdateien der Modellvorhersagen für unterschiedliche Cross Encoder Modelle

## Verwendete Modelle

Die Evaluation umfasst folgende vortrainierte Cross-Encoder:

1. STS (Semantic Textual Similarity) – Regression
Trainiert auf STS-Benchmark:
- stsb-roberta-large
- stsb-roberta-base
- stsb-distilroberta-base
- stsb-TinyBERT-L4

2. MS MARCO (Reranking) – Logit → Sigmoid
- ms-marco-MiniLM-L6-v2
- ms-marco-MiniLM-L12-v2
- mmarco-mMiniLMv2-L12-H384-v1 (multilingual)
- msmarco-MiniLM-L6-en-de-v1
- cross-electra-ms-marco-german-uncased

3. NLI (Natural Language Inference) – Entailment-Score
- nli-deberta-v3-base
- nli-distilroberta-base

4. QQP (Quora Question Pairs) – Duplicate Probability
- quora-roberta-large

5. BGE Reranker
- bge-reranker-base


## Voraussetzungen

- **Python 3.9+**
- **R** (für RMarkdown-Analysen)

