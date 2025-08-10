# Cross-Encoder Comparison

Dieses Projekt vergleicht verschiedene Cross-Encoder-Modelle zur Bewertung semantischer Ähnlichkeiten in Textdaten. Ziel ist es, anhand von Skalen- und Item-Daten die Vorhersagegüte verschiedener Modellarchitekturen zu analysieren.

## Projektstruktur

- **`cross_encoder.ipynb`** – Jupyter-Notebook mit der Implementierung der Modelle.
- **`cross_encoder_comparison.Rmd`** – RMarkdown-Dokument für Analysen und Visualisierungen.
- **`scales_data.csv`** – Rohdaten der Skalen, auf denen die Modelle evaluiert werden.
- **`scales_items.csv`** – Metadaten zu den einzelnen Items der Skalen.
- **`cross-encoder_stsb-*.csv`** – Ergebnisdateien der Modellvorhersagen für unterschiedliche Cross-Encoder-Architekturen:
  - `stsb-roberta-large`
  - `stsb-roberta-base`
  - `stsb-distilroberta-base`
  - `stsb-TinyBERT-L4`

## 🔍 Verwendete Modelle

Die Evaluation umfasst folgende vortrainierte Cross-Encoder:
- **stsb-roberta-large**
- **stsb-roberta-base**
- **stsb-distilroberta-base**
- **stsb-TinyBERT-L4**

Diese Modelle stammen aus dem [Sentence-Transformers](https://www.sbert.net/) Framework und wurden auf dem STS-Benchmark trainiert.

## ⚙️ Voraussetzungen

- **Python 3.9+**
- **R** (für RMarkdown-Analysen)

