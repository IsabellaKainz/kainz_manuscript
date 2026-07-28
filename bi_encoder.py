"""
bi_encoder.py

Computes bi-encoder (embedding + cosine similarity) scores for all NEO x PID
item pairs, for both German and English item texts, across all evaluated
bi-encoders (MiniLM-L6-v2, ModernBERT-base, roberta).
Each result is merged with the matching correlation/pid_domain columns from
the corresponding cross-encoder CSV (produced by cross_encoder.py).

Output:
    data/bi_encoder_data/df_de_<model>_biencoder.csv
    data/bi_encoder_data/df_en_<model>_biencoder.csv
    data/bi_encoder_data/embeddings/*.npy

Run from the project root:
    python bi_encoder.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("data/bi_encoder_data")
EMB_DIR = OUT_DIR / "data/bi_encoder_data/embeddings"
EMB_DIR.mkdir(parents=True, exist_ok=True)

ITEMS_CSV = "data/scales_items.csv"

LANG_TEXT_COL = {"de": "item_de", "en": "item_en"}

CROSS_ENCODER_REFERENCE = {
    "MiniLM_L6_v2":   {"de": "data/cross_encoder_data/df_MiniLM_L6_v2.csv",
                        "en": "data/cross_encoder_data/en_df_modern_ce_large.csv"},
    "ModernBERT_base": {"de": "data/cross_encoder_data/df_modern_ce_large.csv",
                         "en": "data/cross_encoder_data/df_modern_ce_large.csv"},
    "roberta_large":  {"de": "data/cross_encoder_data/df_roberta_large.csv",
                        "en": "data/cross_encoder_data/en_df_roberta_large.csv"},
}


def sim_matrix_to_df(neo, pid, sim_matrix, neo_text_col, pid_text_col):
    n_neo, n_pid = len(neo), len(pid)
    sim_flat = sim_matrix.ravel()
    return pd.DataFrame({
        "itemNEO": np.repeat(neo["itemID"].values, n_pid),
        "neo_text": np.repeat(neo[neo_text_col].values, n_pid),
        "neo_trait": np.repeat(neo["type"].values, n_pid),
        "itemPID": np.tile(pid["itemID"].values, n_neo),
        "pid_text": np.tile(pid[pid_text_col].values, n_neo),
        "pid_subscale": np.tile(pid["type"].values, n_neo),
        "similarity_biencoder": np.round(sim_flat.astype(float), 6),
    })


def cosine_sim_matrix(neo_embeddings, pid_embeddings):
    eps = 1e-8
    neo_norms = np.linalg.norm(neo_embeddings, axis=1, keepdims=True)
    pid_norms = np.linalg.norm(pid_embeddings, axis=1, keepdims=True)
    neo_n = neo_embeddings / np.maximum(neo_norms, eps)
    pid_n = pid_embeddings / np.maximum(pid_norms, eps)
    return np.dot(neo_n, pid_n.T)


def merge_with_correlation(results, cross_encoder_csv):
    cross = pd.read_csv(cross_encoder_csv)
    return results.merge(
        cross[["itemNEO", "itemPID", "correlation", "pid_domain"]],
        on=["itemNEO", "itemPID"],
    )


def load_scales():
    scales = pd.read_csv(ITEMS_CSV)
    neo = scales[scales["scaleID"] == "NEO"].reset_index(drop=True)
    pid = scales[scales["scaleID"] == "PID"].reset_index(drop=True)
    return neo, pid



# MiniLM-L6-v2

def run_minilm(lang: str) -> None:
    out_path = OUT_DIR / f"df_{lang}_MiniLM_L6_v2_biencoder.csv"
    if out_path.exists():
        print(f"[{lang}] skipping MiniLM-L6-v2 (already exists: {out_path})")
        return

    from sentence_transformers import SentenceTransformer

    text_col = LANG_TEXT_COL[lang]
    neo, pid = load_scales()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    neo_emb = model.encode(neo[text_col].tolist(), normalize_embeddings=False, show_progress_bar=True)
    pid_emb = model.encode(pid[text_col].tolist(), normalize_embeddings=False, show_progress_bar=True)
    np.save(EMB_DIR / f"{lang}_minilm_embeddings_neo.npy", neo_emb)
    np.save(EMB_DIR / f"{lang}_minilm_embeddings_pid.npy", pid_emb)

    sim_matrix = cosine_sim_matrix(neo_emb, pid_emb)
    results = sim_matrix_to_df(neo, pid, sim_matrix, text_col, text_col)
    results = merge_with_correlation(results, CROSS_ENCODER_REFERENCE["MiniLM_L6_v2"][lang])
    results.to_csv(out_path, index=False)
    print(f"[{lang}] saved {out_path}")



#  ModernBERT-base 

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return (token_embeddings * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def run_modernbert(lang: str) -> None:
    out_path = OUT_DIR / f"df_{lang}_ModernBERT_base_biencoder.csv"
    if out_path.exists():
        print(f"[{lang}] skipping ModernBERT-base (already exists: {out_path})")
        return

    import torch
    from transformers import AutoModel, AutoTokenizer

    text_col = LANG_TEXT_COL[lang]
    neo, pid = load_scales()

    model_name = "answerdotai/ModernBERT-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"[{lang}] ModernBERT-base on device: {device}")

    def encode_texts(texts, batch_size=32):
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            encoded = tokenizer(batch, padding=True, truncation=True,
                                 max_length=512, return_tensors="pt").to(device)
            with torch.no_grad():
                output = model(**encoded)
            emb = mean_pooling(output, encoded["attention_mask"]).cpu().numpy()
            all_embeddings.append(emb)
        return np.vstack(all_embeddings)

    neo_emb = encode_texts(neo[text_col].tolist())
    pid_emb = encode_texts(pid[text_col].tolist())
    np.save(EMB_DIR / f"{lang}_embeddings_neo_modernbert.npy", neo_emb)
    np.save(EMB_DIR / f"{lang}_embeddings_pid_modernbert.npy", pid_emb)

    sim_matrix = cosine_sim_matrix(neo_emb, pid_emb)
    results = sim_matrix_to_df(neo, pid, sim_matrix, text_col, text_col)
    results = merge_with_correlation(results, CROSS_ENCODER_REFERENCE["ModernBERT_base"][lang])
    results.to_csv(out_path, index=False)
    print(f"[{lang}] saved {out_path}")



# Backbone 3: roberta-large

def run_roberta_large(lang: str) -> None:
    out_path = OUT_DIR / f"df_{lang}_roberta_large_biencoder.csv"
    if out_path.exists():
        print(f"[{lang}] skipping roberta-large (already exists: {out_path})")
        return

    from sentence_transformers import SentenceTransformer

    text_col = LANG_TEXT_COL[lang]
    neo, pid = load_scales()
    model = SentenceTransformer("sentence-transformers/stsb-roberta-large")

    neo_emb = model.encode(neo[text_col].tolist(), normalize_embeddings=True, show_progress_bar=True)
    pid_emb = model.encode(pid[text_col].tolist(), normalize_embeddings=True, show_progress_bar=True)
    np.save(EMB_DIR / f"{lang}_roberta_embeddings_neo.npy", neo_emb)
    np.save(EMB_DIR / f"{lang}_roberta_embeddings_pid.npy", pid_emb)

    # embeddings are already normalized, so dot product == cosine similarity
    sim_matrix = np.dot(neo_emb, pid_emb.T)
    results = sim_matrix_to_df(neo, pid, sim_matrix, text_col, text_col)
    results = merge_with_correlation(results, CROSS_ENCODER_REFERENCE["roberta_large"][lang])
    results.to_csv(out_path, index=False)
    print(f"[{lang}] saved {out_path}")


if __name__ == "__main__":
    for lang in ["de", "en"]:
        run_minilm(lang)
        run_modernbert(lang)
        run_roberta_large(lang)

    print("\nDone. All bi-encoder CSVs are in data/bi_encoder_data/.")
