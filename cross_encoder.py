"""
cross_encoder.py

Computes cross-encoder similarity scores for all NEO x PID item pairs, for
both German and English item texts, across all evaluated cross-encoder
models (STS-tuned, MS MARCO/IR-tuned, and the Cohere rerank model).

Output:
    data/cross_encoder_data/df_<model>.csv       (German items)
    data/cross_encoder_data/en_df_<model>.csv    (English items)

Run from the project root:
    python cross_encoder.py
"""

import time
from pathlib import Path

import pandas as pd

from functions import (
    preprocessing, preprocessing_en,
    create_dataframe, create_dataframe_en,
    create_df_rerank,
)

OUT_DIR = Path("data/cross_encoder_data")
OUT_DIR.mkdir(exist_ok=True)

ITEMS_CSV = "data/scales_items.csv"
DATA_CSV = "data/scales_data.csv"

# Per-language preprocessing and dataframe creation functions
LANGS = {
    "de": dict(prep=preprocessing, make_df=create_dataframe, prefix=""),
    "en": dict(prep=preprocessing_en, make_df=create_dataframe_en, prefix="en_"),
}

STS_MODELS = {
    "cross-encoder/stsb-TinyBERT-L4":        ("tinybert_base", False),
    "cross-encoder/stsb-distilroberta-base": ("distilroberta_base", False),
    "cross-encoder/stsb-roberta-base":       ("roberta_base", False),
    "cross-encoder/stsb-roberta-large":      ("roberta_large", False),
    "dleemiller/ModernCE-base-sts":          ("modern_ce_base", False),
    "dleemiller/ModernCE-large-sts":         ("modern_ce_large", False),
    "dleemiller/EttinX-sts-m":               ("ettinx", False),
}

IR_MODELS = {
    "cross-encoder/ms-marco-MiniLM-L6-v2":       ("MiniLM_L6_v2", True),
    "cross-encoder/ms-marco-electra-base":       ("electra", True),
    "cross-encoder/msmarco-MiniLM-L6-en-de-v1":  ("miniLM_L6_de", True),
    "cross-encoder/msmarco-MiniLM-L12-en-de-v1": ("miniLM_L12_de", True),
}

ALL_MODELS = {**STS_MODELS, **IR_MODELS}


def run_sentence_transformer_models(lang: str) -> None:
    """Run all `CrossEncoder` models (STS + MS MARCO/IR) for one language."""
    cfg = LANGS[lang]
    pairs, text_pairs, df_data = cfg["prep"](ITEMS_CSV, DATA_CSV)

    for model_id, (stem, use_sigmoid) in ALL_MODELS.items():
        out_path = OUT_DIR / f"{cfg['prefix']}df_{stem}.csv"
        if out_path.exists():
            print(f"[{lang}] skipping {stem} (already exists: {out_path})")
            continue

        import torch
        from sentence_transformers import CrossEncoder

        print(f"[{lang}] running {model_id} ...")
        kwargs = dict(activation_fn=torch.nn.Sigmoid()) if use_sigmoid else {}
        model = CrossEncoder(model_id, **kwargs)
        similarities = model.predict(text_pairs)

        df = cfg["make_df"](pairs, similarities, df_data)
        df.to_csv(out_path, index=False)
        print(f"[{lang}] saved {out_path}  "
              f"(mean={df['similarity_crossencoder'].mean():.4f})")


def run_rerank_model(lang: str, sleep_seconds: float = 6.0) -> None:
    """
    Run the Cohere rerank-multilingual-v3.0 model for one language.
    Requires a COHERE_API_KEY, provided via api.get_api_key() (see api.py,
    not tracked in git).
    """
    text_col = "item_de" if lang == "de" else "item_en"
    prefix = LANGS[lang]["prefix"]

    out_final = OUT_DIR / f"{prefix}df_rerank_multilingual_v3.csv"
    if out_final.exists():
        print(f"[{lang}] skipping rerank (already exists: {out_final})")
        return

    import cohere
    from api import get_api_key

    co = cohere.ClientV2(api_key=get_api_key())
    items = pd.read_csv(ITEMS_CSV)
    neo_items = items[items["scaleID"] == "NEO"][["itemID", text_col]]
    pid_items = items[items["scaleID"] == "PID"][["itemID", text_col]]
    docs = [getattr(row, text_col) for row in pid_items.itertuples(index=False)]

    out_partial = OUT_DIR / f"{prefix}cross-encoder_rerank-multilingual-v3.csv"
    results, done_neos = [], set()
    if out_partial.exists():
        data_partial = pd.read_csv(out_partial)
        done_neos = set(data_partial["itemNEO"].unique())
        results = data_partial.to_dict(orient="records")

    for neo in neo_items.itertuples(index=False):
        if neo.itemID in done_neos:
            continue

        resp = co.rerank(
            model="rerank-multilingual-v3.0",
            query=getattr(neo, text_col),
            documents=docs,
            top_n=len(docs),
        )
        for r in resp.results:
            pid_row = pid_items.iloc[r.index]
            results.append({
                "itemNEO": neo.itemID,
                "itemPID": pid_row.itemID,
                "item_1": getattr(neo, text_col),
                "item_2": getattr(pid_row, text_col),
                "similarity_crossencoder": r.relevance_score,
            })

        pd.DataFrame(results).to_csv(out_partial, index=False)
        time.sleep(sleep_seconds)

    data = pd.DataFrame(results)

    df_rerank = create_df_rerank(
        path_rerank=data,
        path_items=ITEMS_CSV,
        path_data=DATA_CSV,
    )
    df_rerank.to_csv(out_final, index=False)
    print(f"[{lang}] saved {out_final}  "
          f"(mean={df_rerank['similarity_crossencoder'].mean():.4f})")


if __name__ == "__main__":
    for lang in ["de", "en"]:
        run_sentence_transformer_models(lang)
        run_rerank_model(lang)

    print("\nDone. All cross-encoder CSVs are in data/cross_encoder_data/.")
