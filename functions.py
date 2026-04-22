import pandas as pd
from itertools import product

def preprocessing(path_items_csv="scales_items.csv", path_data_csv="scales_data.csv"):
    """
    Load Items & Data, create NEO×PID pairs and text pairs.
    Return: pairs, text_pairs, df_data
    """
    trait_to_domain = {
        "emotional lability": "NegativeAffect", "anxiousness": "NegativeAffect",
        "anxiety": "NegativeAffect", "separation insecurity": "NegativeAffect",
        "withdrawal": "Detachment", "intimacy avoidance": "Detachment", "intimicy avoidance": "Detachment",
        "anhedonia": "Detachment", "manipulativeness": "Antagonism", "deceitfulness": "Antagonism",
        "grandiosity": "Antagonism", "irresponsibility": "Disinhibition", "impulsivity": "Disinhibition",
        "distractibility": "Disinhibition", "eccentricity": "Psychoticism", "eccentrictiy": "Psychoticism",
        "perceptual dysregulation": "Psychoticism", "perceptual dysreg": "Psychoticism",
        "unusual beliefs": "Psychoticism", "perfectionism": "Anankastia",
        "rigid perfectionism": "Anankastia", "rigidity": "Anankastia", "orderliness": "Anankastia"
    }

    df_scales = pd.read_csv(path_items_csv)
    df_data = pd.read_csv(path_data_csv)

    neo = df_scales[df_scales["scaleID"] == "NEO"].copy()
    pid = df_scales[df_scales["scaleID"] == "PID"].copy()
    pid["domain"] = pid["type"].astype(str).str.lower().map(trait_to_domain)

    pairs = list(product(neo.itertuples(index=False), pid.itertuples(index=False)))
    text_pairs = [(n.item_de, p.item_de) for n, p in pairs]
    return pairs, text_pairs, df_data


def create_dataframe(pairs, similarities, df_data):
    """
    Build result DataFrame from pairs, similarities, and response data.
    """
    rows = []
    for (n, p), sim in zip(pairs, similarities):
        neo_id, pid_id = n.itemID, p.itemID
        if (neo_id in df_data.columns) and (pid_id in df_data.columns):
            sub = df_data[[neo_id, pid_id]].dropna()
            corr = sub.corr().iloc[0, 1] if len(sub) >= 2 else None
        else:
            corr = None

        rows.append({
            "itemNEO": neo_id,
            "neo_text": n.item_de,
            "neo_trait": n.type,
            "itemPID": pid_id,
            "pid_text": p.item_de,
            "pid_subscale": p.type,
            "pid_domain": getattr(p, "domain", None),
            "similarity_crossencoder": float(sim),
            "correlation": corr
        })
    return pd.DataFrame(rows)


def create_df_rerank(path_rerank, path_items, path_data):
    """
    Combines Similarity-Scores from Cohere Rerank with Item-Metadata and
    calculates correlations from response data.

    Args:
        path_rerank: Path to CSV with columns: itemNEO, itemPID, similarity_crossencoder
        path_items: Path to scales_items.csv
        path_data: Path to scales_data.csv

    Returns:
        DataFrame with Similarity + Metadata + Correlation
    """
    trait_to_domain = {
        "emotional lability": "NegativeAffect", "anxiousness": "NegativeAffect",
        "anxiety": "NegativeAffect", "separation insecurity": "NegativeAffect",
        "withdrawal": "Detachment", "intimacy avoidance": "Detachment", "intimicy avoidance": "Detachment",
        "anhedonia": "Detachment", "manipulativeness": "Antagonism", "deceitfulness": "Antagonism",
        "grandiosity": "Antagonism", "irresponsibility": "Disinhibition", "impulsivity": "Disinhibition",
        "distractibility": "Disinhibition", "eccentricity": "Psychoticism", "eccentrictiy": "Psychoticism",
        "perceptual dysregulation": "Psychoticism", "perceptual dysreg": "Psychoticism",
        "unusual beliefs": "Psychoticism", "perfectionism": "Anankastia",
        "rigid perfectionism": "Anankastia", "rigidity": "Anankastia", "orderliness": "Anankastia"
    }

    df_rerank = pd.read_csv(path_rerank)
    df_items = pd.read_csv(path_items)
    df_data = pd.read_csv(path_data)

    neo = df_items.query("scaleID == 'NEO'").rename(columns={
        "itemID": "itemNEO", "item_de": "neo_text", "type": "neo_trait"
    })[["itemNEO", "neo_text", "neo_trait"]]

    pid = df_items.query("scaleID == 'PID'").copy()
    pid["domain"] = pid["type"].str.lower().map(trait_to_domain)
    pid = pid.rename(columns={
        "itemID": "itemPID", "item_de": "pid_text", "type": "pid_subscale", "domain": "pid_domain"
    })[["itemPID", "pid_text", "pid_subscale", "pid_domain"]]

    # Merge: Similarities + Metadata
    df = (
        df_rerank
        .merge(neo, on="itemNEO", how="left")
        .merge(pid, on="itemPID", how="left")
    )

    # Calculate correlations
    def get_corr(row):
        a, b = row["itemNEO"], row["itemPID"]
        if a in df_data.columns and b in df_data.columns:
            sub = df_data[[a, b]].dropna()
            return sub.corr().iloc[0, 1] if len(sub) >= 2 else None
        return None

    df["correlation"] = df.apply(get_corr, axis=1)

    return df[[
        "itemNEO", "neo_text", "neo_trait",
        "itemPID", "pid_text", "pid_subscale", "pid_domain",
        "similarity_crossencoder", "correlation"
    ]]




def preprocessing_en(path_items_csv="scales_items.csv", path_data_csv="scales_data.csv"):
    """
    Load english Items & Data, create NEO×PID pairs and text pairs.
    Return: pairs, text_pairs, df_data
    """
    trait_to_domain = {
        "emotional lability": "NegativeAffect", "anxiousness": "NegativeAffect",
        "anxiety": "NegativeAffect", "separation insecurity": "NegativeAffect",
        "withdrawal": "Detachment", "intimacy avoidance": "Detachment", "intimicy avoidance": "Detachment",
        "anhedonia": "Detachment", "manipulativeness": "Antagonism", "deceitfulness": "Antagonism",
        "grandiosity": "Antagonism", "irresponsibility": "Disinhibition", "impulsivity": "Disinhibition",
        "distractibility": "Disinhibition", "eccentricity": "Psychoticism", "eccentrictiy": "Psychoticism",
        "perceptual dysregulation": "Psychoticism", "perceptual dysreg": "Psychoticism",
        "unusual beliefs": "Psychoticism", "perfectionism": "Anankastia",
        "rigid perfectionism": "Anankastia", "rigidity": "Anankastia", "orderliness": "Anankastia"
    }

    df_scales = pd.read_csv(path_items_csv)
    df_data = pd.read_csv(path_data_csv)

    neo = df_scales[df_scales["scaleID"] == "NEO"].copy()
    pid = df_scales[df_scales["scaleID"] == "PID"].copy()
    pid["domain"] = pid["type"].astype(str).str.lower().map(trait_to_domain)

    pairs = list(product(neo.itertuples(index=False), pid.itertuples(index=False)))
    text_pairs = [(n.item_en, p.item_en) for n, p in pairs]
    return pairs, text_pairs, df_data


def create_dataframe_en(pairs, similarities, df_data):
    """
    Build result DataFrame from pairs, similarities, and response data.
    """
    rows = []
    for (n, p), sim in zip(pairs, similarities):
        neo_id, pid_id = n.itemID, p.itemID
        if (neo_id in df_data.columns) and (pid_id in df_data.columns):
            sub = df_data[[neo_id, pid_id]].dropna()
            corr = sub.corr().iloc[0, 1] if len(sub) >= 2 else None
        else:
            corr = None

        rows.append({
            "itemNEO": neo_id,
            "neo_text": n.item_en,
            "neo_trait": n.type,
            "itemPID": pid_id,
            "pid_text": p.item_en,
            "pid_subscale": p.type,
            "pid_domain": getattr(p, "domain", None),
            "similarity_crossencoder": float(sim),
            "correlation": corr
        })
    return pd.DataFrame(rows)


def create_df_rerank_en(path_rerank, path_items, path_data):
    """
    Combines Similarity-Scores from Cohere Rerank with Item-Metadata and
    calculates correlations from response data.

    Args:
        path_rerank: Path to CSV with columns: itemNEO, itemPID, similarity_crossencoder
        path_items: Path to scales_items.csv
        path_data: Path to scales_data.csv

    Returns:
        DataFrame with Similarity + Metadata + Correlation
    """
    trait_to_domain = {
        "emotional lability": "NegativeAffect", "anxiousness": "NegativeAffect",
        "anxiety": "NegativeAffect", "separation insecurity": "NegativeAffect",
        "withdrawal": "Detachment", "intimacy avoidance": "Detachment", "intimicy avoidance": "Detachment",
        "anhedonia": "Detachment", "manipulativeness": "Antagonism", "deceitfulness": "Antagonism",
        "grandiosity": "Antagonism", "irresponsibility": "Disinhibition", "impulsivity": "Disinhibition",
        "distractibility": "Disinhibition", "eccentricity": "Psychoticism", "eccentrictiy": "Psychoticism",
        "perceptual dysregulation": "Psychoticism", "perceptual dysreg": "Psychoticism",
        "unusual beliefs": "Psychoticism", "perfectionism": "Anankastia",
        "rigid perfectionism": "Anankastia", "rigidity": "Anankastia", "orderliness": "Anankastia"
    }

    df_rerank = pd.read_csv(path_rerank)
    df_items = pd.read_csv(path_items)
    df_data = pd.read_csv(path_data)

    neo = df_items.query("scaleID == 'NEO'").rename(columns={
        "itemID": "itemNEO", "item_en": "neo_text", "type": "neo_trait"
    })[["itemNEO", "neo_text", "neo_trait"]]

    pid = df_items.query("scaleID == 'PID'").copy()
    pid["domain"] = pid["type"].str.lower().map(trait_to_domain)
    pid = pid.rename(columns={
        "itemID": "itemPID", "item_en": "pid_text", "type": "pid_subscale", "domain": "pid_domain"
    })[["itemPID", "pid_text", "pid_subscale", "pid_domain"]]

    # Merge: Similarities + Metadata
    df = (
        df_rerank
        .merge(neo, on="itemNEO", how="left")
        .merge(pid, on="itemPID", how="left")
    )

    # Calculate correlations
    def get_corr(row):
        a, b = row["itemNEO"], row["itemPID"]
        if a in df_data.columns and b in df_data.columns:
            sub = df_data[[a, b]].dropna()
            return sub.corr().iloc[0, 1] if len(sub) >= 2 else None
        return None

    df["correlation"] = df.apply(get_corr, axis=1)

    return df[[
        "itemNEO", "neo_text", "neo_trait",
        "itemPID", "pid_text", "pid_subscale", "pid_domain",
        "similarity_crossencoder", "correlation"
    ]]
