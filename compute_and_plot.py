
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D

BASE = "."
CE_DIR = os.path.join(BASE, "cross_encoder_data")
BE_DIR = os.path.join(BASE, "bi_encoder_data")
OUT_DIR = os.path.join(BASE, "output")
os.makedirs(OUT_DIR, exist_ok=True)


# GLM-Fit (repliziert R: glm(corr_abs ~ dist_z, family=quasibinomial()))
def _glm_binomial_irls(y, X, max_iter=100, tol=1e-10):
    """IRLS (Fisher scoring) fuer Binomial-GLM mit Logit-Link.
    Reproduziert exakt den Kernalgorithmus von R's glm(family=binomial())
    bzw. statsmodels GLM(family=Binomial()), ohne statsmodels-Abhaengigkeit."""
    n, p = X.shape
    mu = np.clip(y, 1e-6, 1 - 1e-6)
    eta = np.log(mu / (1 - mu))
    beta = np.zeros(p)

    for _ in range(max_iter):
        mu = 1 / (1 + np.exp(-eta))
        mu = np.clip(mu, 1e-10, 1 - 1e-10)
        w = mu * (1 - mu)
        z = eta + (y - mu) / w
        XtW = X.T * w
        beta_new = np.linalg.solve(XtW @ X, XtW @ z)
        eta_new = X @ beta_new
        if np.max(np.abs(beta_new - beta)) < tol:
            beta, eta = beta_new, eta_new
            break
        beta, eta = beta_new, eta_new

    mu = 1 / (1 + np.exp(-eta))
    mu = np.clip(mu, 1e-10, 1 - 1e-10)
    dev_i = 2 * (y * np.log(np.clip(y, 1e-10, 1) / mu) + (1 - y) * np.log(np.clip(1 - y, 1e-10, 1) / (1 - mu)))
    deviance = np.sum(dev_i)
    return beta, mu, deviance


def fit_quasibinomial(df_prepped):
    y = df_prepped["corr_abs"].clip(1e-6, 1 - 1e-6).values
    X = np.column_stack([np.ones(len(y)), df_prepped["dist_z"].values])
    n, p = X.shape

    beta, mu, deviance = _glm_binomial_irls(y, X)

    # Pearson-Dispersion (entspricht R's quasibinomial() / statsmodels scale="X2")
    pearson_chi2 = np.sum((y - mu) ** 2 / (mu * (1 - mu)))
    dispersion = pearson_chi2 / (n - p)

    w = mu * (1 - mu)
    cov_beta = dispersion * np.linalg.inv((X.T * w) @ X)
    se = np.sqrt(np.diag(cov_beta))
    t_vals = beta / se
    df_resid = n - p
    p_vals = 2 * (1 - stats.t.cdf(np.abs(t_vals), df_resid))

    # Null-Modell (nur Intercept) fuer McFadden's pseudo-R^2
    X0 = np.ones((n, 1))
    _, _, null_deviance = _glm_binomial_irls(y, X0)

    pseudo_r2 = 1 - deviance / null_deviance
    return beta[1], se[1], t_vals[1], p_vals[1], pseudo_r2


def prep(df, sim_col):
    g = (
        df.groupby(["neo_trait", "pid_domain"], as_index=False)
        .agg(corr=("correlation", "mean"), sim=(sim_col, "mean"))
    )
    g["dist"] = 1 - g["sim"]
    g["dist_z"] = (g["dist"] - g["dist"].mean()) / g["dist"].std(ddof=1)
    g["corr_abs"] = g["corr"].abs()
    return g


def fit_from_path(path, sim_col="similarity_crossencoder"):
    df = pd.read_csv(path)
    prepped = prep(df, sim_col)
    return fit_quasibinomial(prepped)


# Table 2: alle 12 Cross-Encoder-Modelle, GER + EN
ce_files = {
    "DistilRoBERTa Base":      "df_distilroberta_base.csv",
    "Electra":                 "df_electra.csv",
    "EttinX":                  "df_ettinx.csv",
    "MiniLM-L6 (de)":          "df_miniLM_L6_de.csv",
    "MiniLM-L6 v2":            "df_MiniLM_L6_v2.csv",
    "MiniLM-L12 (de)":         "df_miniLM_L12_de.csv",
    "ModernBERT CE Base":      "df_modern_ce_base.csv",
    "ModernBERT CE Large":     "df_modern_ce_large.csv",
    "Rerank Multilingual v3":  "df_rerank_multilingual_v3.csv",
    "RoBERTa Base":            "df_roberta_base.csv",
    "RoBERTa Large":           "df_roberta_large.csv",
    "TinyBERT Base":           "df_tinybert_base.csv",
}

objective_map = {
    "DistilRoBERTa Base": ("STS", "EN"),
    "Electra": ("IR", "EN"),
    "EttinX": ("STS", "EN"),
    "MiniLM-L6 (de)": ("IR", "EN/GER"),
    "MiniLM-L6 v2": ("IR", "EN"),
    "MiniLM-L12 (de)": ("IR", "EN/GER"),
    "ModernBERT CE Base": ("STS", "EN"),
    "ModernBERT CE Large": ("STS", "EN"),
    "Rerank Multilingual v3": ("Rerank", "Multi"),
    "RoBERTa Base": ("STS", "EN"),
    "RoBERTa Large": ("STS", "EN"),
    "TinyBERT Base": ("STS", "EN"),
}

rows = []
for name, fname in ce_files.items():
    ger_path = os.path.join(CE_DIR, fname)
    en_path = os.path.join(CE_DIR, "en_" + fname)
    b_g, se_g, t_g, p_g, r2_g = fit_from_path(ger_path)
    b_e, se_e, t_e, p_e, r2_e = fit_from_path(en_path)
    obj, lang = objective_map[name]
    rows.append(dict(model=name, objective=obj, train_lang=lang,
                      beta_ger=b_g, se_ger=se_g, t_ger=t_g, p_ger=p_g, r2_ger=r2_g,
                      beta_en=b_e, se_en=se_e, t_en=t_e, p_en=p_e, r2_en=r2_e))

table2 = pd.DataFrame(rows)
table2.to_csv(os.path.join(OUT_DIR, "table2_recomputed.csv"), index=False)
print("=== Table 2 (aus CSVs neu berechnet) ===")
print(table2[["model", "beta_ger", "p_ger", "r2_ger", "beta_en", "p_en", "r2_en"]].round(3).to_string(index=False))



# Table 3: Cross- vs. Bi-Encoder, 3 Modellfamilien

be_pairs = {
    "MiniLM-L6": dict(
        ce_ger=os.path.join(CE_DIR, "df_MiniLM_L6_v2.csv"),
        ce_en=os.path.join(CE_DIR, "en_df_MiniLM_L6_v2.csv"),
        be_ger=os.path.join(BE_DIR, "df_de_MiniLM_L6_v2_biencoder.csv"),
        be_en=os.path.join(BE_DIR, "df_en_MiniLM_L6_v2_biencoder.csv"),
    ),
    "ModernBERT": dict(
        ce_ger=os.path.join(CE_DIR, "df_modern_ce_large.csv"),
        ce_en=os.path.join(CE_DIR, "en_df_modern_ce_large.csv"),
        be_ger=os.path.join(BE_DIR, "df_de_ModernBERT_base_biencoder.csv"),
        be_en=os.path.join(BE_DIR, "df_en_ModernBERT_base_biencoder.csv"),
    ),
    "RoBERTa": dict(
        ce_ger=os.path.join(CE_DIR, "df_roberta_large.csv"),
        ce_en=os.path.join(CE_DIR, "en_df_roberta_large.csv"),
        be_ger=os.path.join(BE_DIR, "df_de_roberta_large_biencoder.csv"),
        be_en=os.path.join(BE_DIR, "df_en_roberta_large_biencoder.csv"),
    ),
}

rows3 = []
for name, paths in be_pairs.items():
    b_cg, se_cg, t_cg, p_cg, r2_cg = fit_from_path(paths["ce_ger"], "similarity_crossencoder")
    b_ce, se_ce, t_ce, p_ce, r2_ce = fit_from_path(paths["ce_en"], "similarity_crossencoder")
    b_bg, se_bg, t_bg, p_bg, r2_bg = fit_from_path(paths["be_ger"], "similarity_biencoder")
    b_be, se_be, t_be, p_be, r2_be = fit_from_path(paths["be_en"], "similarity_biencoder")
    rows3.append(dict(model=name,
                       beta_ce_ger=b_cg, p_ce_ger=p_cg, r2_ce_ger=r2_cg,
                       beta_ce_en=b_ce, p_ce_en=p_ce, r2_ce_en=r2_ce,
                       beta_be_ger=b_bg, p_be_ger=p_bg, r2_be_ger=r2_bg,
                       beta_be_en=b_be, p_be_en=p_be, r2_be_en=r2_be))

table3 = pd.DataFrame(rows3)
table3.to_csv(os.path.join(OUT_DIR, "table3_recomputed.csv"), index=False)
print("\n=== Table 3 (aus CSVs neu berechnet) ===")
print(table3.round(3).to_string(index=False))



# Plot

apa_font = "DejaVu Sans"
for candidate in ["Arial", "Liberation Sans", "Helvetica"]:
    if any(candidate in f.name for f in fm.fontManager.ttflist):
        apa_font = candidate
        break
plt.rcParams['font.family'] = apa_font
plt.rcParams['font.size'] = 11
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.labelcolor'] = '#000000'
plt.rcParams['text.color'] = '#000000'


obj_gray = {"STS": "#666666", "IR": "#7E7E7E", "Rerank": "#949494"}
arch_gray = {"Cross-Encoder": "#6E6E6E", "Bi-Encoder": "#C4C4C4"}

order_records = []
for obj in ["STS", "IR", "Rerank"]:
    sub = table2[table2.objective == obj].copy()
    sub["mean_r2"] = (sub.r2_ger + sub.r2_en) / 2
    sub = sub.sort_values("mean_r2", ascending=False)
    order_records.append(sub)
table2_ordered = pd.concat(order_records).reset_index(drop=True)

fig = plt.figure(figsize=(11.5, 15.5))
gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.5], hspace=0.55)


# Panel A 
axA = fig.add_subplot(gs[0])
n = len(table2_ordered)


GROUP_GAP = 1.9
ROW_STEP = 1.0

y_positions = []
group_bounds = {}
y_cursor = 0.0
prev_obj = None
for _, row in table2_ordered.iterrows():
    if prev_obj is not None and row.objective != prev_obj:
        y_cursor -= GROUP_GAP
    y_positions.append(y_cursor)
    group_bounds.setdefault(row.objective, []).append(y_cursor)
    y_cursor -= ROW_STEP
    prev_obj = row.objective
y_positions = np.array(y_positions)

X_MAX_A = 0.40


group_label_names = {"STS": "STS-tuned models", "IR": "Information Retrieval (IR)", "Rerank": "Reranker (IR)"}
group_order = ["STS", "IR", "Rerank"]
band_pad = ROW_STEP * 0.6
for obj in group_order:
    ys = group_bounds[obj]
    y_top = max(ys) + band_pad
    y_bot = min(ys) - band_pad
    axA.axhspan(y_bot, y_top, xmin=0, xmax=1, color=obj_gray[obj], alpha=0.12, zorder=0, lw=0)

for i, (_, row) in enumerate(table2_ordered.iterrows()):
    y = y_positions[i]
    color = obj_gray[row.objective]
    axA.plot([row.r2_ger, row.r2_en], [y, y], color=color, lw=1.8, alpha=0.7, zorder=2)
    axA.scatter(row.r2_ger, y, s=150, marker='o',
                facecolor=color if row.p_ger < .05 else 'white',
                edgecolor=color, linewidth=1.6, zorder=3)
    axA.scatter(row.r2_en, y, s=150, marker='^',
                facecolor=color if row.p_en < .05 else 'white',
                edgecolor=color, linewidth=1.6, zorder=3)

lang_tag = {"EN": "EN", "EN/GER": "EN/GER"}
labels = [
    f"{r.model}  ({lang_tag[r.train_lang]})" if r.train_lang != "Multi" else r.model
    for _, r in table2_ordered.iterrows()
]
axA.set_yticks(y_positions)
axA.set_yticklabels(labels, fontsize=10.5)
axA.set_xlabel(r"McFadden's pseudo-$\mathit{R}^2$", fontsize=11.5)
axA.set_xlim(0, X_MAX_A)
axA.set_ylim(y_positions.min() - 1.3, y_positions.max() + 1.3)
axA.axvline(0, color='#999', lw=0.8, zorder=1)


for obj in group_order:
    ys = group_bounds[obj]
    y_top = max(ys) + band_pad
    axA.text(X_MAX_A - 0.005, y_top - 0.3, group_label_names[obj], fontsize=10, fontweight='bold',
              color='#404040', ha='right', va='top')

axA.text(0.0, 1.03, "A", fontsize=15, fontweight='bold', ha='left', va='bottom',
          color='black', transform=axA.transAxes)

leg_elems = [
    Line2D([0], [0], marker='o', color='none', markerfacecolor='#555', markeredgecolor='#555',
           markersize=10, label='German items'),
    Line2D([0], [0], marker='^', color='none', markerfacecolor='#555', markeredgecolor='#555',
           markersize=10, label='English items'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor='#555', markeredgecolor='#555',
           markersize=10, label=r'filled: $\mathit{p} < .05$'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor='#555',
           markersize=10, label='open: n.s. (p ≥ .05)'),
]
axA.legend(handles=leg_elems, loc='upper center', bbox_to_anchor=(0.5, -0.09),
           ncol=4, frameon=False, fontsize=9.5)
axA.spines[['top', 'right']].set_visible(False)
axA.tick_params(axis='both', colors='#333333')


# Panel B 

axB = fig.add_subplot(gs[1])


b_rows = []
for _, row in table3.iterrows():
    b_rows.append(dict(model=row.model, arch="Cross-Encoder", lang="GER", r2=row.r2_ce_ger, p=row.p_ce_ger))
    b_rows.append(dict(model=row.model, arch="Cross-Encoder", lang="EN",  r2=row.r2_ce_en,  p=row.p_ce_en))
    b_rows.append(dict(model=row.model, arch="Bi-Encoder",    lang="GER", r2=row.r2_be_ger, p=row.p_be_ger))
    b_rows.append(dict(model=row.model, arch="Bi-Encoder",    lang="EN",  r2=row.r2_be_en,  p=row.p_be_en))
table3_long = pd.DataFrame(b_rows)

models_order = list(be_pairs.keys())
combos = [("Cross-Encoder", "GER"), ("Cross-Encoder", "EN"),
          ("Bi-Encoder", "GER"), ("Bi-Encoder", "EN")]

bar_h = 0.8          # Höhe eines einzelnen horizontalen Balkens
row_step_b = 1.0      # Abstand zwischen Balken innerhalb einer Modellgruppe
group_gap_b = 1.2     # zusätzlicher Abstand zwischen Modellgruppen

y_ticks_b, y_labels_b = [], []
row_label_pos = []  
y_cursor_b = 0.0

for model in models_order:
    sub = table3_long[table3_long.model == model]
    group_ys = []
    for arch, lang in combos:
        r = sub[(sub.arch == arch) & (sub.lang == lang)].iloc[0]
        y = y_cursor_b
        hatch = '' if r.p < .05 else '///'
        axB.barh(y, r.r2, height=bar_h, color=arch_gray[arch],
                 edgecolor='#333333', linewidth=1.0, hatch=hatch, zorder=3)
        short = f"{'CE' if arch == 'Cross-Encoder' else 'BE'}-{lang}"
        row_label_pos.append((y, short))
        group_ys.append(y)
        y_cursor_b -= row_step_b
    y_ticks_b.append(np.mean(group_ys))
    y_labels_b.append(model)
    y_cursor_b -= group_gap_b

x_max_b = table3_long.r2.max() * 1.25

axB.set_yticks(y_ticks_b)
axB.set_yticklabels(y_labels_b, fontsize=11, fontweight='bold')
axB.tick_params(axis='y', pad=8) 
axB.set_xlabel(r"McFadden's pseudo-$\mathit{R}^2$", fontsize=11.5)
axB.set_xlim(0, x_max_b)
axB.invert_yaxis()
axB.axvline(0, color='#999', lw=0.8)
axB.spines[['top', 'right']].set_visible(False)
axB.tick_params(axis='both', colors='#333333')

axB.text(0.0, 1.05, "B", fontsize=15, fontweight='bold', ha='left', va='bottom',
          color='black', transform=axB.transAxes)

leg_elems_b = [
    mpatches.Patch(facecolor=arch_gray["Cross-Encoder"], edgecolor='#333333', label='Cross-Encoder'),
    mpatches.Patch(facecolor=arch_gray["Bi-Encoder"], edgecolor='#333333', label='Bi-Encoder'),
    mpatches.Patch(facecolor='white', edgecolor='#333333', hatch='', label=r'$\mathit{p} < .05$'),
    mpatches.Patch(facecolor='white', edgecolor='#333333', hatch='///', label='n.s. (p ≥ .05)'),
]
axB.legend(handles=leg_elems_b, loc='upper center', bbox_to_anchor=(0.5, -0.22),
           ncol=4, frameon=False, fontsize=9.5)

fig.savefig(os.path.join(OUT_DIR, "figure_apa.png"), dpi=300, bbox_inches='tight', facecolor='white')
print(f"\nGrafik gespeichert unter: {os.path.join(OUT_DIR, 'figure.png')}")