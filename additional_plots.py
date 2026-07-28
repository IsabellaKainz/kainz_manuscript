import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.font_manager as fm
from matplotlib.lines import Line2D


df  = pd.read_csv("data/cross_encoder_data/df_modern_ce_large.csv")

# Heatmap of correlations between NEO and PID traits
neo = ["Neuroticism","Extraversion","Openness","Agreeableness","Conscientiousness"]
pid = ["NegativeAffect","Detachment","Antagonism","Disinhibition","Psychoticism","Anankastia"]

tab = (df.assign(corrs=df["correlation"].abs())
         .pivot_table(index="neo_trait", columns="pid_domain", values="corrs", aggfunc="mean")
         .reindex(index=neo, columns=pid))

plt.imshow(tab.values, aspect="auto")
plt.xticks(range(tab.shape[1]), tab.columns, rotation=45, ha="right", fontsize=8)
plt.yticks(range(tab.shape[0]), tab.index, fontsize=9)
plt.colorbar(label="Mean Correlation")
plt.xlabel("PID traits"); plt.ylabel("NEO traits")
plt.tight_layout()
plt.savefig("plots/neo_pid_heatmap.png", dpi=300, bbox_inches="tight")

# Barplot of correlations between NEO and PID traits
plt.figure(figsize=(8, 5))
sns.barplot(
    data=df, 
    x="pid_domain", 
    y="correlation", 
    hue="neo_trait", 
    palette="viridis", 
    dodge=True,
    ci=None 
)

plt.xlabel("PID trait")
plt.ylabel("Correlation")
plt.legend(title="NEO trait")
sns.despine()
plt.tight_layout()
plt.savefig("plots/neo_pid_correlations.png", dpi=300)
plt.show()


BASE = "."
DATA_DIR = os.path.join(BASE, "data")
OUT_DIR = os.path.join(BASE, "plots")
os.makedirs(OUT_DIR, exist_ok=True)


# Comparison of Bi and Cross-Encoder models for EN and DE items
# All statistical modeling happens in CrossEncoderAnalysis.Rmd (mixed-effects models via utilities.R). 
table2 = pd.read_csv(os.path.join(DATA_DIR, "table2_mixedmodel.csv"))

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

R2_LABEL = r"$\mathit{R}^2$"
obj_gray = {"STS": "#666666", "IR": "#7E7E7E", "Rerank": "#949494"}

order_records = []
for obj in ["STS", "IR", "Rerank"]:
    sub = table2[table2.objective == obj].copy()
    sub["mean_r2"] = (sub.r2_ger + sub.r2_en) / 2
    sub = sub.sort_values("mean_r2", ascending=False)
    order_records.append(sub)
table2_ordered = pd.concat(order_records).reset_index(drop=True)

fig = plt.figure(figsize=(11.5, 10.5))
ax = fig.add_subplot(111)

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

X_MAX = max(0.40, table2_ordered[["r2_ger", "r2_en"]].values.max() * 1.15)

group_label_names = {"STS": "STS-tuned models", "IR": "Information Retrieval (IR)", "Rerank": "Reranker (IR)"}
group_order = ["STS", "IR", "Rerank"]
band_pad = ROW_STEP * 0.6
for obj in group_order:
    ys = group_bounds[obj]
    y_top = max(ys) + band_pad
    y_bot = min(ys) - band_pad
    ax.axhspan(y_bot, y_top, xmin=0, xmax=1, color=obj_gray[obj], alpha=0.12, zorder=0, lw=0)

for i, (_, row) in enumerate(table2_ordered.iterrows()):
    y = y_positions[i]
    color = obj_gray[row.objective]
    ax.plot([row.r2_ger, row.r2_en], [y, y], color=color, lw=1.8, alpha=0.7, zorder=2)
    ax.scatter(row.r2_ger, y, s=150, marker='o',
               facecolor=color if row.p_ger < .05 else 'white',
               edgecolor=color, linewidth=1.6, zorder=3)
    ax.scatter(row.r2_en, y, s=150, marker='^',
               facecolor=color if row.p_en < .05 else 'white',
               edgecolor=color, linewidth=1.6, zorder=3)

lang_tag = {"EN": "EN", "EN/GER": "EN/GER"}
labels = [
    f"{r.model}  ({lang_tag[r.train_lang]})" if r.train_lang != "Multi" else r.model
    for _, r in table2_ordered.iterrows()
]
ax.set_yticks(y_positions)
ax.set_yticklabels(labels, fontsize=10.5)
ax.set_xlabel(R2_LABEL, fontsize=11.5)
ax.set_xlim(0, X_MAX)
ax.set_ylim(y_positions.min() - 1.3, y_positions.max() + 1.3)
ax.axvline(0, color='#999', lw=0.8, zorder=1)

for obj in group_order:
    ys = group_bounds[obj]
    y_top = max(ys) + band_pad
    ax.text(X_MAX - 0.005, y_top - 0.3, group_label_names[obj], fontsize=10, fontweight='bold',
            color='#404040', ha='right', va='top')

leg_elems = [
    Line2D([0], [0], marker='o', color='none', markerfacecolor='#555', markeredgecolor='#555',
           markersize=10, label='German items'),
    Line2D([0], [0], marker='^', color='none', markerfacecolor='#555', markeredgecolor='#555',
           markersize=10, label='English items'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor='#555', markeredgecolor='#555',
           markersize=10, label=r'filled: $\mathit{p} < .05$'),
    Line2D([0], [0], marker='o', color='none', markerfacecolor='white', markeredgecolor='#555',
           markersize=10, label='open: n.s. (p \u2265 .05)'),
]
ax.legend(handles=leg_elems, loc='upper center', bbox_to_anchor=(0.5, -0.09),
          ncol=4, frameon=False, fontsize=9.5)
ax.spines[['top', 'right']].set_visible(False)
ax.tick_params(axis='both', colors='#333333')

out_path = os.path.join(OUT_DIR, "encoder_comparison.png")
fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Plots saved to: {out_path}")
