

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NEO_TRAIT_DE = {
    "Neuroticism":        "Neurotizismus",
    "Extraversion":       "Extraversion",
    "Openness":           "Offenheit für Erfahrung",
    "Agreeableness":      "Verträglichkeit",
    "Conscientiousness":  "Gewissenhaftigkeit",
}
PID_DOMAIN_DE = {
    "NegativeAffect":  "Negative Affekt",
    "Detachment":      "Distanziertheit",
    "Antagonism":      "Antagonismus",
    "Disinhibition":   "Enthemmtheit",
    "Psychoticism":    "Psychotizismus",
    "Anankastia":      "Zwanghaftigkeit",
}
NEO_ORDER = ["Neuroticism", "Extraversion", "Openness", "Agreeableness", "Conscientiousness"]
PID_ORDER = ["NegativeAffect", "Detachment", "Antagonism", "Disinhibition", "Psychoticism", "Anankastia"]
MARKERS = {"NegativeAffect": "o", "Detachment": "s", "Antagonism": "^",
           "Disinhibition": "D", "Psychoticism": "v", "Anankastia": "P"}

GRAY = "#a3a3a3"
GRAY_EDGE = "#7a7a7a"

# Hervorzuhebende NEO-PID-Paare: (Domaene, Farbe)
HIGHLIGHT = {
    "Neuroticism":       ("NegativeAffect", "#B23A48"),
    "Extraversion":      ("Detachment",     "#2E75B6"),
    "Openness":          (None, None),
    "Agreeableness":     (None, None),
    "Conscientiousness": ("Disinhibition",  "#C87F0A"),
}

# kurze Panel-Anmerkung fuer Openness (keine Uebereinstimmung)
PANEL_NOTE = {
    "Openness": "keine Domäne zeigt\nÄhnlichkeit + Korrelation",
}


def prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    g = df.groupby(["neo_trait", "pid_domain"], as_index=False).agg(
        corr=("correlation", "mean"), sim=("similarity_crossencoder", "mean"))
    g["sim_z"] = (g["sim"] - g["sim"].mean()) / g["sim"].std(ddof=1)
    g["corr_abs"] = g["corr"].abs()
    return g


def plot_small_multiples(csv_path, model_name, out_png=None, out_pdf=None):
    g = prepare_data(csv_path)

    x_all, y_all = g["sim_z"].values, g["corr_abs"].values
    x_pad = (x_all.max() - x_all.min()) * 0.14
    y_pad = (y_all.max() - y_all.min()) * 0.14
    xlim = (x_all.min() - x_pad, x_all.max() + x_pad)
    ylim = (y_all.min() - y_pad, y_all.max() + y_pad)

    fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.9), dpi=300, sharey=True, sharex=True)
    fig.patch.set_facecolor("white")

    for ax, trait in zip(axes, NEO_ORDER):
        sub = g[g["neo_trait"] == trait]
        hl_domain, hl_color = HIGHLIGHT[trait]

        for _, r in sub.iterrows():
            is_hl = r["pid_domain"] == hl_domain
            ax.scatter(
                r["sim_z"], r["corr_abs"],
                s=140, marker=MARKERS[r["pid_domain"]],
                facecolor=hl_color if is_hl else GRAY,
                edgecolor="white" if is_hl else GRAY_EDGE,
                linewidth=1.1 if is_hl else 0.7,
                zorder=4 if is_hl else 2,
                alpha=1.0 if is_hl else 0.85,
            )
            if is_hl:
                ax.scatter(r["sim_z"], r["corr_abs"], s=310, facecolor="none",
                           edgecolor=hl_color, linewidth=2.0, zorder=3)

        if hl_domain is not None:
            hl_row = sub[sub["pid_domain"] == hl_domain].iloc[0]
            ax.annotate(
                PID_DOMAIN_DE[hl_domain],
                xy=(hl_row["sim_z"], hl_row["corr_abs"]),
                xytext=(hl_row["sim_z"] - x_pad*0.1, hl_row["corr_abs"] + y_pad*0.65),
                fontsize=10.8, color=hl_color, fontweight="bold",
                ha="right" if trait == "Neuroticism" else "left", va="bottom",
            )

        ax.set_title(NEO_TRAIT_DE[trait], fontsize=13.5, fontweight="bold", pad=10)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9.5)
        ax.grid(axis="both", linestyle=":", alpha=0.25)

    axes[0].set_ylabel("Absolute Antwort-Korrelation", fontsize=11.5)
    fig.text(0.5, -0.03, "Semantische Ähnlichkeit", ha="center", fontsize=11.5)

    # gemeinsame Form-Legende (PID-5-Domaene) unten
    shape_handles = [
        Line2D([0], [0], marker=MARKERS[d], color="none", markerfacecolor="#777777",
               markeredgecolor="#777777", markersize=9.5, label=PID_DOMAIN_DE[d])
        for d in PID_ORDER
    ]
    fig.legend(handles=shape_handles, title="PID-5-Domäne (Form)", loc="lower center",
               ncol=6, fontsize=10, title_fontsize=10.5, frameon=False,
               bbox_to_anchor=(0.5, -0.16))

    fig.suptitle(f"Ähnlichkeit vs. Korrelation nach NEO-FFI Skalen — {model_name}",
                 fontsize=16.5, fontweight="bold", y=1.08)

    plt.tight_layout()
    if out_png:
        plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    if out_pdf:
        plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot_small_multiples(
        csv_path="cross_encoder_data/df_modern_ce_large.csv",
        model_name="ModernCE Large",
        out_png="plots/plot_scales.png",
    )