"""
Cross-Encoder Vergleich
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def fit_quasibinomial_glm(x, y, max_iter=100, tol=1e-10):
    X = np.column_stack([np.ones_like(x), x])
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
        if np.max(np.abs(eta_new - eta)) < tol:
            beta, eta = beta_new, eta_new
            break
        beta, eta = beta_new, eta_new

    mu = 1 / (1 + np.exp(-eta))
    mu = np.clip(mu, 1e-10, 1 - 1e-10)
    w = mu * (1 - mu)
    XtW = X.T * w
    cov_unscaled = np.linalg.inv(XtW @ X)

    pearson_resid = (y - mu) / np.sqrt(mu * (1 - mu))
    df_resid = n - p
    dispersion = np.sum(pearson_resid ** 2) / df_resid   # quasibinomial dispersion
    cov = cov_unscaled * dispersion
    se = np.sqrt(np.diag(cov))
    tval = beta / se
    pval = 2 * (1 - stats.t.cdf(np.abs(tval), df_resid))

    yc, muc = np.clip(y, 1e-10, 1 - 1e-10), np.clip(mu, 1e-10, 1 - 1e-10)
    deviance = np.sum(2 * (yc * np.log(yc / muc) + (1 - yc) * np.log((1 - yc) / (1 - muc))))
    mu0 = np.mean(y)
    mu0c = np.clip(mu0, 1e-10, 1 - 1e-10)
    null_deviance = np.sum(2 * (yc * np.log(yc / mu0c) + (1 - yc) * np.log((1 - yc) / (1 - mu0c))))
    pseudo_r2 = 1 - deviance / null_deviance

    return {
        "estimate": beta[1], "std_error": se[1], "t_value": tval[1],
        "p_value": pval[1], "pseudo_r2": pseudo_r2,
        "df_resid": df_resid, "dispersion": dispersion, "intercept": beta[0],
    }



DATA_DIR = "cross_encoder_data/"  

FILES = {
    "TinyBERT":               "df_tinybert_base.csv",
    "DistilRoBERTa":           "df_distilroberta_base.csv",
    "RoBERTa Base":            "df_roberta_base.csv",
    "RoBERTa Large":           "df_roberta_large.csv",
    "ModernCE Base":           "df_modern_ce_base.csv",
    "ModernCE Large":          "df_modern_ce_large.csv",
    "Ettin-X":                 "df_ettinx.csv",
    "MiniLM-L6 v2":            "df_MiniLM_L6_v2.csv",
    "ELECTRA":                 "df_electra.csv",
    "MiniLM-L6 de":            "df_miniLM_L6_de.csv",
    "MiniLM-L12 de":           "df_miniLM_L12_de.csv",
    "Rerank Multilingual v3":  "df_rerank_multilingual_v3.csv",
}

# Metadaten: Backbone-Parameter (Millionen), Trainingsziel, Sprache
META = {
    "TinyBERT":               dict(train="STS", lang="Englisch",     params=14.4),
    "DistilRoBERTa":           dict(train="STS", lang="Englisch",     params=82.1),
    "RoBERTa Base":            dict(train="STS", lang="Englisch",     params=125),
    "RoBERTa Large":           dict(train="STS", lang="Englisch",     params=355),
    "ModernCE Base":           dict(train="STS", lang="Englisch",     params=149),
    "ModernCE Large":          dict(train="STS", lang="Englisch",     params=395),
    "Ettin-X":                 dict(train="STS", lang="Englisch",     params=149),
    "MiniLM-L6 v2":            dict(train="IR",  lang="Englisch",     params=22.7),
    "ELECTRA":                 dict(train="IR",  lang="Englisch",     params=110),
    "MiniLM-L6 de":            dict(train="IR",  lang="Multilingual", params=100),
    "MiniLM-L12 de":           dict(train="IR",  lang="Multilingual", params=100),
    "Rerank Multilingual v3":  dict(train="IR",  lang="Multilingual", params=np.nan),
}


def fit_all_models(data_dir=DATA_DIR, files=FILES, meta=META):
    results = []
    for name, fname in files.items():
        df = pd.read_csv(data_dir + fname)
        g = df.groupby(["neo_trait", "pid_domain"], as_index=False).agg(
            corr=("correlation", "mean"),
            sim=("similarity_crossencoder", "mean"),
        )
        g["sim_z"] = (g["sim"] - g["sim"].mean()) / g["sim"].std(ddof=1)
        g["corr_abs"] = g["corr"].abs().clip(1e-6, 1 - 1e-6)

        res = fit_quasibinomial_glm(g["sim_z"].values, g["corr_abs"].values)
        res["model"] = name
        res.update(meta[name])
        results.append(res)

    resdf = pd.DataFrame(results)
    resdf["sig"] = resdf["p_value"] < 0.05
    resdf["stars"] = resdf["p_value"].apply(
        lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
    )
    return resdf


COL_ENGLISCH = "#8856a7"
COL_MULTI = "#2b8cbe"
COL_R2_BAR = "#9a9a9a"        # neutrales Grau fuer alle R^2-Balken
COL_R2_BAR_EDGE = "#6e6e6e"   # etwas dunklerer Rand
MARKER_MAP = {"STS": "o", "IR": "D"}                       # Symbol = Trainingsziel
COLOR_MAP = {"Englisch": COL_ENGLISCH, "Multilingual": COL_MULTI}  # Farbe = Sprache


def format_params(p):
    if pd.isna(p):
        return "n/a"
    return f"{p:.0f}M" if p >= 10 else f"{p:.1f}M"


def make_plot(df, out_png="cross_encoder_vergleich.png", out_pdf="cross_encoder_vergleich.pdf"):
    # Sortierung: bestes Pseudo-R^2 oben
    df = df.sort_values("pseudo_r2", ascending=False).reset_index(drop=True)
    df["y"] = np.arange(len(df))[::-1]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.5, 7.4), dpi=300,
        gridspec_kw={"width_ratios": [2.5, 1], "wspace": 0.06},
        sharey=True,
    )
    fig.patch.set_facecolor("white")

    
    ax1.axvline(0, color="#888888", linewidth=1, linestyle="--", zorder=1)

    for _, r in df.iterrows():
        c = COLOR_MAP[r["lang"]]
        m = MARKER_MAP[r["train"]]
        lw = 2.4 if r["sig"] else 1.4
        alpha_err = 1.0 if r["sig"] else 0.5

        ax1.errorbar(
            r["estimate"], r["y"], xerr=r["std_error"],
            fmt="none", ecolor=c, elinewidth=lw, capsize=4, capthick=lw,
            alpha=alpha_err, zorder=2,
        )
        facecolor = c if r["sig"] else "white"
        ax1.scatter(
            r["estimate"], r["y"], s=190, marker=m,
            facecolor=facecolor, edgecolor=c, linewidth=2.2, zorder=3,
        )
        label_x = r["estimate"] + r["std_error"] + 0.015
        ax1.text(label_x, r["y"], r["stars"], va="center", ha="left",
                  fontsize=11, color="#333333", fontweight="bold")

    # y-Achsenbeschriftung: Modellname + Parameter-Spalte
    ytick_labels = [f'{r["model"]}   {format_params(r["params"])}' for _, r in df.iterrows()]
    ax1.set_yticks(df["y"])
    ax1.set_yticklabels(ytick_labels, fontsize=12)
    ax1.set_xlabel("Effektstärke", fontsize=11.5)
    ax1.set_ylim(-0.8, len(df) - 0.2)
    ax1.tick_params(axis="x", labelsize=11)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.set_title("", fontsize=13, fontweight="bold", pad=12)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # rechtes Panel: Pseudo-R^2 -- einheitlich grau, keine Unterscheidung nach Trainingsziel
    ax2.barh(df["y"], df["pseudo_r2"], color=COL_R2_BAR, alpha=0.9, height=0.6,
              edgecolor=COL_R2_BAR_EDGE, linewidth=0.6)
    for _, r in df.iterrows():
        ax2.text(r["pseudo_r2"] + 0.008, r["y"], f'{r["pseudo_r2"]:.2f}',
                  va="center", ha="left", fontsize=10.5, color="#333333")

    ax2.set_xlabel("Pseudo-$R^2$\n", fontsize=11.5)
    ax2.set_xlim(0, max(df["pseudo_r2"]) * 1.35)
    ax2.spines[["top", "right", "left"]].set_visible(False)
    ax2.tick_params(axis="y", left=False)
    ax2.set_title("", fontsize=12.8, fontweight="bold", pad=12)
    ax2.grid(axis="x", linestyle=":", alpha=0.4)

    # Legende
    legend_elements = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", markeredgecolor="#999999",
               markersize=12, label="STS-trainiert"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#999999", markeredgecolor="#999999",
               markersize=11, label="IR/Reranking-trainiert"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_ENGLISCH, markeredgecolor=COL_ENGLISCH,
               markersize=13, label="Englisch (monolingual)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=COL_MULTI, markeredgecolor=COL_MULTI,
               markersize=13, label="Multilingual"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", markeredgecolor="#999999",
               markersize=12, label="gefüllt = signifikant (p<.05)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#999999",
               markersize=12, label="hohl = nicht signifikant"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=11,
               frameon=False, bbox_to_anchor=(0.5, -0.06))

    fig.suptitle(
        "Cross-Encoder-Vergleich (n=12 Modelle)\n"
        "",
        fontsize=15, fontweight="bold", y=1.05,
    )

    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(out_pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    model_stats = fit_all_models()
    print(model_stats[["model", "estimate", "std_error", "p_value", "pseudo_r2", "params", "train", "lang"]]
          .sort_values("pseudo_r2", ascending=False).to_string(index=False))
    make_plot(model_stats)