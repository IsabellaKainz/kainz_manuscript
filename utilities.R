# LIbrary functions for fitting and plotting


library(dplyr)
library(nlme)

# model fit function
fit_model <- function(path) {
  df <- read.table(path, sep=",", header=T)
  
  df_prepped <- df |>
    dplyr::group_by(neo_trait, pid_domain, .drop = FALSE) |>
    dplyr::summarize(
      corr = mean(correlation, na.rm = TRUE),
      sim  = mean(similarity_crossencoder, na.rm = TRUE),
      .groups = "drop"
    ) |>
    dplyr::mutate(
      dist = 1 - sim,                   # calculate semantic distance
      dist_z = as.numeric(scale(dist)), # z-standardization
      corr_abs = abs(corr) # absolute
    )
  
  # change to z-transformed model with repeated measurements for items
  #mod <- glm(corr_abs ~ dist_z, data = df_prepped, family = quasibinomial())
  mod <- nlme::lme(
    atanh(corr_abs) ~ dist_z,
    random = list(g = pdBlocked(list(pdIdent(~ neo_trait  - 1),
                                     pdIdent(~ pid_domain - 1)))),
    data   = df_prepped |> mutate(g = as.factor(1)),
    method = "REML"
  )
  return(mod)
}

fit_cross_model <- function(path) {
  #df <- read.table(path, sep=",", header=T)
  df <- readr::read_csv(path, show_col_types = F)
  
  df_prepped <- df |>
    dplyr::group_by(neo_trait, pid_domain, .drop = FALSE) |>
    dplyr::summarize(
      corr = mean(correlation, na.rm = TRUE),
      sim  = mean(similarity_crossencoder, na.rm = TRUE),
      .groups = "drop"
    ) |>
    dplyr::mutate(
      dist = 1 - sim,                   # calculate semantic distance
      dist_z = as.numeric(scale(dist)), # z-standardization
      corr_abs = abs(corr) # absolute
    )

  # decomment this to have quasibinomial  
  # mod <- glm(corr_abs ~ dist_z, data = df_prepped, family = quasibinomial())
  mod <- nlme::lme(
    atanh(corr_abs) ~ dist_z,
    random = list(g = pdBlocked(list(pdIdent(~ neo_trait  - 1),
                                     pdIdent(~ pid_domain - 1)))),
    data   = df_prepped |> mutate(g = as.factor(1)),
    method = "REML"
  )
  return(mod)
}

# model fit function bi encoder
fit_bi_model <- function(path) {
  # df <- read.table(path, sep=",", header=T)
  df <- readr::read_csv(path, show_col_types = F)
  
  df_prepped <- df |>
    dplyr::group_by(neo_trait, pid_domain, .drop = FALSE) |>
    dplyr::summarize(
      corr = mean(correlation, na.rm = TRUE),
      sim  = mean(similarity_biencoder, na.rm = TRUE),
      .groups = "drop"
    ) |>
    dplyr::mutate(
      dist = 1 - sim,                   # calculate semantic distance
      dist_z = as.numeric(scale(dist)), # z-standardization
      corr_abs = abs(corr) # absolute
    )
  
  # decomment this to get binomial model
  # mod <- glm(corr_abs ~ dist_z, data = df_prepped, family = quasibinomial())
  mod <- nlme::lme(
    atanh(corr_abs) ~ dist_z,
    random = list(g = pdBlocked(list(pdIdent(~ neo_trait  - 1),
                                     pdIdent(~ pid_domain - 1)))),
    data   = df_prepped |> mutate(g = as.factor(1)),
    method = "REML"
  )
  return(mod)
}


## Extract model info function
extract_model_info <- function(model, name) {
  coef_table <- summary(model)$tTable
  vc <- VarCorr(model)
  variances <- as.numeric(unique(vc[,"Variance"]))
  sigma2_group <- sum(variances[1:2])
  sigma2_e     <- variances[3]
  sigma2_f     <- var(predict(model, level = 0))
  
  data.frame(
    model      = name,
    estimate   = coef_table["dist_z", "Value"],
    std_error  = coef_table["dist_z", "Std.Error"],
    t_value    = coef_table["dist_z", "t-value"],
    p_value    = coef_table["dist_z", "p-value"],
    pseudo_r2  = sigma2_f / (sigma2_f + sigma2_group + sigma2_e)
  )
}

# Plot Function
plot_model <- function(path, model, model_name = "Modell") {
  df <- read.table(path, sep=",", header=T)
  
  df_prepped <- df |>
    dplyr::group_by(neo_trait, pid_domain, .drop = FALSE) |>
    dplyr::summarize(
      corr = mean(correlation, na.rm = TRUE),
      sim  = mean(similarity_crossencoder, na.rm = TRUE),
      .groups = "drop"
    ) |>
    dplyr::mutate(
      dist = 1 - sim,
      dist_z = as.numeric(scale(dist)),
      corr_abs = pmin(pmax(abs(corr), 1e-6), 1 - 1e-6),  # wichtig für quasibinomial
      pred = fitted(model)
    )
  
  library(ggplot2)
  library(viridis)
  
  ggplot(df_prepped, aes(x = dist_z, y = corr_abs)) +
    geom_point(aes(color = neo_trait, shape = pid_domain), size = 3.5, alpha = 0.8) +
    # decomment this for nlme values
    # geom_line(aes(y = pred), color = "darkgrey", size = 1.1) +
    geom_smooth(
      method = "glm",
      method.args = list(family = "quasibinomial"),
      se = TRUE,
      alpha = 0.2,
      color = "black"
    ) +
    scale_color_viridis_d() +
    labs(
      title = paste0("Vorhersage durch ", model_name),
      x = "Semantische Distanz (z-standardisiert)",
      y = "Absolute Antwort-Korrelation",
      color = "NEO-Trait",
      shape = "PID-Trait"
    ) +
    theme_classic()
}
