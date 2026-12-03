"""Mortalité attendue (tendance + saisonnalité) et surmortalité journalière.

Méthode de type Serfling, utilisée par Santé publique France et Euromomo :
  1. On modélise les décès journaliers par un GLM de Poisson (lien log) :
         log E[décès_t] = tendance(t) + saisonnalité(t)
  2. On l'ajuste sur une période « calme » : on retire les années Covid,
     puis on refait l'ajustement sans les jours anormalement hauts
     (pics épidémiques, canicules) pour qu'ils ne gonflent pas la référence.
  3. Surmortalité = décès observés - décès attendus.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import dmatrix

from .load_data import load_daily

EXCLUDED_YEARS = (2020, 2021, 2022)  # choc Covid : hors période de référence
PEAK_THRESHOLD = 1.10  # 2e passe : on écarte les jours > +10 % au-dessus de la 1re estimation


def build_design_matrix(dates: pd.DatetimeIndex, trend_df: int | None = 5) -> pd.DataFrame:
    """Construit les variables explicatives du modèle de mortalité attendue.

    Entrée : un DatetimeIndex (les jours à modéliser) ; `trend_df` = degrés de
             liberté de la spline de tendance, ou None pour une tendance quadratique
             (utilisé dans l'analyse de sensibilité).
    Sortie : un DataFrame indexé par `dates`, une colonne par variable,
             SANS constante (elle est ajoutée par fit_expected).

    Choix retenus :
      - tendance : spline cubique naturelle à 5 degrés de liberté. Elle suit
        le creux des années 2000 puis la remontée liée aux baby-boomers, sans
        les oscillations d'un polynôme de degré élevé (linéaire et quadratique
        laissent des biais de ±3 % sur des années calmes) ;
      - saisonnalité : 2 harmoniques (pic d'hiver plus pointu que le creux d'été) ;
      - amplitude saisonnière libre d'évoluer : termes t*cos(w), t*sin(w) sur la
        1re harmonique (les données montrent finalement un cycle très stable).
    Limite : en bord de série (2023-2025), la spline s'appuie sur les années
    mêmes qu'elle évalue et peut sous-estimer une surmortalité persistante.
    """
    t = (dates - pd.Timestamp("1968-01-01")).days.values / 365.25
    w = 2 * np.pi * dates.dayofyear.values / 365.25
    t_scaled = t / t.max()

    if trend_df is None:
        X = {"t": t_scaled, "t2": t_scaled**2}
    else:
        trend = np.asarray(dmatrix(f"cr(t, df={trend_df}, constraints='center') - 1", {"t": t}))
        X = {f"tendance_{i}": trend[:, i] for i in range(trend.shape[1])}
    for k in (1, 2):
        X[f"cos_{k}"] = np.cos(k * w)
        X[f"sin_{k}"] = np.sin(k * w)
    X["t_cos_1"] = t_scaled * np.cos(w)
    X["t_sin_1"] = t_scaled * np.sin(w)
    return pd.DataFrame(X, index=dates)


def fit_expected(
    deaths: pd.Series, trend_df: int | None = 5, peak_threshold: float = PEAK_THRESHOLD
) -> pd.DataFrame:
    """Ajuste le modèle et renvoie observé, attendu, intervalle à 95 % et excès."""
    X = sm.add_constant(build_design_matrix(deaths.index, trend_df))

    ref = ~deaths.index.year.isin(EXCLUDED_YEARS)
    for _ in range(2):  # passe 1 : hors Covid ; passe 2 : hors pics aussi
        model = sm.GLM(deaths[ref], X[ref], family=sm.families.Poisson()).fit(scale="X2")
        expected = model.predict(X)
        ref = ref & (deaths < peak_threshold * expected).values

    # Quasi-Poisson : variance = phi * attendu (phi > 1 = surdispersion)
    phi = model.scale
    half_width = 1.96 * np.sqrt(phi * expected)
    return pd.DataFrame(
        {
            "observe": deaths,
            "attendu": expected,
            "borne_haute": expected + half_width,
            "exces": deaths - expected,
            "exces_rel": deaths / expected - 1,
            "reference": ref,
        }
    )


if __name__ == "__main__":
    res = fit_expected(load_daily("FM"))
    annuel = res.groupby(res.index.year)[["observe", "attendu", "exces"]].sum()
    annuel["exces_rel"] = annuel.exces / annuel.attendu
    print(annuel.round(3).tail(12).to_string())
    print("\nCanicule 4-18 août 2003 :", int(res.loc["2003-08-04":"2003-08-18", "exces"].sum()), "décès en excès")
