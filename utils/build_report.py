"""Épisodes de surmortalité, indicateurs actuariels et génération du support HTML.

Le support est un fichier HTML autonome : Plotly.js et les données y sont intégrés,
il s'ouvre sans connexion. Prérequis et mode d'emploi : voir README.md.

Usage (depuis la racine du dépôt) :
    python3 -m utils.build_report   ->  docs/index.html
ou depuis le notebook : build_report.main()
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from plotly.offline import get_plotlyjs

from .baseline import fit_expected
from .load_data import load_annual, load_daily, load_daily_mean_by_month, load_monthly, load_population

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "index.html"  # page publiée par GitHub Pages

EQUIPE = "Martin Lassiste"

EPISODE_THRESHOLD = 0.10  # épisode = excès glissant sur 7 jours > +10 %
EPISODE_GAP_DAYS = 7  # deux périodes séparées de moins de 7 jours = un seul épisode
EPISODE_MIN_EXCESS = 2000  # on ne retient que les épisodes d'au moins 2 000 décès en excès
COVID_PERIOD = ("2020-03-01", "2022-03-31")
SII_SHOCK = 0.0015  # choc catastrophe vie : +0,15 point de taux de mortalité sur 12 mois

# Surmortalité annuelle publiée par l'Insee (France entière, mortalité attendue par âge),
# Insee Première n° 1951 : 7,8 % en 2020, 6,9 % en 2021, 8,7 % en 2022.
INSEE_EXCESS = {2020: 0.078, 2021: 0.069, 2022: 0.087}
INSERM_2003 = 14800  # Hémon et Jougla (2003), France entière, 1er-20 août 2003


# --------------------------------------------------------------------------- formats
NBSP = " "


def fr_int(x: float) -> str:
    return f"{round(x):,}".replace(",", NBSP)


def fr_num(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def fr_pct(x: float, nd: int = 0, signed: bool = False) -> str:
    s = f"{x * 100:+.{nd}f}" if signed else f"{x * 100:.{nd}f}"
    return s.replace(".", ",").replace("-", "−") + NBSP + "%"


def fr_date(d: pd.Timestamp) -> str:
    mois = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
            "septembre", "octobre", "novembre", "décembre"]
    return f"{d.day}{'er' if d.day == 1 else ''} {mois[d.month - 1]} {d.year}"


# --------------------------------------------------------------------------- épisodes
def classify(peak: pd.Timestamp) -> str:
    if pd.Timestamp(COVID_PERIOD[0]) <= peak <= pd.Timestamp(COVID_PERIOD[1]):
        return "Covid-19"
    if 6 <= peak.month <= 9:
        return "Chaleur"
    return "Hiver"


def rolling_rel(res: pd.DataFrame, days: int = 7) -> pd.Series:
    roll = lambda s: s.rolling(days, center=True, min_periods=1).sum()
    return roll(res.observe) / roll(res.attendu) - 1


def detect_episodes(res: pd.DataFrame) -> pd.DataFrame:
    rel7 = rolling_rel(res)
    hot = rel7[rel7 > EPISODE_THRESHOLD]
    groups = (hot.index.to_series().diff().dt.days > EPISODE_GAP_DAYS).cumsum()
    rows = []
    for _, idx in hot.groupby(groups.values).groups.items():
        start, end = idx.min(), idx.max()
        seg = res.loc[start:end]
        peak = seg.exces_rel.idxmax()
        rows.append(
            {
                "debut": start.strftime("%Y-%m-%d"),
                "fin": end.strftime("%Y-%m-%d"),
                "jours": (end - start).days + 1,
                "exces": int(round(seg.exces.sum())),
                "pic": round(float(seg.exces_rel.max()), 3),
                "jour_pic": peak.strftime("%Y-%m-%d"),
                "type": classify(peak),
            }
        )
    ep = pd.DataFrame(rows)
    return ep[ep.exces >= EPISODE_MIN_EXCESS].sort_values("exces", ascending=False).reset_index(drop=True)


def episode_label(row) -> str:
    y0, y1 = row.debut[:4], row.fin[:4]
    names = {
        ("1969", "1970"): "Grippe de Hong Kong",
        ("2003", "2003"): "Canicule 2003",
        ("2020", "2020"): "Covid, 1re vague" if row.debut[5:7] == "03" else "Covid, 2e vague",
        ("2020", "2021"): "Covid, 2e vague",
        ("2021", "2022"): "Covid, Omicron",
        ("2016", "2017"): "Grippe 2016-2017",
    }
    if (y0, y1) in names:
        return names[(y0, y1)]
    if row.type == "Chaleur":
        return f"Chaleur {y0}"
    if row.type == "Covid-19":
        return f"Covid {y0}"
    return f"Hiver {y0}" if y0 == y1 else f"Hiver {y0}-{y1}"


# --------------------------------------------------------------------------- calculs
def check_insee_tables(daily: pd.Series) -> pd.DataFrame:
    """Contrôle de cohérence : les agrégats mensuels recalculés à partir des décès
    quotidiens (T79JDEC) doivent retrouver les tables mensuelles de l'Insee.

    - total du mois          vs T79MDEC (décès selon le mois)
    - moyenne par jour       vs T80DEC  (nombre moyen de décès par jour selon le mois)
    """
    by_month = daily.groupby([daily.index.year, daily.index.month])
    ours = pd.DataFrame({"total": by_month.sum(), "moyenne_jour": by_month.mean()})
    ours.index.names = ["annee", "mois"]
    t79m = load_monthly("FM").set_index(["annee", "mois"]).n
    t80 = load_daily_mean_by_month("FM").set_index(["annee", "mois"]).moyenne
    both = ours.join(t79m.rename("t79mdec"), how="inner").join(t80.rename("t80dec"), how="inner")
    return pd.DataFrame(
        {
            "table Insee": ["T79MDEC (total du mois)", "T80DEC (moyenne par jour)"],
            "mois comparés": [len(both), len(both)],
            "écart maximal": [(both.total - both.t79mdec).abs().max(), (both.moyenne_jour - both.t80dec).abs().max()],
        }
    )


def excess_12m(res: pd.DataFrame, pop: pd.Series) -> pd.Series:
    """Excès de décès cumulé sur les 365 derniers jours, en part de la population.

    C'est la grandeur comparable au choc catastrophe de Solvabilité II
    (+0,15 point de taux de mortalité sur 12 mois, soit 0,0015).
    """
    pop_daily = pd.Series(res.index.year.map(pop).values, index=res.index, dtype=float)
    return res.exces.rolling(365).sum() / pop_daily


def sensitivity(daily: pd.Series) -> list[dict]:
    """Réestime le modèle sous d'autres hypothèses et compare les excès clés."""
    variants = [
        ("Tendance quadratique", None, 1.10),
        ("Spline, 4 degrés de liberté", 4, 1.10),
        ("Spline, 5 degrés de liberté (retenu)", 5, 1.10),
        ("Spline, 7 degrés de liberté", 7, 1.10),
        ("Référence hors jours à plus de +5 %", 5, 1.05),
        ("Référence hors jours à plus de +15 %", 5, 1.15),
    ]
    rows = []
    for name, df, thr in variants:
        r = fit_expected(daily, trend_df=df, peak_threshold=thr)
        rows.append(
            {
                "variante": name,
                "canicule": r.loc["2003-08-01":"2003-08-20", "exces"].sum(),
                "covid2020": r.loc["2020", "exces"].sum(),
                "covid3ans": r.loc["2020":"2022", "exces"].sum(),
                "retenu": "retenu" in name,
            }
        )
    return rows


def build_payload() -> tuple[dict, dict, dict]:
    daily = load_daily("FM")
    res = fit_expected(daily)
    annual = load_annual("FM")
    pop = load_population()
    controle = check_insee_tables(daily)
    if controle["écart maximal"].max() > 0.01:
        raise ValueError(f"Les données journalières ne retrouvent pas les tables mensuelles Insee :\n{controle}")
    ep = detect_episodes(res)
    ep["label"] = ep.apply(episode_label, axis=1)
    rel7 = rolling_rel(res)

    # Calendrier : excès relatif lissé sur 7 jours, une ligne par année, 366 colonnes
    years = sorted(set(res.index.year))
    grid = np.full((len(years), 366), np.nan)
    for i, y in enumerate(years):
        s = rel7[str(y)]
        grid[i, s.index.dayofyear - 1] = s.values
    heat = [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in grid]

    # Profil saisonnier : décès du jour / moyenne de l'année, lissé 15 jours, par période
    ratio = daily / daily.groupby(daily.index.year).transform("mean")
    ratio = ratio[~((ratio.index.month == 2) & (ratio.index.day == 29))]
    doy = ratio.index.strftime("%m-%d")
    profile = {}
    for name, (a, b) in {"1968-1979": ("1968", "1979"), "2010-2019": ("2010", "2019")}.items():
        mask = (ratio.index >= a) & (ratio.index <= f"{b}-12-31")
        p = ratio[mask].groupby(doy[mask]).mean()
        p = pd.concat([p.iloc[-7:], p, p.iloc[:7]]).rolling(15, center=True).mean().iloc[7:-7]
        profile[name] = p
    profile_x = [f"2001-{d}" for d in profile["2010-2019"].index]  # année fictive non bissextile

    roll12 = excess_12m(res, pop)
    worst_end = roll12.idxmax()
    pre = roll12[:"2019"]
    pre_end = pre.idxmax()
    weekly = roll12.dropna().iloc[::7]

    # Chiffres clés
    m = daily["2010":"2019"]
    month_mean = m.groupby(m.index.month).mean()
    yearly = res.groupby(res.index.year)[["observe", "attendu", "exces"]].sum()
    yearly["rel"] = yearly.exces / yearly.attendu
    ordinary = yearly.loc[2010:2019, "rel"].mean()  # excès d'une année « ordinaire » (grippe saisonnière)
    crude = annual / pop * 1000
    by = lambda lab: ep[ep.label == lab].iloc[0]
    canicule, hk, covid2 = by("Canicule 2003"), by("Grippe de Hong Kong"), by("Covid, 2e vague")
    covid1 = by("Covid, 1re vague")
    hiver = ep[ep.type == "Hiver"]
    chaleur = ep[ep.type == "Chaleur"]
    hk_pop = hk.exces / pop[1969]
    pic = pd.Timestamp("2003-08-12")

    facts = {
        "EQUIPE": EQUIPE,
        "DECES_2025": fr_int(annual[2025]),
        "DECES_2004": fr_int(annual[2004]),
        "HAUSSE_2004_2025": fr_pct(annual[2025] / annual[2004] - 1),
        "TAUX_1968": fr_num(crude[1968]),
        "TAUX_2004": fr_num(crude[2004]),
        "TAUX_2025": fr_num(crude[2025]),
        "DECES_1918": fr_int(annual[1918]),
        "JANV": fr_int(month_mean[1]),
        "AOUT": fr_int(month_mean[8]),
        "HIVER_ETE": fr_pct(month_mean.max() / month_mean.min() - 1),
        "PROFIL_15JANV": fr_pct(profile["2010-2019"]["01-15"] - 1),
        "PART_T1": fr_pct(m[m.index.month <= 3].sum() / m.sum()),
        "PIC_VALEUR": fr_int(daily[pic]),
        "PIC_ATTENDU": fr_int(res.attendu[pic]),
        "PIC_REL": fr_pct(res.exces_rel[pic], signed=True),
        "PIC_REL7": fr_pct(rel7[pic], signed=True),
        "N_EPISODES": len(ep),
        "N_MOIS_CTRL": int(controle["mois comparés"].iloc[0]),
        "N_HIVER": len(hiver),
        "N_CHALEUR": len(chaleur),
        "HIVER_JOURS_Q1": int(hiver.jours.quantile(0.25)),
        "HIVER_JOURS_Q3": int(hiver.jours.quantile(0.75)),
        "HIVER_PIC_Q1": fr_pct(hiver.pic.quantile(0.25), signed=True),
        "HIVER_PIC_Q3": fr_pct(hiver.pic.quantile(0.75), signed=True),
        "CANICULE": fr_int(canicule.exces),
        "CANICULE_JOURS": int(canicule.jours),
        "COVID1_PIC": fr_pct(covid1.pic, signed=True),
        "COVID1_JOURS": int(covid1.jours),
        "HK": fr_int(hk.exces),
        "HK_JOURS": int(hk.jours),
        "HK_PIC": fr_pct(hk.pic, signed=True),
        "COVID2": fr_int(covid2.exces),
        "COVID2_JOURS": int(covid2.jours),
        "COVID2_PIC": fr_pct(covid2.pic, signed=True),
        "COVID_3ANS": fr_int(round(res.loc["2020":"2022", "exces"].sum(), -3)),
        "EXCES_2020_22": fr_pct(yearly.loc[2020:2022, "exces"].sum() / yearly.loc[2020:2022, "attendu"].sum()),
        "SII_DECES": fr_int(round(SII_SHOCK * pop[2025], -3)),
        "W12_DEBUT": fr_date(worst_end - pd.Timedelta(days=364)),
        "W12_FIN": fr_date(worst_end),
        "W12_DECES": fr_int(round(res.exces.rolling(365).sum()[worst_end], -2)),
        "W12_POP": fr_pct(roll12[worst_end], nd=3),
        "W12_SII": fr_pct(roll12[worst_end] / SII_SHOCK),
        "PRE_POP": fr_pct(pre[pre_end], nd=2),
        "PRE_SII": fr_pct(pre[pre_end] / SII_SHOCK),
        "PRE_ANNEE": f"{pre_end.year - 1}-{pre_end.year}",
        "CANICULE_SII": fr_pct(canicule.exces / pop[2003] / SII_SHOCK),
        "HK_POP": fr_pct(hk_pop, nd=2),
        "ORDINAIRE": fr_pct(ordinary, nd=1),
        "INSERM_2003": fr_int(INSERM_2003),
        "NOUS_2003": fr_int(res.loc["2003-08-01":"2003-08-20", "exces"].sum()),
        "CHALEUR_2022": fr_int(chaleur[chaleur.debut.str.startswith("2022")].exces.iloc[0]),
    }
    for y in (2020, 2021, 2022):
        facts[f"NOUS_{y}"] = fr_pct(yearly.loc[y, "rel"], nd=1)
        facts[f"NOUS_ORD_{y}"] = fr_pct(yearly.loc[y, "rel"] - ordinary, nd=1)
        facts[f"INSEE_{y}"] = fr_pct(INSEE_EXCESS[y], nd=1)

    payload = {
        "daily": {
            "x": res.index.strftime("%Y-%m-%d").tolist(),
            "obs": res.observe.astype(int).tolist(),
            "exp": res.attendu.round(1).tolist(),
            "hi": res.borne_haute.round(1).tolist(),
        },
        "annual": {"x": annual.index.tolist(), "y": annual.values.tolist()},
        "heat": {"years": years, "z": heat},
        "profile": {"x": profile_x, "series": {k: [round(float(v), 4) for v in s.values] for k, s in profile.items()}},
        "episodes": ep.to_dict(orient="records"),
        "roll12": {
            "x": weekly.index.strftime("%Y-%m-%d").tolist(),
            "y": [round(float(v) * 100, 4) for v in weekly.values],
            "shock": SII_SHOCK * 100,
            "worst": [worst_end.strftime("%Y-%m-%d"), round(float(roll12[worst_end]) * 100, 4)],
            "pre": [pre_end.strftime("%Y-%m-%d"), round(float(pre[pre_end]) * 100, 4)],
        },
    }
    tables = {"sens": sensitivity(daily)}
    return payload, facts, tables


# --------------------------------------------------------------------------- tableaux HTML
def episode_rows(episodes: list[dict]) -> str:
    fmt = lambda d: pd.Timestamp(d).strftime("%d/%m/%Y")
    return "\n".join(
        f"<tr><td>{e['label']}</td><td>{e['type']}</td><td>{fmt(e['debut'])} – {fmt(e['fin'])}</td>"
        f"<td class='num'>{e['jours']}</td><td class='num'>{fr_int(e['exces'])}</td>"
        f"<td class='num'>{fr_pct(e['pic'], signed=True)}</td></tr>"
        for e in episodes[:15]
    )


def sensitivity_rows(rows: list[dict]) -> str:
    out = []
    for r in rows:
        cls = " class='hl'" if r["retenu"] else ""
        out.append(
            f"<tr{cls}><td>{r['variante']}</td><td class='num'>{fr_int(round(r['canicule'], -2))}</td>"
            f"<td class='num'>{fr_int(round(r['covid2020'], -2))}</td><td class='num'>{fr_int(round(r['covid3ans'], -3))}</td></tr>"
        )
    return "\n".join(out)


def render(payload: dict, facts: dict, tables: dict) -> str:
    html = TEMPLATE
    for k, v in facts.items():
        html = html.replace(f"__{k}__", str(v))
    html = html.replace("__EPISODE_ROWS__", episode_rows(payload["episodes"]))
    html = html.replace("__SENS_ROWS__", sensitivity_rows(tables["sens"]))
    # contrôle avant d'injecter Plotly.js, qui contient lui-même des chaînes en __X__
    missing = sorted(set(re.findall(r"__([A-Z0-9_]+)__", html)) - {"DATA", "PLOTLY"})
    if missing:
        raise ValueError(f"Variables de gabarit non remplacées : {missing}")
    html = html.replace("__DATA__", json.dumps(payload, separators=(",", ":"), ensure_ascii=False))
    return html.replace("__PLOTLY__", get_plotlyjs())


TEMPLATE = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Le calendrier de la mortalité</title>
<meta name="description" content="Saisonnalité, chocs et tendance de la mortalité journalière en France métropolitaine, 1968-2025.">
<style>
:root{
  color-scheme:light;
  --paper:#f7f5f0; --plot:#f7f5f0; --ink:#1b1a18; --ink-2:#4a4844; --muted:#7d7a73;
  --rule:#d9d5cb; --grid:#e4e0d6; --axis:#bdb8ab; --tint:#efebe2;
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --exp:#4a4844; --band:rgba(42,120,214,.15);
  --div-neg:#184f95; --div-neg2:#6da7ec; --div-mid:#ece8df; --div-pos2:#ef9a99; --div-pos:#a8302f;
  --accent:#a8302f; --link:#1c5cab;
  --serif:"Iowan Old Style","Palatino Linotype",Palatino,"Book Antiqua",Georgia,serif;
  --sans:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
}
@media (prefers-color-scheme:dark){
  :root:where(:not([data-theme="light"])){
    color-scheme:dark;
    --paper:#151514; --plot:#151514; --ink:#ecebe6; --ink-2:#c3c1b8; --muted:#8f8c84;
    --rule:#34332f; --grid:#2a2926; --axis:#45443f; --tint:#1e1e1c;
    --s1:#3987e5; --s2:#d95926; --s3:#199e70; --exp:#c3c1b8; --band:rgba(57,135,229,.22);
    --div-neg:#5598e7; --div-neg2:#256abf; --div-mid:#2a2926; --div-pos2:#a8302f; --div-pos:#e66767;
    --accent:#e66767; --link:#86b6ef;
  }
}
:root[data-theme="dark"]{
  color-scheme:dark;
  --paper:#151514; --plot:#151514; --ink:#ecebe6; --ink-2:#c3c1b8; --muted:#8f8c84;
  --rule:#34332f; --grid:#2a2926; --axis:#45443f; --tint:#1e1e1c;
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --exp:#c3c1b8; --band:rgba(57,135,229,.22);
  --div-neg:#5598e7; --div-neg2:#256abf; --div-mid:#2a2926; --div-pos2:#a8302f; --div-pos:#e66767;
  --accent:#e66767; --link:#86b6ef;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth;-webkit-text-size-adjust:100%}
body{margin:0;background:var(--paper);color:var(--ink);font:18px/1.65 var(--serif);font-kerning:normal;hyphens:auto}
a{color:var(--link);text-underline-offset:2px}
.col{max-width:680px;margin:0 auto;padding:0 16px}
.wide{max-width:960px;margin:0 auto;padding:0 16px}

/* barre de navigation */
.bar{position:sticky;top:0;z-index:5;background:var(--paper);border-bottom:1px solid var(--rule);font:13px/1 var(--sans)}
.bar .wide{display:flex;align-items:center;gap:18px;height:44px;overflow-x:auto;white-space:nowrap}
.bar .t{font-weight:600;color:var(--ink);margin-right:auto}
.bar a{color:var(--muted);text-decoration:none}
.bar a:hover,.bar a.on{color:var(--ink)}
.bar button{font:inherit;color:var(--muted);background:none;border:0;padding:0;cursor:pointer;text-decoration:underline;text-underline-offset:3px}
@media (max-width:720px){.bar a{display:none}}

/* en-tête */
header{padding:64px 0 8px}
.surtitre{font:600 12px/1.4 var(--sans);letter-spacing:.06em;text-transform:uppercase;color:var(--accent);margin:0 0 14px}
h1{font-weight:700;font-size:clamp(34px,6vw,52px);line-height:1.05;letter-spacing:-.015em;margin:0 0 18px}
.chapo{font-size:clamp(19px,2.4vw,22px);line-height:1.5;color:var(--ink-2);margin:0 0 22px}
.signature{font:14px/1.5 var(--sans);color:var(--muted);border-top:1px solid var(--rule);padding-top:12px;margin:0}
.signature strong{color:var(--ink-2);font-weight:600}

/* synthèse */
.synthese{background:var(--tint);padding:20px 24px 8px;margin:36px 0 8px;border-top:3px solid var(--ink)}
.synthese h2{font:700 13px/1 var(--sans);letter-spacing:.06em;text-transform:uppercase;margin:0 0 12px}
.synthese ul{margin:0;padding-left:18px}
.synthese li{margin:0 0 12px;font-size:17px}

/* sections */
section,section.col{padding-top:56px;scroll-margin-top:52px}
h2.titre{font-size:clamp(24px,3.2vw,30px);line-height:1.2;margin:0 0 16px;letter-spacing:-.01em}
h2.titre .n{color:var(--accent);margin-right:.35em;font-variant-numeric:lining-nums}
h3{font:700 17px/1.35 var(--sans);margin:28px 0 8px}
p{margin:0 0 18px}
.num-list{counter-reset:n;padding:0;list-style:none}
.num-list li{counter-increment:n;position:relative;padding-left:40px;margin:0 0 20px}
.num-list li::before{content:counter(n);position:absolute;left:0;top:-2px;font:700 22px/1 var(--serif);color:var(--accent)}

/* figures */
figure,figure.wide{margin:32px auto 12px}
.fig-head{border-top:1px solid var(--ink);padding-top:10px;margin-bottom:6px;font-family:var(--sans)}
.fig-n{font:600 12px/1 var(--sans);letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.fig-t{font:700 16px/1.35 var(--sans);margin:6px 0 0;color:var(--ink)}
.fig-u{font:13px/1.4 var(--sans);color:var(--muted);margin:2px 0 0}
.chart{width:100%}
figcaption{font:13px/1.5 var(--sans);color:var(--ink-2);border-top:1px solid var(--rule);padding-top:8px;margin-top:4px}
figcaption b{font-weight:600;color:var(--ink)}
.key{display:flex;flex-wrap:wrap;gap:6px 18px;font:13px/1.4 var(--sans);color:var(--ink-2);margin:8px 0 2px}
.key i{display:inline-block;width:16px;height:2px;vertical-align:middle;margin-right:6px}
.key i.d{width:9px;height:9px;border-radius:50%}
.key i.b{height:9px}
.controls{display:flex;flex-wrap:wrap;gap:4px 14px;font:13px/1.4 var(--sans);margin:10px 0 0}
.controls span{color:var(--muted)}
.controls button{font:inherit;color:var(--link);background:none;border:0;padding:2px 0;cursor:pointer;text-decoration:underline;text-decoration-color:transparent;text-underline-offset:3px}
.controls button:hover{text-decoration-color:currentColor}
.controls button.on{color:var(--ink);font-weight:600;text-decoration-color:var(--ink)}

/* encadrés et tableaux */
.encadre{border-left:3px solid var(--accent);padding:2px 0 2px 18px;margin:24px 0}
.encadre p{margin:0;font-style:italic;color:var(--ink-2)}
.tbl{overflow-x:auto;margin:16px 0 28px}
table{border-collapse:collapse;width:100%;font:14px/1.45 var(--sans);min-width:560px}
caption{text-align:left;font:700 15px/1.35 var(--sans);padding:0 0 8px;color:var(--ink)}
thead th{border-top:1px solid var(--ink);border-bottom:1px solid var(--ink);font-weight:600;color:var(--ink-2)}
th,td{text-align:left;padding:7px 10px 7px 0;vertical-align:top}
tbody td{border-bottom:1px solid var(--rule)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;padding-right:0;padding-left:10px}
tr.hl td{font-weight:600}
.note{font:13px/1.5 var(--sans);color:var(--muted);margin:-16px 0 24px}
ul.method{padding-left:20px;margin:0 0 18px}
ul.method li{margin:0 0 8px}
ol.refs{font:14px/1.55 var(--sans);color:var(--ink-2);padding-left:20px}
ol.refs li{margin:0 0 8px}
footer{border-top:1px solid var(--rule);margin-top:48px;padding:18px 0 56px;font:13px/1.5 var(--sans);color:var(--muted)}
@media print{.bar,.controls{display:none}body{background:#fff}figure{break-inside:avoid}}
</style>
</head>
<body>

<nav class="bar" aria-label="Sommaire"><div class="wide">
  <span class="t">Le calendrier de la mortalité</span>
  <a href="#tendance">Tendance</a><a href="#saisons">Saisons</a><a href="#calendrier">Calendrier</a>
  <a href="#mesure">Mesure</a><a href="#episodes">Épisodes</a><a href="#solvabilite">Solvabilité II</a>
  <a href="#implications">Enseignements</a><a href="#annexe">Annexe</a>
  <button id="theme" type="button">Thème sombre</button>
</div></nav>

<header class="col">
  <p class="surtitre">Note d'analyse · Mortalité en France métropolitaine, 1968-2025</p>
  <h1>Le calendrier de la mortalité</h1>
  <p class="chapo">Cette note étudie les décès quotidiens enregistrés en France métropolitaine entre 1968
  et 2025. Elle décrit la saisonnalité de la mortalité, identifie les épisodes de surmortalité et en tire quelques
  enseignements pour l'actuaire, avant de proposer une mise en regard avec le choc catastrophe de Solvabilité II.</p>
  <p class="signature"><strong>__EQUIPE__</strong><br>Challenge Data Visualisation en Actuariat, Institut des actuaires · décembre 2026</p>

  <div class="synthese">
    <h2>En bref</h2>
    <ul>
      <li>Le nombre annuel de décès progresse depuis 2004 (+__HAUSSE_2004_2025__, soit __DECES_2025__ décès en 2025), principalement sous l'effet du vieillissement des générations du baby-boom.</li>
      <li>La mortalité d'un jour de janvier dépasse de __HIVER_ETE__ celle d'un jour d'août, et ce profil saisonnier a peu évolué depuis les années 1970.</li>
      <li>Parmi les __N_EPISODES__ épisodes de surmortalité recensés depuis 1968, la canicule d'août 2003 est le plus intense, tandis que la grippe de Hong Kong et le Covid-19 sont les plus lourds en nombre de décès.</li>
      <li>Sur la période de douze mois la plus défavorable (mars 2020 à mars 2021), l'excès de décès atteint __W12_POP__ de la population, soit environ __W12_SII__ du choc catastrophe de Solvabilité II ; ce rapprochement n'a valeur que d'ordre de grandeur.</li>
    </ul>
  </div>
</header>

<main>

<section id="tendance" class="col">
<h2 class="titre"><span class="n">1</span>Une hausse des décès liée au vieillissement</h2>
  <p>En 2025, __DECES_2025__ décès ont été enregistrés en France métropolitaine, contre __DECES_2004__ en 2004, soit une
  progression de __HAUSSE_2004_2025__. Le taux brut de mortalité, qui était passé de __TAUX_1968__ ‰ en 1968 à
  __TAUX_2004__ ‰ en 2004, remonte lui aussi et s'établit à __TAUX_2025__ ‰ en 2025.</p>
  <p>Cette évolution ne traduit pas nécessairement une hausse du risque de décès à âge donné : le taux brut ne tient pas
  compte de la structure par âge, alors que les générations nombreuses de l'après-guerre atteignent désormais les âges où
  la mortalité est la plus élevée. Pour cette raison, la suite de l'analyse compare chaque jour à une mortalité attendue qui
  intègre cette évolution démographique.</p>
</section>
<figure class="wide">
  <div class="fig-head"><div class="fig-n">Figure 1</div><div class="fig-t">Décès annuels, 1901-2025</div><div class="fig-u">Nombre de décès, France métropolitaine</div></div>
  <div id="c-annual" class="chart" style="height:320px"></div>
  <figcaption><b>Lecture :</b> en 1918, __DECES_1918__ décès ont été enregistrés en France métropolitaine.
  Les décès de 1914-1918 n'incluent pas les pertes militaires.<br><b>Source :</b> Insee, table T1DEC.</figcaption>
</figure>

<section id="saisons" class="col">
<h2 class="titre"><span class="n">2</span>Une saisonnalité marquée et stable</h2>
  <p>Sur la période 2010-2019, la France métropolitaine enregistre en moyenne __JANV__ décès par jour en janvier contre
  __AOUT__ en août, soit un écart de __HIVER_ETE__. Ce pic hivernal, auquel contribuent les infections respiratoires, le
  froid et les pathologies cardiovasculaires, explique que le premier trimestre concentre __PART_T1__ des décès de l'année.</p>
  <p>Le profil saisonnier a par ailleurs très peu évolué : les courbes des périodes 1968-1979 et 2010-2019 sont presque
  superposées (figure 2), alors même que la mortalité a fortement diminué entre ces deux périodes. La seule différence
  notable est une légère hausse début juillet sur la période récente, qui coïncide avec les vagues de chaleur des années 2010.</p>
</section>
<figure class="wide">
  <div class="fig-head"><div class="fig-n">Figure 2</div><div class="fig-t">Profil saisonnier de la mortalité</div><div class="fig-u">Décès du jour rapportés à la moyenne journalière de l'année (1 = jour moyen), moyenne de la période lissée sur 15 jours</div></div>
  <div class="key"><span><i style="background:var(--muted)"></i>1968-1979</span><span><i style="background:var(--s1)"></i>2010-2019</span></div>
  <div id="c-profile" class="chart" style="height:300px"></div>
  <figcaption><b>Lecture :</b> sur 2010-2019, la mortalité d'un 15 janvier est supérieure de __PROFIL_15JANV__ à celle d'un jour moyen de l'année.<br><b>Source :</b> Insee, table T79JDEC ; calculs des auteurs.</figcaption>
</figure>

<section id="calendrier" class="col">
<h2 class="titre"><span class="n">3</span>Les écarts à la normale depuis 1968</h2>
  <p>La figure 3 représente l'écart quotidien entre les décès observés et les décès attendus, chaque ligne correspondant à
  une année et chaque colonne à un jour. La saison et la tendance étant déjà prises en compte dans la référence, les jours
  ordinaires, dont l'écart reste inférieur à 5 %, apparaissent en gris.</p>
  <p>Trois épisodes ressortent nettement : la canicule d'août 2003, très intense et concentrée sur quelques jours, la
  grippe de Hong Kong en décembre 1969, et les vagues successives de Covid-19 entre mars 2020 et début 2022. La teinte rose
  pâle visible la plupart des hivers correspond quant à elle à la grippe saisonnière, volontairement exclue de la référence.</p>
</section>
<figure class="wide">
  <div class="fig-head"><div class="fig-n">Figure 3</div><div class="fig-t">Écart quotidien à la mortalité attendue, 1968-2025</div><div class="fig-u">En %, moyenne glissante sur 7 jours ; une ligne par année, une colonne par jour</div></div>
  <div id="c-heat" class="chart" style="height:620px"></div>
  <figcaption><b>Lecture :</b> autour du 12 août 2003, la mortalité dépassait de __PIC_REL7__ le niveau attendu (moyenne sur 7 jours).
  L'échelle est bornée à ±40 % pour rester lisible.<br><b>Source :</b> Insee, table T79JDEC ; modèle des auteurs.</figcaption>
</figure>

<section id="mesure" class="col">
<h2 class="titre"><span class="n">4</span>La mesure d'un choc</h2>
  <p>La mortalité attendue (courbe grise de la figure 4) est estimée par un modèle de Poisson qui combine une tendance de
  long terme et un cycle saisonnier, ajusté sur les jours sans événement exceptionnel. La bande bleue correspond à
  l'intervalle de variation normale à 95 %, au-delà duquel on parle de surmortalité.</p>
  <p>Les deux premiers exemples illustrent des chocs de nature différente. En août 2003, les décès sortent de cet intervalle
  en quelques jours et y reviennent presque aussi rapidement, alors qu'au printemps 2020 le pic, plus faible
  (__COVID1_PIC__), s'accompagne d'une surmortalité qui se prolonge pendant __COVID1_JOURS__ jours.</p>
</section>
<figure class="wide">
  <div class="fig-head"><div class="fig-n">Figure 4</div><div class="fig-t">Décès quotidiens observés et attendus</div><div class="fig-u">Nombre de décès par jour</div></div>
  <div class="controls" id="ep-chips" role="group" aria-label="Période affichée"><span>Afficher :</span></div>
  <div class="key"><span><i style="background:var(--s1)"></i>Décès observés</span><span><i style="background:var(--exp)"></i>Décès attendus</span><span><i class="b" style="background:var(--band)"></i>Intervalle à 95 %</span></div>
  <div id="c-daily" class="chart" style="height:380px"></div>
  <figcaption><b>Lecture :</b> le 12 août 2003, __PIC_VALEUR__ décès ont été enregistrés, pour environ __PIC_ATTENDU__ attendus.
  Le curseur sous le graphique permet de parcourir toute la période.<br><b>Source :</b> Insee, table T79JDEC ; modèle des auteurs.</figcaption>
</figure>

<section id="episodes" class="col">
<h2 class="titre"><span class="n">5</span>Des épisodes brefs ou prolongés</h2>
  <p>Un épisode est défini comme une période durant laquelle les décès dépassent d'au moins 10 % le niveau attendu, en
  moyenne sur 7 jours. En retenant les épisodes d'au moins 2 000 décès en excès, on en dénombre __N_EPISODES__ depuis 1968,
  dont __N_HIVER__ hivernaux, __N_CHALEUR__ estivaux et 4 liés au Covid-19. Les épisodes hivernaux durent le plus
  souvent entre __HIVER_JOURS_Q1__ et __HIVER_JOURS_Q3__ jours, pour un pic compris entre __HIVER_PIC_Q1__ et __HIVER_PIC_Q3__.</p>
  <p>Deux épisodes se distinguent de ce profil (figure 5). La canicule de 2003 présente le pic le plus élevé, avec
  __CANICULE__ décès en excès en __CANICULE_JOURS__ jours. À l'inverse, la deuxième vague de Covid-19 a un pic plus faible
  (__COVID2_PIC__) mais s'étend sur __COVID2_JOURS__ jours, pour un total de __COVID2__ décès en excès. Ces deux profils
  correspondent, pour un assureur, à des risques de nature différente.</p>
</section>
<figure class="wide">
  <div class="fig-head"><div class="fig-n">Figure 5</div><div class="fig-t">Les __N_EPISODES__ épisodes de surmortalité depuis 1968</div><div class="fig-u">Durée (échelle logarithmique) et pic d'écart journalier ; surface des cercles proportionnelle aux décès en excès</div></div>
  <div class="key"><span><i class="d" style="background:var(--s1)"></i>Hiver</span><span><i class="d" style="background:var(--s2)"></i>Chaleur</span><span><i class="d" style="background:var(--s3)"></i>Covid-19</span></div>
  <div id="c-shocks" class="chart" style="height:420px"></div>
  <figcaption><b>Lecture :</b> la grippe de Hong Kong a duré __HK_JOURS__ jours, avec un pic à __HK_PIC__, et a causé __HK__ décès en excès.
  Classement simplifié : les épisodes sont rangés selon la date de leur pic, sans données de température ; l'épisode de
  l'été 2022 mêle chaleur et Covid-19.<br><b>Source :</b> Insee, table T79JDEC ; calculs des auteurs.</figcaption>
</figure>

<section id="solvabilite" class="col">
<h2 class="titre"><span class="n">6</span>Ouverture : comparaison avec le choc de Solvabilité II</h2>
  <p>Cette partie sort du cadre strict du sujet. Elle vise à situer les chocs observés par rapport au choc de mortalité
  retenu par la réglementation prudentielle.</p>
  <p>Dans la formule standard de Solvabilité II, le risque de catastrophe en vie est représenté par une hausse de 0,15 point
  des taux de mortalité pendant douze mois, ce qui correspondrait, pour la population métropolitaine, à environ
  __SII_DECES__ décès supplémentaires.</p>
  <p>La figure 6 compare ce seuil à l'excès de décès cumulé sur douze mois glissants, rapporté à la population. Avant 2020,
  le niveau le plus élevé est atteint lors de la grippe de Hong Kong, avec __PRE_POP__ de la population, soit environ
  __PRE_SII__ du choc. Le Covid-19 porte ce ratio à __W12_POP__ entre le __W12_DEBUT__ et le __W12_FIN__, ce qui représente
  environ __W12_DECES__ décès et __W12_SII__ du choc, tandis que la canicule de 2003, trop brève, n'en représente que
  __CANICULE_SII__.</p>
  <p>Ce rapprochement doit être interprété avec prudence. Le choc réglementaire s'applique en effet aux taux de mortalité
  d'un portefeuille assuré en cas de décès, généralement plus jeune que la population, alors que la surmortalité liée au
  Covid-19 s'est concentrée aux âges élevés ; pour des portefeuilles de prévoyance ou d'assurance emprunteur, la hausse des
  taux a donc vraisemblablement été bien plus faible. Il en ressort surtout qu'aucun épisode des cinquante dernières années
  n'a atteint le niveau du choc, même à l'échelle de la population. Une analyse par âge, sur un portefeuille réel, serait
  nécessaire pour aller au-delà de cet ordre de grandeur.</p>
</section>
<figure class="wide">
  <div class="fig-head"><div class="fig-n">Figure 6</div><div class="fig-t">Excès de décès sur douze mois glissants et choc catastrophe de Solvabilité II</div><div class="fig-u">Décès en excès des 365 derniers jours, en % de la population</div></div>
  <div id="c-roll" class="chart" style="height:340px"></div>
  <figcaption><b>Lecture :</b> sur les douze mois achevés le __W12_FIN__, l'excès de décès a représenté __W12_POP__ de la population,
  contre 0,15 % pour le choc réglementaire.<br><b>Sources :</b> Insee, table T79JDEC et bilan démographique (population moyenne) ;
  règlement délégué (UE) 2015/35, article 143 ; calculs des auteurs.</figcaption>
</figure>

<section id="implications" class="col">
<h2 class="titre"><span class="n">7</span>Enseignements</h2>
  <p>Les résultats suggèrent plusieurs pistes, qui demanderaient à être approfondies avec les équipes concernées
  (tarification, provisionnement, réassurance).</p>
  <ol class="num-list">
    <li><strong>Saisonnalité et tarification.</strong> Le pic hivernal, régulier, est intégré dans les tables annuelles. Il
    doit en revanche être pris en compte pour les contrats de courte durée et les arrêtés infra-annuels, puisque le premier
    trimestre représente __PART_T1__ des décès de l'année et non 25 %.</li>
    <li><strong>Tendance et chocs.</strong> Les années 2020 à 2022 présentent en moyenne __EXCES_2020_22__ de décès au-delà
    de l'attendu. Elles ne devraient pas être prolongées telles quelles dans les hypothèses de long terme, mais elles
    fournissent une mesure du coût d'une pandémie qui reste utile pour calibrer des scénarios.</li>
    <li><strong>Forme du choc et réassurance.</strong> Une canicule concentre l'excès de décès sur deux à trois semaines, ce
    qui correspond au profil d'une couverture par événement de type excédent de sinistre. Une épidémie, plus longue et
    souvent plus coûteuse, relève davantage d'une protection annuelle de type stop-loss.</li>
    <li><strong>Risque de chaleur.</strong> Depuis 2003, seul l'été 2022 a dépassé 2 000 décès en excès (__CHALEUR_2022__,
    en partie du fait du Covid-19), ce qui suggère une certaine efficacité des plans canicule. Les fortes chaleurs devenant
    plus fréquentes, un scénario de stress calibré sur l'intensité de 2003 pourrait toutefois compléter le scénario
    pandémique.</li>
  </ol>
</section>

<section id="annexe" class="col">
  <h2 class="titre">Annexe · Méthode, contrôles, limites et sources</h2>

  <h3>Données et contrôle de cohérence</h3>
  <p>Les calculs reposent sur les décès quotidiens de l'Insee (table T79JDEC). Afin de vérifier la lecture des fichiers,
  les totaux mensuels et les moyennes de décès par jour ont été recalculés à partir de ces données journalières, puis
  comparés aux tables mensuelles T79MDEC et T80DEC : sur les __N_MOIS_CTRL__ mois de 1968 à 2025, les valeurs sont
  identiques, à l'arrondi près pour T80DEC.</p>

  <h3>Modèle de mortalité attendue</h3>
  <p>Les décès quotidiens de France métropolitaine (1968-2025) sont modélisés par une régression de Poisson de type Serfling,
  méthode employée par Santé publique France et le réseau européen Euromomo. Le logarithme des décès attendus est la somme
  d'une tendance (spline cubique naturelle à 5 degrés de liberté) et d'un cycle saisonnier (deux harmoniques, dont la première
  peut varier dans le temps). Le modèle est estimé sans les années 2020 à 2022, puis réestimé sans les jours situés à plus de
  10 % au-dessus de la première estimation. La surdispersion est prise en compte dans l'intervalle à 95 % (quasi-Poisson).</p>
  <p>La référence obtenue est une mortalité « hors épidémies » : un hiver grippal ordinaire apparaît en léger excès, de
  __ORDINAIRE__ en moyenne sur 2010-2019. Un épisode est une suite de jours dont l'excès, en moyenne glissante sur 7 jours,
  dépasse 10 % ; deux périodes distantes de moins d'une semaine sont fusionnées.</p>

  <h3>Comparaison avec les estimations publiées</h3>
  <div class="tbl"><table>
    <thead><tr><th>Indicateur</th><th class="num">Cette note</th><th class="num">Hors excès d'une année ordinaire</th><th class="num">Référence publiée</th></tr></thead>
    <tbody>
      <tr><td>Canicule, 1er-20 août 2003 (décès en excès)</td><td class="num">__NOUS_2003__</td><td class="num">–</td><td class="num">__INSERM_2003__ <sup>[3]</sup></td></tr>
      <tr><td>Surmortalité 2020</td><td class="num">__NOUS_2020__</td><td class="num">__NOUS_ORD_2020__</td><td class="num">__INSEE_2020__ <sup>[4]</sup></td></tr>
      <tr><td>Surmortalité 2021</td><td class="num">__NOUS_2021__</td><td class="num">__NOUS_ORD_2021__</td><td class="num">__INSEE_2021__ <sup>[4]</sup></td></tr>
      <tr><td>Surmortalité 2022</td><td class="num">__NOUS_2022__</td><td class="num">__NOUS_ORD_2022__</td><td class="num">__INSEE_2022__ <sup>[4]</sup></td></tr>
    </tbody>
  </table></div>
  <p class="note">Champs différents : France métropolitaine ici, France entière pour l'Inserm et l'Insee. L'Insee projette
  la mortalité par âge d'une décennie de référence qui inclut les grippes saisonnières.</p>
  <p>L'estimation de la canicule est très proche de celle de l'Inserm. Pour 2020, les deux méthodes concordent une fois
  retiré l'excès d'une année ordinaire (__NOUS_ORD_2020__ contre __INSEE_2020__). Pour 2021 et 2022, en revanche,
  l'estimation de cette note est plus basse que celle de l'Insee, car en fin de série la tendance s'appuie sur les années
  mêmes qu'elle évalue et absorbe une partie de l'excès. Il s'agit de la principale limite du modèle, qui plaide, pour
  les années récentes, en faveur d'une référence par âge comme celle de l'Insee.</p>

  <h3>Sensibilité aux hypothèses</h3>
  <div class="tbl"><table>
    <thead><tr><th>Variante du modèle</th><th class="num">Canicule 2003</th><th class="num">Covid, 2020</th><th class="num">Covid, 2020-2022</th></tr></thead>
    <tbody>
__SENS_ROWS__
    </tbody>
  </table></div>
  <p class="note">Décès en excès, arrondis. Canicule : 1er-20 août 2003.</p>
  <p>L'estimation de la canicule varie de moins de 5 % selon les variantes, alors que celle du Covid-19, qui s'étend
  sur trois ans, varie d'environ un tiers en fonction de la tendance retenue. Le classement des épisodes et l'ordre de
  grandeur obtenu face au choc réglementaire restent toutefois identiques dans toutes les variantes.</p>

  <h3>Limites et pistes d'approfondissement</h3>
  <ul class="method">
    <li>Raisonner en taux de mortalité par âge plutôt qu'en nombres de décès, à partir des populations par âge de l'Insee ;
    cela corrigerait en partie la fragilité du modèle en fin de série.</li>
    <li>Croiser les épisodes estivaux avec les températures journalières (données publiques de Météo-France) pour
    confirmer leur lien avec la chaleur, déduit ici de la seule date de leur pic.</li>
    <li>Étendre l'analyse à la France entière, disponible en données journalières depuis 1998.</li>
    <li>Reprendre la comparaison à Solvabilité II avec la structure par âge d'un portefeuille type.</li>
  </ul>

  <h3>Les quinze épisodes les plus coûteux</h3>
  <div class="tbl"><table>
    <thead><tr><th>Épisode</th><th>Type</th><th>Période</th><th class="num">Jours</th><th class="num">Décès en excès</th><th class="num">Pic</th></tr></thead>
    <tbody>
__EPISODE_ROWS__
    </tbody>
  </table></div>

  <h3>Références</h3>
  <ol class="refs">
    <li>Insee, <em>Décès selon le mois et le jour de l'année</em>, tables T79JDEC, T79MDEC, T80DEC et T1DEC, statistiques n° 9053719.</li>
    <li>Insee, <em>Bilan démographique 2025</em>, tableaux rétrospectifs, tableau POP1.</li>
    <li>Hémon D., Jougla E. (2003), <em>Surmortalité liée à la canicule d'août 2003</em>, rapport d'étape, Inserm.</li>
    <li>Insee Première n° 1902 (2022) et n° 1951 (2023), surmortalité observée en 2020, 2021 et 2022.</li>
    <li>Règlement délégué (UE) 2015/35 de la Commission, article 143 (risque de catastrophe en vie).</li>
    <li>Serfling R. E. (1963), « Methods for current statistical analysis of excess pneumonia-influenza deaths », <em>Public Health Reports</em>, 78(6).</li>
  </ol>
</section>

</main>
<footer class="col">Données Insee, librement réutilisables. Calculs et graphiques produits par le code Python joint à ce support
(<code>utils/build_report.py</code>, notebook <code>analyse_mortalite.ipynb</code>) ; le document se régénère entièrement à partir des sources.</footer>

<script>__PLOTLY__</script>
<script>
const D = __DATA__;
Plotly.register({moduleType:"locale", name:"fr", dictionary:{}, format:{
  days:["dimanche","lundi","mardi","mercredi","jeudi","vendredi","samedi"], shortDays:["dim.","lun.","mar.","mer.","jeu.","ven.","sam."],
  months:["janvier","février","mars","avril","mai","juin","juillet","août","septembre","octobre","novembre","décembre"],
  shortMonths:["janv.","févr.","mars","avr.","mai","juin","juil.","août","sept.","oct.","nov.","déc."],
  date:"%d/%m/%Y", decimal:",", thousands:" "}});
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const MOIS = ["janv.","févr.","mars","avr.","mai","juin","juil.","août","sept.","oct.","nov.","déc."];
const CONFIG = {displayModeBar:false, responsive:true, locale:"fr"};
const fmtInt = n => Math.round(n).toLocaleString("fr-FR");
const SANS = 'system-ui,-apple-system,"Segoe UI",Roboto,sans-serif';

function base(extra){
  const ax = {gridcolor:css("--grid"), linecolor:css("--axis"), zerolinecolor:css("--axis"), tickfont:{color:css("--muted"), size:12}, showline:true, ticks:"", automargin:true};
  const L = {
    paper_bgcolor:"rgba(0,0,0,0)", plot_bgcolor:"rgba(0,0,0,0)",
    font:{family:SANS, color:css("--ink-2"), size:13},
    margin:{l:8, r:12, t:10, b:8}, showlegend:false, separators:", ",
    hoverlabel:{bgcolor:css("--paper"), bordercolor:css("--axis"), font:{family:SANS, color:css("--ink"), size:13}},
    xaxis:Object.assign({}, ax), yaxis:Object.assign({}, ax, {showline:false})
  };
  for (const k in extra){ L[k] = (typeof extra[k]==="object" && !Array.isArray(extra[k]) && L[k]) ? Object.assign(L[k], extra[k]) : extra[k]; }
  return L;
}
const note = (x,y,text,opt) => Object.assign({x, y, text, showarrow:false, font:{size:12, color:css("--ink-2"), family:SANS}}, opt||{});

function drawAnnual(){
  const a = D.annual;
  const marks = [[1918,"1918 · grippe espagnole"],[1940,"1940 · exode"],[1969,"1969 · grippe de Hong Kong"],[2003,"2003 · canicule"],[2020,"2020 · Covid-19"]];
  const ann = marks.map(([yr,t]) => { const i = a.x.indexOf(yr);
    return {x:yr, y:a.y[i], text:t, showarrow:true, arrowhead:0, arrowwidth:1, arrowcolor:css("--axis"), ax:0, ay:-22, font:{size:11, color:css("--ink-2"), family:SANS}}; });
  const colors = a.x.map(y => [1918,1940,1969,2003,2020].includes(y) ? css("--accent") : css("--s1"));
  Plotly.react("c-annual", [{type:"bar", x:a.x, y:a.y, marker:{color:colors}, hovertemplate:"%{x} : %{y:,.0f} décès<extra></extra>"}],
    base({bargap:0.3, annotations:ann, yaxis:{rangemode:"tozero", tickformat:",.0f", range:[0, 960000]}, xaxis:{dtick:20}}), CONFIG);
}

function drawProfile(){
  const p = D.profile, last = p.x.length-1;
  const t = (name,color,w) => ({type:"scatter", mode:"lines", x:p.x, y:p.series[name], name, line:{color, width:w}, hovertemplate:name+" : %{y:.2f}<extra></extra>"});
  Plotly.react("c-profile", [t("1968-1979", css("--muted"), 1.5), t("2010-2019", css("--s1"), 2.5)],
    base({hovermode:"x unified", xaxis:{tickformat:"%b", dtick:"M1", hoverformat:"%d %B"}, yaxis:{tickformat:".2f"},
      shapes:[{type:"line", xref:"paper", x0:0, x1:1, y0:1, y1:1, line:{color:css("--axis"), width:1}}],
      annotations:[
        note(p.x[last-20], p.series["1968-1979"][last-20], "1968-1979", {xanchor:"right", yanchor:"bottom", xshift:-8, yshift:4, font:{size:12, color:css("--muted"), family:SANS}}),
        note(p.x[last-20], p.series["2010-2019"][last-20], "2010-2019", {xanchor:"left", yanchor:"top", xshift:6, yshift:-6, font:{size:12, color:css("--s1"), family:SANS}}),
        note("2001-07-04", 0.965, "vagues de chaleur", {yanchor:"bottom", font:{size:11, color:css("--muted"), family:SANS}})
      ]}), CONFIG);
}

function drawHeat(){
  const h = D.heat, x = Array.from({length:366}, (_,i) => i+1);
  const dates = h.years.map(y => x.map(d => { const dt = new Date(Date.UTC(y,0,d)); return dt.getUTCFullYear()===y ? dt.getUTCDate()+" "+MOIS[dt.getUTCMonth()]+" "+y : ""; }));
  const mid = css("--div-mid");  // zone neutre de ±5 % : le bruit reste gris
  const scale = [[0,css("--div-neg")],[0.25,css("--div-neg2")],[0.4375,mid],[0.5625,mid],[0.75,css("--div-pos2")],[1,css("--div-pos")]];
  const narrow = document.getElementById("c-heat").clientWidth < 600;
  const lab = (d,y,t,side) => note(d, y, t, {xanchor:side||"left", xshift:side==="right"?-10:10, font:{size:11, color:css("--ink"), family:SANS}, bgcolor:css("--paper"), borderpad:2});
  Plotly.react("c-heat", [{type:"heatmap", x, y:h.years, z:h.z, customdata:dates, zmin:-0.4, zmax:0.4, colorscale:scale, ygap:1, hoverongaps:false,
    colorbar:{orientation:"h", thickness:8, len:narrow?0.9:0.4, x:narrow?0.5:1, xanchor:narrow?"center":"right", y:1.02, yanchor:"bottom", outlinewidth:0,
      tickvals:[-0.4,-0.2,0,0.2,0.4], ticktext:["−40 %","−20 %","0","+20 %","≥ +40 %"], tickfont:{color:css("--muted"), size:11}},
    hovertemplate:"%{customdata}<br>Écart à l'attendu : %{z:+.0%}<extra></extra>"}],
    base({margin:{l:8, r:8, t:36, b:8},
      xaxis:{tickvals:[1,32,60,91,121,152,182,213,244,274,305,335], ticktext:MOIS, showgrid:false, showline:false},
      yaxis:{autorange:"reversed", dtick:5, showgrid:false},
      annotations:narrow?[]:[lab(240,2003,"canicule 2003"), lab(330,1969,"grippe de Hong Kong","right"), lab(100,2020,"Covid-19, 1re vague"), lab(300,2020,"2e vague","right")]}), CONFIG);
}

let dailyRange = null;
function drawDaily(){
  const d = D.daily;
  const tr = [
    {type:"scatter", mode:"lines", x:d.x, y:d.hi, line:{width:0}, hoverinfo:"skip"},
    {type:"scatter", mode:"lines", x:d.x, y:d.exp.map((v,i)=>2*v-d.hi[i]), fill:"tonexty", fillcolor:css("--band"), line:{width:0}, hoverinfo:"skip"},
    {type:"scatter", mode:"lines", x:d.x, y:d.exp, line:{color:css("--exp"), width:1.5}, hovertemplate:"Attendus : %{y:,.0f}<extra></extra>"},
    {type:"scatter", mode:"lines", x:d.x, y:d.obs, line:{color:css("--s1"), width:1.25}, hovertemplate:"Observés : %{y:,.0f}<extra></extra>"}
  ];
  Plotly.react("c-daily", tr, base({hovermode:"x unified",
    xaxis:{range:dailyRange, type:"date", hoverformat:"%A %d %B %Y",
      tickformatstops:[{dtickrange:[null,"M1"], value:"%d %b\n%Y"}, {dtickrange:["M1","M12"], value:"%b %Y"}, {dtickrange:["M12",null], value:"%Y"}],
      rangeslider:{thickness:0.07, bgcolor:css("--tint"), bordercolor:css("--rule"), borderwidth:1}},
    yaxis:{tickformat:",.0f"}}), CONFIG);
}

function buildControls(){
  const box = document.getElementById("ep-chips");
  const pad = (s,days) => { const t = new Date(s); t.setDate(t.getDate()+days); return t.toISOString().slice(0,10); };
  const picks = ["Canicule 2003","Covid, 1re vague","Grippe de Hong Kong","Covid, 2e vague","Grippe 2016-2017"];
  const items = picks.map(l => D.episodes.find(e => e.label===l)).filter(Boolean).map(e => ({label:e.label, range:[pad(e.debut,-60), pad(e.fin,60)]}));
  items.push({label:"1968-2025", range:[D.daily.x[0], D.daily.x[D.daily.x.length-1]]});
  items.forEach((it,i) => {
    const b = document.createElement("button"); b.type = "button"; b.textContent = it.label;
    if (i===0) b.classList.add("on");
    b.onclick = () => { box.querySelectorAll("button").forEach(x=>x.classList.remove("on")); b.classList.add("on");
      dailyRange = it.range; Plotly.relayout("c-daily", {"xaxis.range":it.range, "yaxis.autorange":true}); };
    box.appendChild(b);
  });
  dailyRange = items[0].range;
}

function drawShocks(){
  const E = D.episodes, types = [["Hiver","--s1"],["Chaleur","--s2"],["Covid-19","--s3"]];
  const maxEx = Math.max(...E.map(e=>e.exces));
  const narrow = document.getElementById("c-shocks").clientWidth < 600;
  const show = new Set(narrow ? ["Canicule 2003","Covid, 2e vague"] : ["Canicule 2003","Grippe de Hong Kong","Covid, 1re vague","Covid, 2e vague","Covid, Omicron","Grippe 2016-2017"]);
  const maxPx = narrow ? 34 : 54;
  const tr = types.map(([t,v]) => { const s = E.filter(e=>e.type===t); return {
    type:"scatter", mode:"markers", x:s.map(e=>e.jours), y:s.map(e=>e.pic),
    marker:{color:css(v), opacity:0.85, size:s.map(e=>e.exces), sizemode:"area", sizeref:2*maxEx/(maxPx*maxPx), sizemin:5, line:{color:css("--paper"), width:1.5}},
    customdata:s.map(e=>[e.label, fmtInt(e.exces), e.debut.split("-").reverse().join("/"), e.fin.split("-").reverse().join("/")]),
    hovertemplate:"<b>%{customdata[0]}</b><br>%{customdata[2]} – %{customdata[3]}<br>Durée : %{x} jours · pic : %{y:+.0%}<br>Décès en excès : %{customdata[1]}<extra></extra>"}; });
  const ann = E.filter(e=>show.has(e.label)).map(e => { const r = Math.sqrt(e.exces/maxEx)*maxPx/2+4, top = e.jours > 100;
    return note(Math.log10(e.jours), e.pic, e.label, {xanchor:top?"center":"left", yanchor:top?"bottom":"middle", xshift:top?0:r, yshift:top?r:0}); });
  Plotly.react("c-shocks", tr, base({hovermode:"closest",
    xaxis:{type:"log", title:{text:"Durée de l'épisode (jours)", font:{size:12, color:css("--muted")}}, tickvals:[5,10,20,30,40,60,90,130], range:[Math.log10(7), Math.log10(200)]},
    yaxis:{title:{text:"Pic d'écart journalier", font:{size:12, color:css("--muted")}}, tickformat:"+.0%", rangemode:"tozero"},
    annotations:ann}), CONFIG);
}

function drawRoll(){
  const r = D.roll12, acc = css("--accent");
  Plotly.react("c-roll", [
    {type:"scatter", mode:"lines", x:r.x, y:r.y, line:{color:css("--s1"), width:1.75}, fill:"tozeroy", fillcolor:css("--band"),
     hovertemplate:"12 mois achevés le %{x|%d %B %Y}<br>Excès : %{y:.3f} % de la population<extra></extra>"}],
    base({hovermode:"x",
      xaxis:{type:"date", dtick:"M60", tickformat:"%Y"},
      yaxis:{ticksuffix:" %", tickformat:".2f", range:[-0.03, 0.17], zeroline:true},
      shapes:[{type:"line", xref:"paper", x0:0, x1:1, y0:r.shock, y1:r.shock, line:{color:acc, width:1.5}}],
      annotations:[
        note(0, r.shock, "Choc catastrophe Solvabilité II : 0,15 %", {xref:"paper", xanchor:"left", yanchor:"bottom", yshift:2, font:{size:12, color:acc, family:SANS}}),
        note(r.worst[0], r.worst[1], "Covid-19 : "+r.worst[1].toFixed(3).replace(".",",")+" %", {xanchor:"right", yanchor:"bottom", xshift:-6, yshift:2}),
        note(r.pre[0], r.pre[1], "Hong Kong : "+r.pre[1].toFixed(3).replace(".",",")+" %", {xanchor:"left", yanchor:"bottom", xshift:6, yshift:2})
      ]}), CONFIG);
}

function drawAll(){ drawAnnual(); drawProfile(); drawHeat(); drawDaily(); drawShocks(); drawRoll(); }

const root = document.documentElement, themeBtn = document.getElementById("theme");
const isDark = () => root.dataset.theme ? root.dataset.theme==="dark" : matchMedia("(prefers-color-scheme: dark)").matches;
const syncBtn = () => themeBtn.textContent = isDark() ? "Thème clair" : "Thème sombre";
themeBtn.onclick = () => { root.dataset.theme = isDark() ? "light" : "dark"; syncBtn(); drawAll(); };
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { syncBtn(); drawAll(); });

const links = [...document.querySelectorAll(".bar a")];
const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle("on", a.getAttribute("href")==="#"+e.target.id)); }), {rootMargin:"-30% 0px -60% 0px"});
document.querySelectorAll("main section").forEach(s => io.observe(s));

let resizeTimer;
addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => { drawHeat(); drawShocks(); }, 250); });

syncBtn(); buildControls(); drawAll();
</script>
</body>
</html>
"""


def main() -> Path:
    """Calcule tout et écrit le support HTML. Renvoie le chemin du fichier."""
    payload, facts, tables = build_payload()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(render(payload, facts, tables), encoding="utf-8")
    print(f"Écrit : {OUT.name} ({OUT.stat().st_size / 1e6:.1f} Mo), {len(payload['episodes'])} épisodes")
    return OUT


if __name__ == "__main__":
    main()
