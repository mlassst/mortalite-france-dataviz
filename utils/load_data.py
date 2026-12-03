"""Chargement et nettoyage des tables Insee de décès (page 9053719).

Les CSV sont téléchargés automatiquement depuis l'Insee au premier lancement (dans data/raw).

Codes spéciaux Insee :
  - "so" : sans objet (jours inexistants, ex. 30 février)
  - "nd" : non disponible (ex. champ FR avant 1998 en journalier)
Champs : FM = France métropolitaine ; FR = France entière (hors Mayotte avant 2014).
"""
import urllib.request
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
INSEE_URL = "https://www.insee.fr/fr/statistiques/fichier/9053719/"
# Bilan démographique 2025, tableaux rétrospectifs (population au 1er janvier depuis 1901)
POP_URL = "https://www.insee.fr/fr/statistiques/fichier/8721185/1_Pop_annu_compo_evol.xlsx"
NA = ["so", "nd"]


def _fetch(name: str, url: str, magic: tuple[bytes, ...]) -> Path:
    """Chemin local d'un fichier Insee ; le télécharge au premier usage s'il est absent.

    `magic` : débuts de fichier attendus, pour ne pas enregistrer une page d'erreur HTML.
    """
    path = RAW / name
    if not path.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        print(f"Téléchargement de {name} depuis l'Insee…")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if not data.startswith(magic):
            raise RuntimeError(f"{name} : réponse inattendue de l'Insee (fichier déplacé ?)")
        tmp = path.with_suffix(".part")  # écriture atomique : pas de fichier tronqué si ça coupe
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def _csv(name: str) -> Path:
    return _fetch(name, INSEE_URL + name, (b"CHAMP2;", b"ANNEE_"))


def load_population() -> pd.Series:
    """Population moyenne de l'année, France métropolitaine (moyenne des 1er janvier encadrants).

    Source : Insee, bilan démographique 2025, tableau POP1 (onglet FM). 2023-2025 provisoires.
    """
    path = _fetch("POP1_bilan_demographique.xlsx", POP_URL, (b"PK",))  # un .xlsx est un zip
    df = pd.read_excel(path, sheet_name="FM", header=None, skiprows=4, usecols=[0, 11])
    df.columns = ["annee", "pop_moyenne"]
    df["annee"] = pd.to_numeric(df.annee.astype(str).str[:4], errors="coerce")  # "2024 (p)" -> 2024
    df = df.dropna()
    df = df[pd.to_numeric(df.pop_moyenne, errors="coerce").notna()]
    return pd.Series(df.pop_moyenne.astype(float).values, index=df.annee.astype(int), name="population")


def load_daily(champ: str = "FM") -> pd.Series:
    """Décès quotidiens (T79JDEC), indexés par date. FM : 1968-2025, FR : 1998-2025."""
    df = pd.read_csv(_csv("T79JDEC.csv"), sep=";", dtype=str, na_values=NA)
    df.columns = ["champ", "annee", "mois", "jour", "n"]
    df = df[(df.champ == champ) & (df.jour != "MM")].dropna(subset=["n"])
    df["date"] = pd.to_datetime(df.annee + "-" + df.mois + "-" + df.jour)
    return df.set_index("date")["n"].astype(int).sort_index().rename("deces")


def load_monthly(champ: str = "FM", evenement: str = "DEC") -> pd.DataFrame:
    """Décès mensuels (T79MDEC). evenement : DEC (tous âges) ou DEC1A (moins d'un an)."""
    df = pd.read_csv(_csv("T79MDEC.csv"), sep=";", dtype=str, na_values=NA)
    df.columns = ["champ", "annee", "evenement", "mois", "n"]
    df = df[(df.champ == champ) & (df.evenement == evenement) & (df.mois != "AN")].dropna()
    return df.assign(annee=df.annee.astype(int), mois=df.mois.astype(int), n=df.n.astype(int))[
        ["annee", "mois", "n"]
    ]


def load_daily_mean_by_month(champ: str = "FM") -> pd.DataFrame:
    """Nombre moyen de décès par jour, pour chaque mois (T80DEC)."""
    df = pd.read_csv(_csv("T80DEC.csv"), sep=";", dtype=str, na_values=NA)
    df.columns = ["champ", "annee", "mois", "moyenne"]
    df = df[(df.champ == champ) & (df.mois != "AN")].dropna()
    return df.assign(annee=df.annee.astype(int), mois=df.mois.astype(int), moyenne=df.moyenne.astype(float))[
        ["annee", "mois", "moyenne"]
    ]


def load_annual(champ: str = "FM") -> pd.Series:
    """Décès annuels (T1DEC). FM : 1901-2025, FR : 1957-2025."""
    df = pd.read_csv(_csv("T1DEC.csv"), sep=";", dtype=str, na_values=NA).dropna()
    df = df[df.CHAMP2 == champ]
    return pd.Series(df.NBDEC.astype(int).values, index=df.ANNEE_1901_2025.astype(int), name="deces")


if __name__ == "__main__":
    d = load_daily()
    print(d.index.min().date(), "->", d.index.max().date(), f"({len(d)} jours)")
    print(load_annual().tail())
