# Le calendrier de la mortalité

Analyse et visualisation de la mortalité journalière en France métropolitaine, de 1968 à 2025 : saisonnalité,
épisodes de surmortalité et lecture actuarielle des chocs.

**Démo en ligne : [mlassst.github.io/mortalite-france-dataviz](https://mlassst.github.io/mortalite-france-dataviz/)**

![Écart quotidien à la mortalité attendue, 1968-2025](docs/apercu.png)

Projet réalisé dans le cadre du Challenge Data Visualisation en Actuariat 2026 de l'Institut des actuaires.

## Résultats principaux

- Un jour de janvier compte en moyenne 27 % de décès de plus qu'un jour d'août (2010-2019), et ce profil saisonnier
  a très peu évolué depuis les années 1970.
- La hausse du nombre de décès depuis 2004 (+24 %) s'explique principalement par le vieillissement des générations
  du baby-boom.
- 44 épisodes de surmortalité sont identifiés depuis 1968. La canicule d'août 2003 est le plus intense
  (+171 % le 12 août) ; la grippe de Hong Kong (1969-1970) et le Covid-19 sont les plus lourds en nombre de décès.
- Sur les douze mois les plus défavorables (mars 2020 à mars 2021), l'excès de décès atteint 0,114 % de la
  population, soit environ 76 % du choc catastrophe en vie de Solvabilité II (simple ordre de grandeur).
- Les estimations sont cohérentes avec les références publiées : 15 457 décès en excès pour la canicule du
  1er au 20 août 2003, contre 14 800 selon l'Inserm (France entière).

## Méthode

1. **Données** : décès quotidiens de l'Insee (table T79JDEC), contrôlés par recoupement avec les tables mensuelles
   T79MDEC et T80DEC (696 mois identiques).
2. **Mortalité attendue** : régression de Poisson de type Serfling, avec une tendance en spline naturelle
   (5 degrés de liberté) et un cycle saisonnier à deux harmoniques, estimée hors années 2020-2022 et hors pics.
3. **Épisodes** : périodes où les décès dépassent de plus de 10 % le niveau attendu (moyenne sur 7 jours),
   avec au moins 2 000 décès en excès.
4. **Lecture actuarielle** : excès cumulé sur douze mois glissants rapporté à la population, mis en regard du choc
   de +0,15 point de Solvabilité II (règlement délégué (UE) 2015/35, article 143).
5. **Robustesse** : comparaison aux estimations de l'Inserm et de l'Insee, et réestimation sous six variantes
   du modèle.

## Structure

```
utils/
    load_data.py        téléchargement et lecture des tables Insee
    baseline.py         modèle de mortalité attendue
    build_report.py     épisodes, indicateurs, robustesse, génération de la page HTML
analyse_mortalite.ipynb notebook qui déroule l'analyse étape par étape
docs/index.html         page de résultats (servie par GitHub Pages)
```

## Reproduire l'analyse

Python 3.9 ou plus récent.

```bash
pip install -r requirements.txt
jupyter notebook analyse_mortalite.ipynb
```

ou, sans Jupyter :

```bash
python3 -m utils.build_report
```

Les données sont téléchargées automatiquement depuis insee.fr au premier lancement (dossier `data/raw/`, non
versionné), puis la page `docs/index.html` est régénérée. Elle est autonome et s'ouvre sans connexion internet.

## Sources

- Insee, *Décès selon le mois et le jour de l'année* (statistiques n° 9053719) : tables T79JDEC, T79MDEC, T80DEC, T1DEC.
- Insee, *Bilan démographique 2025*, tableau POP1.
- Hémon D., Jougla E. (2003), *Surmortalité liée à la canicule d'août 2003*, rapport d'étape, Inserm.
- Insee Première n° 1902 (2022) et n° 1951 (2023).
- Règlement délégué (UE) 2015/35, article 143.

Les données de l'Insee sont réutilisées dans le respect de leurs conditions de réutilisation, avec mention de la source.

## Licence

Code sous licence MIT (voir `LICENSE`).
