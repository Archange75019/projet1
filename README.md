# Seattle : prédire la consommation d'énergie et les émissions de CO₂ des bâtiments

Deux cibles, un seul pipeline :

| Cible | Colonne | Unité |
|---|---|---|
| Consommation d'énergie | `SiteEnergyUse(kBtu)` | kBtu |
| Émissions de CO₂ | `TotalGHGEmissions` | tCO₂e |

## Organisation

```
data/2016-building-energy-benchmarking.csv   données brutes
data/processed/                              jeux nettoyé et encodé (générés)
notebooks/notebook.ipynb                     missions 1 à 5 : exploration, features, préparation, modèles, optimisation
scripts/config.py                            cibles, unités, graine, taille du test (source unique)
scripts/clean_row.py                         lignes : filtres, corrections, variables dérivées
scripts/clean_column.py                      colonnes : sélection
scripts/modelisation.py                      module de fonctions : X / y, découpage, prétraitement, métriques, comparaison, optimisation du SVR
scripts/amelioration.py                      Ridge, Lasso, SVR réglé, sur 5 découpages, pour les deux cibles (appelé par la section 26 du notebook)
```

## Règles communes aux deux cibles

- Les deux cibles doivent être valides (> 0) : mêmes 1 439 bâtiments pour les deux modèles.
- Chaque cible est retirée des variables explicatives de l'autre (fuite de données).
- Même découpage train/test (70/30, stratifié sur les déciles de la consommation), même validation croisée à 5 plis.
- Cibles en `log1p` ; MAE restituée dans l'unité de la cible.
- Aucun score ENERGY STAR dans le modèle de référence (calculé à partir des consommations, manquant à 35 %).

## Exécution

Depuis la racine du projet :

```
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebooks/notebooks.ipynb
```

Les optimisations du notebook (`GridSearchCV` du RandomForest en section 22 et du SVR en section 27) sont longues : prévoir plusieurs dizaines de minutes sur un seul cœur.