"""Pistes d'amélioration : régularisation, épuration des variables, réglage du SVR,
pour la consommation d'énergie et pour les émissions de CO₂.

Exécutable depuis la racine du projet :
    python -m scripts.amelioration

Principe : tous les hyperparamètres sont choisis par validation croisée sur le TRAIN ;
le jeu de test n'est utilisé qu'une fois par modèle, pour la note finale.
"""

import warnings

import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR

from scripts.config import CIBLES, GRAINE, LIBELLES, UNITES
from scripts.modelisation import (
    charger_donnees, construire_preprocesseur, decouper, erreur_relative_mediane, mae_unite,
)

warnings.filterwarnings("ignore")

# Variables retirées : leur retrait ne change pas le R² en validation croisée (±0,002),
# elles ne font que rendre le modèle plus lourd (localisation redondante entre 4 colonnes,
# 13 quartiers, comptes de bâtiments dominés par un seul campus, drapeau de qualité).
COLS_BRUIT = [
    "Neighborhood", "CouncilDistrictCode", "Latitude", "Longitude",
    "BuildingType", "NumberofBuildings", "num_use_types", "surface_usage_incoherente",
]


def candidats() -> dict:
    """(colonnes à retirer, modèle, grille d'hyperparamètres) pour chaque candidat."""
    return {
        "Linéaire (référence du projet)": ([], LinearRegression(), {}),
        "Ridge":  (COLS_BRUIT, Ridge(), {"regressor__alpha": [0.3, 1, 3, 10, 30]}),
        "Lasso":  (COLS_BRUIT, Lasso(max_iter=50_000), {"regressor__alpha": [0.0003, 0.001, 0.003, 0.01]}),
        "SVR réglé": (COLS_BRUIT, SVR(), {
            "regressor__C": [3, 10, 30],
            "regressor__gamma": [0.005, 0.01, 0.02],
            "regressor__epsilon": [0.1, 0.2],
        }),
    }


def evaluer(graine: int, df: pd.DataFrame, cible: str = "energie") -> list[dict]:
    X_train, X_test, y_train, y_test = decouper(df, cible, graine=graine)
    cv = KFold(n_splits=5, shuffle=True, random_state=graine)
    unite = UNITES[cible]
    lignes = []
    for nom, (a_retirer, modele, grille) in candidats().items():
        Xtr, Xte = X_train.drop(columns=a_retirer, errors="ignore"), X_test.drop(columns=a_retirer, errors="ignore")
        pipe = Pipeline([("preprocessor", construire_preprocesseur(Xtr)), ("regressor", modele)])
        if grille:
            pipe = GridSearchCV(pipe, grille, cv=cv, scoring="r2").fit(Xtr, y_train)
            params = {k.split("__")[1]: v for k, v in pipe.best_params_.items()}
        else:
            pipe.fit(Xtr, y_train)
            params = {}
        pred = pipe.predict(Xte)
        lignes.append({
            "cible": cible, "graine": graine, "modèle": nom, "R2 test": r2_score(y_test, pred),
            f"MAE test ({unite})": mae_unite(y_test, pred),
            "Err. rel. médiane": erreur_relative_mediane(y_test, pred),
            "params": params,
        })
    return lignes


def main(graines=(GRAINE, 0, 1, 2, 3)) -> None:
    df = charger_donnees("data/2016-building-energy-benchmarking.csv")
    for cible in CIBLES:
        lignes = []
        for g in graines:
            lignes += evaluer(g, df, cible)
            print(f"[{cible}] graine {g} terminée", flush=True)
        res = pd.DataFrame(lignes)
        mae = f"MAE test ({UNITES[cible]})"
        print(f"\n##### {LIBELLES[cible].upper()} #####")
        print(f"\n=== Découpage de référence (graine {GRAINE}) ===")
        print(res[res["graine"] == GRAINE].drop(columns=["graine", "cible"]).round(3).to_string(index=False))
        print(f"\n=== Moyenne ± écart-type sur {len(graines)} découpages train/test différents ===")
        synth = res.groupby("modèle", sort=False)[["R2 test", mae, "Err. rel. médiane"]].agg(["mean", "std"])
        print(synth.round(3).to_string())


if __name__ == "__main__":
    main()
