"""Préparation de X et y, découpage, prétraitement et évaluation, pour les deux cibles :
la consommation d'énergie (SiteEnergyUse) et les émissions de CO₂ (TotalGHGEmissions).

Module de fonctions, utilisé par le notebook (notebooks/notebook.ipynb) et par
scripts/amelioration.py : il n'est pas exécutable seul.

Principes communs aux deux cibles :
- mêmes bâtiments (les deux cibles doivent être valides) et mêmes variables explicatives ;
- même découpage train/test (stratifié sur la consommation), même validation croisée ;
- chaque cible est exclue des variables explicatives de l'autre (fuite de données :
  les émissions se calculent à partir des consommations par source d'énergie).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    make_scorer, mean_absolute_error, r2_score, root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from scripts.clean_column import nettoyer_colonnes
from scripts.clean_row import ajouter_features, nettoyer_lignes, normaliser_categories
from scripts.config import CIBLE_STRATIFICATION, CIBLES, GRAINE, TAILLE_TEST, UNITES

# Redondante avec parking_ratio
COLS_HORS_MODELE = ["PropertyGFAParking"]
# Variables très asymétriques : le log évite qu'un campus de 111 bâtiments ne fasse extrapoler le modèle linéaire
LOG_COLS = ["PropertyGFATotal", "gfa_per_floor", "NumberofBuildings"]


# --------------------------------------------------------------------------- données

def charger_donnees(path_csv: str | Path, verbose: bool = False) -> pd.DataFrame:
    """CSV brut -> lignes filtrées, variables dérivées, colonnes sélectionnées."""
    df = nettoyer_lignes(pd.read_csv(path_csv), verbose=verbose)
    df = ajouter_features(normaliser_categories(df))
    return nettoyer_colonnes(df, verbose=verbose)


def preparer_Y(df: pd.DataFrame) -> pd.DataFrame:
    """Les deux cibles en log1p (distributions très asymétriques), une colonne par cible."""
    return pd.DataFrame(
        {cle: np.log1p(df[col].astype(float)) for cle, col in CIBLES.items()}
    )


def preparer_X_y(
        df: pd.DataFrame,
        cible: str = "energie",
        inclure_energystar: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Variables explicatives sans fuite de données (les deux cibles sont retirées) et
    cible demandée ('energie' ou 'ges') en log1p."""
    if cible not in CIBLES:
        raise ValueError(f"cible doit être l'une de {list(CIBLES)}.")
    a_retirer = [*CIBLES.values(), *COLS_HORS_MODELE]
    if not inclure_energystar:
        a_retirer.append("ENERGYSTARScore")
    X = df.drop(columns=a_retirer, errors="ignore").copy()
    y = preparer_Y(df)[cible]

    if "CouncilDistrictCode" in X.columns:
        X["CouncilDistrictCode"] = X["CouncilDistrictCode"].astype(str)
    # scikit-learn gère mal pd.NA : on le remplace par np.nan
    for col in X.select_dtypes(exclude=["number", "bool"]).columns:
        X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
    return X, y


def indices_decoupage(df: pd.DataFrame, graine: int = GRAINE):
    """Découpage 70/30 stratifié sur les déciles de la consommation : identique pour les
    deux cibles, qui sont ainsi évaluées sur les mêmes bâtiments."""
    strat = pd.qcut(preparer_Y(df)[CIBLE_STRATIFICATION], q=10, labels=False)
    return train_test_split(df.index, test_size=TAILLE_TEST, random_state=graine, stratify=strat)


def decouper(
        df: pd.DataFrame,
        cible: str = "energie",
        inclure_energystar: bool = False,
        graine: int = GRAINE,
):
    """X_train, X_test, y_train, y_test pour la cible demandée (même découpage pour les deux)."""
    X, y = preparer_X_y(df, cible, inclure_energystar)
    idx_train, idx_test = indices_decoupage(df, graine)
    return X.loc[idx_train], X.loc[idx_test], y.loc[idx_train], y.loc[idx_test]


# --------------------------------------------------------------------------- prétraitement

def colonnes_par_type(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_cols = X.select_dtypes(exclude=["number", "bool"]).columns.tolist()
    num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    return num_cols, cat_cols


def transformer_num() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def transformer_log() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])


def transformer_cat() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])


def construire_preprocesseur(X: pd.DataFrame) -> ColumnTransformer:
    """Tolère les colonnes de LOG_COLS absentes de X (jeux de variables épurés)."""
    num_cols, cat_cols = colonnes_par_type(X)
    log_cols = [c for c in LOG_COLS if c in X.columns]
    autres_num = [c for c in num_cols if c not in log_cols]
    return ColumnTransformer([
        ("log", transformer_log(), log_cols),
        ("num", transformer_num(), autres_num),
        ("cat", transformer_cat(), cat_cols),
    ])


def sauvegarder_dataset_encode(
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        Y_train: pd.DataFrame,
        Y_test: pd.DataFrame,
        path_csv: str | Path,
) -> pd.DataFrame:
    """Encode train/test sans fuite, puis sauvegarde un CSV entièrement numérique.

    Y_train / Y_test : une colonne par cible (voir preparer_Y), enregistrées sous
    log1p_energie et log1p_ges.
    """
    preprocesseur = construire_preprocesseur(X_train)
    matrice_train = preprocesseur.fit_transform(X_train)
    matrice_test = preprocesseur.transform(X_test)
    if hasattr(matrice_train, "toarray"):
        matrice_train = matrice_train.toarray()
        matrice_test = matrice_test.toarray()

    noms = preprocesseur.get_feature_names_out()
    morceaux = []
    for matrice, X_j, Y_j, est_train in ((matrice_train, X_train, Y_train, 1),
                                         (matrice_test, X_test, Y_test, 0)):
        encode = pd.DataFrame(matrice, columns=noms, index=X_j.index)
        for cle in CIBLES:
            encode[f"log1p_{cle}"] = Y_j[cle]
        encode["is_train"] = est_train
        morceaux.append(encode)
    dataset_encode = pd.concat(morceaux).sort_index()

    colonnes_non_numeriques = dataset_encode.select_dtypes(exclude="number").columns
    if len(colonnes_non_numeriques):
        raise ValueError(f"Colonnes non numériques après encodage : {colonnes_non_numeriques.tolist()}")

    path_csv = Path(path_csv)
    path_csv.parent.mkdir(parents=True, exist_ok=True)
    dataset_encode.to_csv(path_csv, index=False)
    return dataset_encode


# --------------------------------------------------------------------------- métriques

def mae_unite(y_true_log, y_pred_log) -> float:
    """MAE dans l'unité de la cible (kBtu ou tCO₂e), après retour de l'échelle log1p."""
    return mean_absolute_error(np.expm1(y_true_log), np.expm1(y_pred_log))


def erreur_relative_mediane(y_true_log, y_pred_log) -> float:
    reel = np.expm1(y_true_log)
    return float(np.median(np.abs(np.expm1(y_pred_log) - reel) / reel))


SCORING = {
    "r2": "r2",
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "mae_unite": make_scorer(mae_unite, greater_is_better=False),
    "err_rel": make_scorer(erreur_relative_mediane, greater_is_better=False),
}


def modeles_de_base() -> dict:
    return {
        "Dummy": DummyRegressor(),
        "Régression linéaire": LinearRegression(),
        "RandomForest": RandomForestRegressor(random_state=GRAINE, n_jobs=-1),
        "SVR": SVR(),
    }


def comparer_modeles(X_train, y_train, cv, cible: str = "energie", modeles: dict | None = None) -> pd.DataFrame:
    """Validation croisée des modèles de base sur le train, mêmes plis et mêmes métriques."""
    unite = UNITES[cible]
    lignes = []
    for nom, modele in (modeles or modeles_de_base()).items():
        pipe = Pipeline([("preprocessor", construire_preprocesseur(X_train)), ("regressor", modele)])
        s = cross_validate(pipe, X_train, y_train, cv=cv, scoring=SCORING, return_train_score=True)
        ligne = {"modèle": nom}
        for jeu, prefixe in (("train", "train"), ("validation", "test")):
            ligne[f"R2 {jeu}"] = s[f"{prefixe}_r2"].mean()
            ligne[f"MAE {jeu}"] = -s[f"{prefixe}_mae"].mean()
            ligne[f"RMSE {jeu}"] = -s[f"{prefixe}_rmse"].mean()
        ligne["R2 validation (écart-type)"] = s["test_r2"].std()
        ligne[f"MAE validation ({unite})"] = -s["test_mae_unite"].mean()
        ligne["Erreur relative médiane"] = -s["test_err_rel"].mean()
        lignes.append(ligne)
    return pd.DataFrame(lignes).set_index("modèle")


def evaluer_sur_test(modele, X_train, y_train, X_test, y_test) -> dict:
    """Entraîne sur le train et note sur le test (à n'utiliser qu'une fois par modèle retenu)."""
    pred = modele.fit(X_train, y_train).predict(X_test)
    return {
        "R2": r2_score(y_test, pred),
        "RMSE (log)": root_mean_squared_error(y_test, pred),
        "MAE": mae_unite(y_test, pred),
        "Erreur relative médiane": erreur_relative_mediane(y_test, pred),
    }


# --------------------------------------------------------------------------- optimisation

def optimiser_svr(X_train, y_train, cv) -> GridSearchCV:
    """GridSearchCV du SVR (48 combinaisons) sur le train ; le meilleur modèle est choisi sur le
    RMSE en log. Le R² de validation est conservé dans cv_results_ (mean_test_r2)."""
    pipe = Pipeline([
        ("preprocessor", construire_preprocesseur(X_train)),
        ("regressor", SVR(kernel="rbf")),
    ])
    grille = {
        "regressor__C": [0.1, 1.0, 10.0, 100.0],
        "regressor__epsilon": [0.05, 0.1, 0.2],
        "regressor__gamma": ["scale", "auto", 0.01, 0.05],
    }
    return GridSearchCV(
        estimator=pipe, param_grid=grille, cv=cv,
        scoring={"r2": "r2", "rmse_log": "neg_root_mean_squared_error"},
        refit="rmse_log", n_jobs=-1,
    ).fit(X_train, y_train)