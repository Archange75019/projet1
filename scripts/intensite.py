"""Amélioration des performances : prédire l'INTENSITÉ (log E - log surface) avec des modèles
à arbres, un encodage cible de l'usage calculé hors-pli, puis moyenner avec la régression linéaire.

Exécutable depuis la racine du projet :
    python -m scripts.intensite
    python -m scripts.intensite --sans-gaz        # sans les indicateurs a_gaz / a_vapeur

Pourquoi ça marche
- Un arbre ne sait pas "multiplier" : prédire log(E) directement l'oblige à redécouper la surface.
  En lui faisant prédire log(E) - log(surface) (l'intensité), la surface est gérée à part
  (coefficient fixé à 1) et l'arbre se concentre sur ce qui fait varier l'intensité : l'usage,
  l'âge, la localisation, le gaz.
- UsageEncoder résume « quelle intensité typique pour cet usage ? » et mélange les 3 premiers
  usages du bâtiment selon leurs surfaces. Il est calibré uniquement sur le train de chaque pli.

Principe d'évaluation identique à scripts/amelioration.py : tout est choisi sur le train,
le jeu de test ne sert qu'à la note finale, et l'exercice est répété sur 5 découpages.
"""

import argparse
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from scripts.clean_row import ajouter_features, nettoyer_lignes, normaliser_categories
from scripts.config import CIBLES, GRAINE, LIBELLES, UNITES
from scripts.modelisation import (
    charger_donnees, decouper, construire_preprocesseur, erreur_relative_mediane,
    indices_decoupage, mae_unite, preparer_Y,
)

warnings.filterwarnings("ignore")

RACINE_PROJET = Path(__file__).resolve().parents[1]
CSV_DEFAUT = RACINE_PROJET / "data" / "2016-building-energy-benchmarking.csv"

# ------------------------------------------------------------------ colonnes
NUM_BASE = ["NumberofBuildings", "PropertyGFATotal", "building_age", "x_km", "y_km",
            "largest_use_ratio", "parking_ratio", "gfa_per_floor", "a_gaz", "a_vapeur", "is_multi_use"]
NUM_EXTRA = ["log_gfa_usage", "second_ratio", "third_ratio", "age_sq"]
CAT_BASE = ["PrimaryPropertyType"]
CAT_EXTRA = ["LargestPropertyUseType"]
LOG_COLS = ["PropertyGFATotal", "gfa_per_floor", "NumberofBuildings"]
USE_T = ["LargestPropertyUseType", "SecondLargestPropertyUseType", "ThirdLargestPropertyUseType"]
USE_G = ["LargestPropertyUseTypeGFA", "SecondLargestPropertyUseTypeGFA", "ThirdLargestPropertyUseTypeGFA"]


def charger_donnees_etendu(path_csv: str | Path = CSV_DEFAUT) -> pd.DataFrame:
    """Même nettoyage de lignes que le projet, mais on garde les colonnes d'usage (2e/3e usage)
    nécessaires à l'encodage, et on ajoute quelques variables structurelles."""
    df = nettoyer_lignes(pd.read_csv(path_csv), verbose=False)
    df = ajouter_features(normaliser_categories(df))
    for c in USE_T:
        df[c] = df[c].astype("string").str.strip().astype(object)
        df[c] = df[c].where(df[c].notna(), np.nan)
    gfa = df["PropertyGFATotal"].replace(0, np.nan)
    df["log_gfa_usage"] = np.log(df["LargestPropertyUseTypeGFA"].clip(lower=1))
    df["second_ratio"] = (df["SecondLargestPropertyUseTypeGFA"].fillna(0) / gfa).clip(0, 1)
    df["third_ratio"] = (df["ThirdLargestPropertyUseTypeGFA"].fillna(0) / gfa).clip(0, 1)
    df["age_sq"] = (df["building_age"] / 50.0) ** 2
    return df


def extraire_X(df: pd.DataFrame, num: list[str] | None = None, cat: list[str] | None = None, avec_usage: bool = True) -> pd.DataFrame:
    num = (NUM_BASE + NUM_EXTRA) if num is None else num
    cat = (CAT_BASE + CAT_EXTRA) if cat is None else cat
    X = df[[*num, *cat]].copy()
    for c in num:
        X[c] = X[c].astype(float)
    for c in cat:
        X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
    if avec_usage:  # colonnes brutes réservées à UsageEncoder
        for c in USE_T:
            X[c] = df[c].astype(object).where(df[c].notna(), np.nan)
        for c in USE_G:
            X[c] = df[c].astype(float)
    return X


# ------------------------------------------------------------------ briques
class Intensite(BaseEstimator, RegressorMixin):
    """Apprend y - log(surface) puis rajoute log(surface) à la prédiction."""

    def __init__(self, modele=None, col="PropertyGFATotal"):
        self.modele = modele
        self.col = col

    def _off(self, X):
        return np.log(np.asarray(X[self.col], dtype=float))

    def fit(self, X, y):
        self.modele_ = clone(self.modele).fit(X, np.asarray(y) - self._off(X))
        return self

    def predict(self, X):
        return self.modele_.predict(X) + self._off(X)


class UsageEncoder(BaseEstimator, TransformerMixin):
    """Intensité moyenne par usage principal (lissée vers la moyenne globale) et intensité
    « attendue » du bâtiment, en mélangeant ses 3 usages selon leurs surfaces.
    En fit_transform, l'encodage est hors-pli : une ligne n'est jamais encodée avec sa propre cible."""

    def __init__(self, lissage: float = 5.0, plis: int = 5):
        self.lissage = lissage
        self.plis = plis

    def _table(self, types, y):
        g = float(np.mean(y))
        d = pd.DataFrame({"t": types, "y": y}).dropna(subset=["t"]).groupby("t")["y"].agg(["sum", "count"])
        return g, ((d["sum"] + self.lissage * g) / (d["count"] + self.lissage)).to_dict()

    def _appliquer(self, X, g, tab):
        enc = [np.array([tab.get(t, g) if isinstance(t, str) else g for t in X[c].astype(object)]) for c in USE_T]
        poids = [np.clip(np.nan_to_num(X[c].to_numpy(float)) / np.maximum(X["PropertyGFATotal"].to_numpy(float), 1), 0, 1)
                 for c in USE_G]
        melange = sum(p * e for p, e in zip(poids, enc)) / np.maximum(sum(poids), 1e-6)
        return np.c_[enc[0], melange]

    def fit(self, X, y):
        self.g_, self.tab_ = self._table(X[USE_T[0]].to_numpy(), np.asarray(y))
        return self

    def transform(self, X):
        return self._appliquer(X, self.g_, self.tab_)

    def fit_transform(self, X, y):
        y = np.asarray(y)
        self.fit(X, y)
        out = np.zeros((len(X), 2))
        for a, b in KFold(self.plis, shuffle=True, random_state=0).split(X):
            g, tab = self._table(X.iloc[a][USE_T[0]].to_numpy(), y[a])
            out[b] = self._appliquer(X.iloc[b], g, tab)
        return out

    def get_feature_names_out(self, names=None):
        return np.array(["usage_intensite", "melange_intensite"])


class Moyenne(BaseEstimator, RegressorMixin):
    """Moyenne simple des prédictions (en log) de plusieurs modèles."""

    def __init__(self, modeles=None):
        self.modeles = modeles

    def fit(self, X, y):
        self.modeles_ = [clone(m).fit(X, y) for m in self.modeles]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.modeles_], axis=0)


def preprocesseur(num, cat, echelle=True, freq_min=None, encodage=False) -> ColumnTransformer:
    log = [c for c in LOG_COLS if c in num]
    autres = [c for c in num if c not in log]

    def etapes(avec_log):
        e = [("imp", SimpleImputer(strategy="median"))]
        if avec_log:
            e.append(("log", FunctionTransformer(np.log, feature_names_out="one-to-one")))
        if echelle:
            e.append(("sc", StandardScaler()))
        return Pipeline(e)

    blocs = [("log", etapes(True), log), ("num", etapes(False), autres)]
    if cat:
        blocs.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("enc", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=freq_min, sparse_output=False)),
        ]), cat))
    if encodage:
        blocs.append(("usage", Pipeline([("e", UsageEncoder()), ("s", StandardScaler())]), [*USE_T, *USE_G, "PropertyGFATotal"]))
    return ColumnTransformer(blocs)


def modeles(sans_gaz: bool = False) -> dict:
    """Candidats. Chaque entrée : (colonnes numériques, colonnes catégorielles, estimateur)."""
    ret = (lambda cols: [c for c in cols if not (sans_gaz and c in ("a_gaz", "a_vapeur"))])
    num_b, num_r = ret(NUM_BASE), ret(NUM_BASE + NUM_EXTRA)
    cat_r = CAT_BASE + CAT_EXTRA
    rf = lambda: RandomForestRegressor(300, min_samples_leaf=2, max_features=0.5, random_state=0, n_jobs=-1)
    gb = lambda: GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=3, min_samples_leaf=5,
                                           subsample=0.7, random_state=0)
    rfp = Intensite(Pipeline([("pre", preprocesseur(num_r, cat_r, False, 5, True)), ("reg", rf())]))
    gbp = Intensite(Pipeline([("pre", preprocesseur(num_r, cat_r, False, 5, True)), ("reg", gb())]))
    return {
        "RandomForest (intensité)": (num_r, cat_r, rfp),
        "GradientBoosting (intensité)": (num_r, cat_r, gbp),
        "Ensemble Lin+RF+GB": (num_r, cat_r, Moyenne([
            Pipeline([("sel", ColumnTransformer([("k", "passthrough", [*num_b, *CAT_BASE])], remainder="drop",
                                                verbose_feature_names_out=False).set_output(transform="pandas")),
                      ("m", Pipeline([("pre", preprocesseur(num_b, CAT_BASE)), ("reg", LinearRegression())]))]),
            rfp, gbp])),
    }


# ------------------------------------------------------------------ évaluation
def evaluer(graine: int, chemin: str | Path, df_ref, df_ext, cible: str, sans_gaz: bool) -> list[dict]:
    idx_tr, idx_te = indices_decoupage(df_ref, graine)
    Y = preparer_Y(df_ref)[cible]
    y_tr, y_te = Y.loc[idx_tr], Y.loc[idx_te]
    unite = UNITES[cible]
    lignes = []

    # Référence du projet (régression linéaire, mêmes variables, avec ou sans gaz)
    X_tr, X_te, ytr, yte = decouper(df_ref, cible, graine=graine)
    if sans_gaz:
        X_tr, X_te = X_tr.drop(columns=["a_gaz", "a_vapeur"]), X_te.drop(columns=["a_gaz", "a_vapeur"])
    ref = Pipeline([("preprocessor", construire_preprocesseur(X_tr)), ("regressor", LinearRegression())])
    pred = ref.fit(X_tr, ytr).predict(X_te)
    lignes.append({"graine": graine, "modèle": "Linéaire (référence)", "R2": r2_score(yte, pred),
                   f"MAE ({unite})": mae_unite(yte, pred), "Err. rel. méd.": erreur_relative_mediane(yte, pred)})

    for nom, (num, cat, est) in modeles(sans_gaz).items():
        X = extraire_X(df_ext, num, cat)
        pred = clone(est).fit(X.loc[idx_tr], y_tr).predict(X.loc[idx_te])
        lignes.append({"graine": graine, "modèle": nom, "R2": r2_score(y_te, pred),
                       f"MAE ({unite})": mae_unite(y_te, pred), "Err. rel. méd.": erreur_relative_mediane(y_te, pred)})
    return lignes


def comparer(chemin: str | Path = CSV_DEFAUT, graines=(GRAINE, 0, 1, 2, 3),
             sans_gaz: bool = False, df_ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Compare la régression linéaire du projet aux modèles d'intensité, sur plusieurs découpages.

    df_ref : jeu déjà préparé par le notebook (df_model) ; sinon il est reconstruit par charger_donnees.
    Colonnes renvoyées : cible, graine, modèle, R2, MAE (unité), Err. rel. méd., gain R2 vs réf.
    """
    df_ref = charger_donnees(chemin) if df_ref is None else df_ref
    df_ext = charger_donnees_etendu(chemin)
    assert df_ref.index.equals(df_ext.index), "les deux jeux doivent avoir les mêmes lignes"
    tous = []
    for cible in CIBLES:
        res = pd.DataFrame([l for g in graines for l in evaluer(g, chemin, df_ref, df_ext, cible, sans_gaz)])
        res = res.rename(columns={f"MAE ({UNITES[cible]})": "MAE (unité)"})
        res["cible"] = cible
        # écart apparié à la référence, découpage par découpage
        base = res[res["modèle"] == "Linéaire (référence)"].set_index("graine")["R2"]
        res["gain R2 vs réf."] = res["R2"] - res["graine"].map(base)
        tous.append(res)
    return pd.concat(tous, ignore_index=True)


def resumer(res: pd.DataFrame, cible: str) -> pd.DataFrame:
    """Moyenne et écart-type par modèle pour une cible."""
    r = res[res["cible"] == cible]
    return r.groupby("modèle", sort=False)[["R2", "gain R2 vs réf.", "MAE (unité)", "Err. rel. méd."]].agg(["mean", "std"])


def main(chemin: str | Path = CSV_DEFAUT, graines=(GRAINE, 0, 1, 2, 3),
         sans_gaz: bool = False) -> pd.DataFrame:
    res = comparer(chemin, graines, sans_gaz)
    for cible in CIBLES:
        print(f"\n##### {LIBELLES[cible].upper()}{' (sans a_gaz / a_vapeur)' if sans_gaz else ''}"
              f" | MAE en {UNITES[cible]} #####")
        print(resumer(res, cible).round(3).to_string())
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sans-gaz", action="store_true")
    parser.add_argument("--csv", default=str(CSV_DEFAUT))
    args = parser.parse_args()
    main(args.csv, sans_gaz=args.sans_gaz)
