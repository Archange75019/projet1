"""Filtrage des lignes, corrections et variables dérivées (source unique)."""

import re

import numpy as np
import pandas as pd

from scripts.config import CIBLES

# Les deux cibles doivent être valides : même périmètre de bâtiments pour les deux modèles
CIBLES_COLONNES = tuple(CIBLES.values())
# Columbia Center, plus haute tour de Seattle : au-delà, la valeur est incohérente
MAX_ETAGES = 76
# Virgules séparant les usages, hors parenthèses : « Repair Services (Vehicle, Shoe, etc) »
SEPARATEUR_USAGES = re.compile(r",(?![^()]*\))")
# Hébergement collectif de longue durée (résidences étudiantes, maisons de retraite) :
# destiné à l'habitation, donc hors périmètre. Les hôtels (séjour court) sont conservés.
HEBERGEMENT = re.compile(
    r"Residence Hall|Dormitory|Senior Care|Residential Care|Lodging/Residential", re.IGNORECASE
)
# Usage principal plus de 1,5 fois plus grand que la surface totale : erreur de saisie.
# En dessous, l'écart reste modeste (arrondis, parking compté deux fois) : signalé, pas supprimé.
SEUIL_SURFACE_USAGE = 1.5


def _compter_usages(val: object) -> int:
    if pd.isna(val):
        return 0
    usages = (x.strip() for x in SEPARATEUR_USAGES.split(str(val)))
    return len([x for x in usages if x and x != "Parking"])


def filtrer_hors_multifamily(
        df: pd.DataFrame,
        mode: str = "primary",
) -> pd.DataFrame:
    """Exclut les bâtiments résidentiels ('family') selon l'usage principal ou tout usage."""
    if mode not in {"any", "primary"}:
        raise ValueError("mode doit être 'any' ou 'primary'.")

    cols_cibles = (
        ["BuildingType", "LargestPropertyUseType"]
        if mode == "primary"
        else ["BuildingType", "LargestPropertyUseType", "ListOfAllPropertyUseTypes"]
    )

    masque = pd.Series(False, index=df.index)
    for col in cols_cibles:
        if col not in df.columns:
            continue
        masque |= (
            df[col]
            .fillna("")
            .astype(str)
            .str.contains(r"family", case=False, regex=True)
        )

    return df.loc[~masque].copy()


def filtrer_hors_hebergement(df: pd.DataFrame) -> pd.DataFrame:
    """Exclut l'hébergement collectif (résidences étudiantes, maisons de retraite...)."""
    masque = pd.Series(False, index=df.index)
    for col in ("PrimaryPropertyType", "LargestPropertyUseType"):
        if col in df.columns:
            masque |= df[col].fillna("").astype(str).str.contains(HEBERGEMENT)
    return df.loc[~masque].copy()


def corriger_number_of_buildings(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige NumberofBuildings == 0 à 1 lorsqu'une surface totale > 0 est renseignée."""
    out = df.copy()
    if {"PropertyGFATotal", "NumberofBuildings"}.issubset(out.columns):
        mask = (out["PropertyGFATotal"] > 0) & (out["NumberofBuildings"] == 0)
        out.loc[mask, "NumberofBuildings"] = 1
    return out


def corriger_number_of_floors(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace un nombre d'étages impossible (0 ou > MAX_ETAGES) par une valeur manquante."""
    out = df.copy()
    if "NumberofFloors" in out.columns:
        etages = out["NumberofFloors"]
        out["NumberofFloors"] = etages.mask((etages <= 0) | (etages > MAX_ETAGES))
    return out


def nettoyer_lignes(
        df: pd.DataFrame,
        cibles: tuple[str, ...] = CIBLES_COLONNES,
        hors_multifamily: bool = True,
        multifamily_mode: str = "any",
        hors_hebergement: bool = True,
        exclure_outliers: bool = True,
        exclure_default_data: bool = True,
        seuil_surface_usage: float | None = SEUIL_SURFACE_USAGE,
        verbose: bool = True,
) -> pd.DataFrame:
    """Filtre les lignes hors périmètre, les cibles invalides (énergie ET émissions > 0)
    et les indicateurs qualité."""
    out = df.drop_duplicates().copy()
    if verbose:
        print(f"Lignes initiales (sans doublons) : {len(out)}")

    if hors_multifamily:
        out = filtrer_hors_multifamily(out, mode=multifamily_mode)
        if verbose:
            print(f"Après exclusion multifamily (mode={multifamily_mode}) : {len(out)}")
    if hors_hebergement:
        out = filtrer_hors_hebergement(out)
        if verbose:
            print(f"Après exclusion hébergement collectif : {len(out)}")

    out = corriger_number_of_buildings(out)
    out = corriger_number_of_floors(out)
    for cible in cibles:
        out = out[out[cible].notna() & (out[cible] > 0)].copy()
    if verbose:
        print(f"Après cibles valides (énergie et émissions > 0) : {len(out)}")

    if exclure_outliers and "Outlier" in out.columns:
        out = out[out["Outlier"].isna()].copy()
    if exclure_default_data and "DefaultData" in out.columns:
        out = out[~out["DefaultData"].fillna(False).astype(bool)].copy()
    if verbose:
        print(f"Après filtres qualité (Outlier / DefaultData) : {len(out)}")

    mask_gfa = out["PropertyGFATotal"].notna() & (out["PropertyGFATotal"] > 0)
    if "PropertyGFAParking" in out.columns:
        mask_gfa &= out["PropertyGFAParking"].fillna(0).between(0, out["PropertyGFATotal"])
    out = out.loc[mask_gfa]
    if seuil_surface_usage is not None and "LargestPropertyUseTypeGFA" in out.columns:
        ratio = out["LargestPropertyUseTypeGFA"] / out["PropertyGFATotal"]
        out = out.loc[~(ratio > seuil_surface_usage)]
    out = out.reset_index(drop=True)
    if verbose:
        print(f"Après contrôle cohérence surfaces : {len(out)}")

    return out


def normaliser_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Harmonise la casse et les espaces sur les colonnes catégorielles."""
    out = df.copy()
    if "Neighborhood" in out.columns:
        out["Neighborhood"] = (
            out["Neighborhood"].astype("string").str.strip().str.upper()
        )
        out["Neighborhood"] = out["Neighborhood"].replace("DELRIDGE NEIGHBORHOODS", "DELRIDGE")
    for col in ("BuildingType", "PrimaryPropertyType", "LargestPropertyUseType"):
        if col in out.columns:
            out[col] = out[col].astype("string").str.strip()
    return out


def ajouter_features(df: pd.DataFrame, annee_reference: int = 2016) -> pd.DataFrame:
    """Crée les variables dérivées avant suppression des colonnes brutes."""
    out = df.copy()

    if "YearBuilt" in out.columns:
        out["building_age"] = annee_reference - out["YearBuilt"]

    if {"LargestPropertyUseTypeGFA", "PropertyGFATotal"}.issubset(out.columns):
        mask_gfa = (
                out["LargestPropertyUseTypeGFA"].notna()
                & out["PropertyGFATotal"].notna()
                & (out["PropertyGFATotal"] > 0)
        )
        # Surface de l'usage principal supérieure à la surface totale : signalée avant écrêtage
        out["surface_usage_incoherente"] = (
                out["LargestPropertyUseTypeGFA"] > out["PropertyGFATotal"]
        )
        out["largest_use_ratio"] = np.nan
        out.loc[mask_gfa, "largest_use_ratio"] = (
                out.loc[mask_gfa, "LargestPropertyUseTypeGFA"]
                / out.loc[mask_gfa, "PropertyGFATotal"]
        ).clip(lower=0.0, upper=1.0)

    if {"PropertyGFAParking", "PropertyGFATotal"}.issubset(out.columns):
        denom_park = out["PropertyGFATotal"].replace(0, np.nan)
        out["parking_ratio"] = (
                out["PropertyGFAParking"] / denom_park
        ).clip(lower=0.0, upper=1.0)

    if {"PropertyGFABuilding(s)", "NumberofFloors"}.issubset(out.columns):
        # corriger_number_of_floors a déjà remplacé les 0 par une valeur manquante
        out["gfa_per_floor"] = out["PropertyGFABuilding(s)"] / out["NumberofFloors"]

    # Sources d'énergie présentes : information structurelle (le bâtiment est-il raccordé
    # au gaz ou à la vapeur ?), sans la quantité consommée, donc sans fuite de la cible.
    for source, colonne in (("a_gaz", "NaturalGas(kBtu)"), ("a_vapeur", "SteamUse(kBtu)")):
        if colonne in out.columns:
            out[source] = (out[colonne].fillna(0) > 0).astype(int)

    if "ListOfAllPropertyUseTypes" in out.columns:
        out["num_use_types"] = out["ListOfAllPropertyUseTypes"].apply(_compter_usages)
        out["is_multi_use"] = out["num_use_types"] > 1

    return out