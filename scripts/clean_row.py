"""Filtrage des lignes, corrections et variables dérivées (source unique)."""

import re

import numpy as np
import pandas as pd

from scripts.config import CENTRE_LATITUDE, CENTRE_LONGITUDE, CIBLES, RAYON_TERRE_KM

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
# Part de surface en logement au-delà de laquelle un bâtiment est considéré résidentiel
SEUIL_PART_MULTIFAMILY = 0.5
COLS_USAGES = (
    ("LargestPropertyUseType", "LargestPropertyUseTypeGFA"),
    ("SecondLargestPropertyUseType", "SecondLargestPropertyUseTypeGFA"),
    ("ThirdLargestPropertyUseType", "ThirdLargestPropertyUseTypeGFA"),
)
LOGEMENT = re.compile(r"family", re.IGNORECASE)


def _compter_usages(val: object) -> int:
    if pd.isna(val):
        return 0
    usages = (x.strip() for x in SEPARATEUR_USAGES.split(str(val)))
    return len([x for x in usages if x and x != "Parking"])


def part_multifamily(df: pd.DataFrame) -> pd.Series:
    """Part de la surface totale occupée par un usage résidentiel ('family'), sur les 3 usages
    déclarés. NaN si la surface totale est absente ou nulle."""
    surface_logement = pd.Series(0.0, index=df.index)
    for col_type, col_gfa in COLS_USAGES:
        if col_type in df.columns and col_gfa in df.columns:
            est_logement = df[col_type].fillna("").astype(str).str.contains(LOGEMENT)
            surface_logement += df[col_gfa].fillna(0).where(est_logement, 0.0)
    return (surface_logement / df["PropertyGFATotal"].replace(0, np.nan)).clip(0, 1)


def filtrer_hors_multifamily(
        df: pd.DataFrame,
        mode: str = "primary",
        seuil_part: float = SEUIL_PART_MULTIFAMILY,
) -> pd.DataFrame:
    """Exclut les bâtiments résidentiels ('family').

    mode='primary' : BuildingType ou usage principal.
    mode='any'     : BuildingType, usage principal ou n'importe quel usage de la liste.
    mode='surface' : exclut si BuildingType ou PrimaryPropertyType est résidentiel (étiquettes
                     officielles, fiables même quand les surfaces d'usage sont absentes), ou si
                     la part de surface en logement dépasse seuil_part (3 usages pondérés par
                     leur surface). Rattrape les « Mixed Use » étiquetés non résidentiels mais
                     majoritairement logement, et conserve un bureau avec quelques appartements
                     (contrairement au mode 'any', qui l'exclut dès qu'un usage est « family »).
    """
    if mode not in {"any", "primary", "surface"}:
        raise ValueError("mode doit être 'any', 'primary' ou 'surface'.")

    if mode == "surface":
        masque = part_multifamily(df).fillna(0) > seuil_part
        for col in ("BuildingType", "PrimaryPropertyType"):
            if col in df.columns:
                masque |= df[col].fillna("").astype(str).str.contains(LOGEMENT)
        return df.loc[~masque].copy()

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
        multifamily_mode: str = "surface",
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


def projeter_en_km(latitude: pd.Series, longitude: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Latitude/Longitude (degrés) -> coordonnées planes (x, y) en km autour du centre-ville.

    x : vers l'est, y : vers le nord. Projection équirectangulaire locale : à l'échelle de
    Seattle (une vingtaine de km), l'erreur de distance est négligeable. Un degré de longitude
    est plus court qu'un degré de latitude (cos 47,6° ≈ 0,67) : sans cette correction la carte
    serait étirée d'ouest en est.
    """
    x = np.radians(longitude - CENTRE_LONGITUDE) * np.cos(np.radians(CENTRE_LATITUDE)) * RAYON_TERRE_KM
    y = np.radians(latitude - CENTRE_LATITUDE) * RAYON_TERRE_KM
    return x, y


def ajouter_features(df: pd.DataFrame, annee_reference: int = 2016) -> pd.DataFrame:
    """Crée les variables dérivées avant suppression des colonnes brutes."""
    out = df.copy()

    if "YearBuilt" in out.columns:
        out["building_age"] = annee_reference - out["YearBuilt"]

    # Localisation : la carte (x_km, y_km) remplace Neighborhood, CouncilDistrictCode, Latitude, Longitude
    if {"Latitude", "Longitude"}.issubset(out.columns):
        out["x_km"], out["y_km"] = projeter_en_km(out["Latitude"], out["Longitude"])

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