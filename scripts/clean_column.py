"""Sélection des colonnes (liste unique du projet)."""

import pandas as pd

COLS_TO_DROP_DEFAULT = [
    # Identifiants, constantes, quasi-vides et métadonnées de conformité
    "OSEBuildingID",
    "DataYear",
    "PropertyName",
    "Address",
    "City",
    "State",
    "ZipCode",
    "TaxParcelIdentificationNumber",
    "DefaultData",
    "Comments",
    "ComplianceStatus",
    "Outlier",
    "YearsENERGYSTARCertified",
    "CouncilDistrictCode",
    "Latitude",
    "Longitude",
    "Neighborhood",
    # Fuite de données ou variables directement liées à la consommation / aux émissions
    # (les deux cibles, SiteEnergyUse(kBtu) et TotalGHGEmissions, sont gardées ici ; chacune
    #  est écartée des variables explicatives dans modelisation.preparer_X_y)
    "SiteEnergyUseWN(kBtu)",
    "SiteEUI(kBtu/sf)",
    "SiteEUIWN(kBtu/sf)",
    "SourceEUI(kBtu/sf)",
    "SourceEUIWN(kBtu/sf)",
    "SteamUse(kBtu)",
    "Electricity(kWh)",
    "Electricity(kBtu)",
    "NaturalGas(therms)",
    "NaturalGas(kBtu)",
    "GHGEmissionsIntensity",
    # Détails multi-usages bruts (résumés par num_use_types / is_multi_use)
    "ListOfAllPropertyUseTypes",
    "SecondLargestPropertyUseType",
    "SecondLargestPropertyUseTypeGFA",
    "ThirdLargestPropertyUseType",
    "ThirdLargestPropertyUseTypeGFA",
    # Variables brutes remplacées ou colinéaires
    "YearBuilt",
    "PropertyGFABuilding(s)",
    "LargestPropertyUseTypeGFA",
]


def nettoyer_colonnes(
        df: pd.DataFrame,
        cols_to_drop: list[str] | None = None,
        keep_cols: list[str] | None = None,
        verbose: bool = True,
) -> pd.DataFrame:
    """Supprime les colonnes non désirées ou conserve une liste explicite."""
    if keep_cols is not None:
        out = df[[c for c in keep_cols if c in df.columns]].copy()
    else:
        a_supprimer = COLS_TO_DROP_DEFAULT if cols_to_drop is None else cols_to_drop
        out = df.drop(columns=[c for c in a_supprimer if c in df.columns])

    if verbose:
        print(f"Colonnes conservées : {out.shape[1]}")
    return out
