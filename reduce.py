from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

KEEP_COLUMNS: tuple[str, ...] = (
    "OSEBuildingID",
    "DataYear",
    "BuildingType",
    "PrimaryPropertyType",
    "PropertyName",
    "Address",
    "City",
    "State",
    "ZipCode",
    "TaxParcelIdentificationNumber",
    "CouncilDistrictCode",
    "Neighborhood",
    "Latitude",
    "Longitude",
    "YearBuilt",
    "NumberofBuildings",
    "NumberofFloors",
    "PropertyGFATotal",
    "PropertyGFAParking",
    "PropertyGFABuilding(s)",
    "ListOfAllPropertyUseTypes",
    "LargestPropertyUseType",
    "LargestPropertyUseTypeGFA",
    "SecondLargestPropertyUseType",
    "SecondLargestPropertyUseTypeGFA",
    "ThirdLargestPropertyUseType",
    "ThirdLargestPropertyUseTypeGFA",
    "YearsENERGYSTARCertified",
    "ENERGYSTARScore",
    "SiteEUI(kBtu/sf)",
    "SiteEUIWN(kBtu/sf)",
    "SourceEUI(kBtu/sf)",
    "SourceEUIWN(kBtu/sf)",
    "SiteEnergyUse(kBtu)",
    "SiteEnergyUseWN(kBtu)",
    "SteamUse(kBtu)",
    "Electricity(kWh)",
    "Electricity(kBtu)",
    "NaturalGas(therms)",
    "NaturalGas(kBtu)",
    "DefaultData",
    "Comments",
    "ComplianceStatus",
    "Outlier",
    "TotalGHGEmissions",
    "GHGEmissionsIntensity",
)

NUMERIC_COLUMNS: frozenset[str] = frozenset({
    "OSEBuildingID",
    "DataYear",
    "CouncilDistrictCode",
    "Latitude",
    "Longitude",
    "YearBuilt",
    "NumberofBuildings",
    "NumberofFloors",
    "PropertyGFATotal",
    "PropertyGFAParking",
    "PropertyGFABuilding(s)",
    "LargestPropertyUseTypeGFA",
    "SecondLargestPropertyUseTypeGFA",
    "ThirdLargestPropertyUseTypeGFA",
    "ENERGYSTARScore",
    "SiteEUI(kBtu/sf)",
    "SiteEUIWN(kBtu/sf)",
    "SourceEUI(kBtu/sf)",
    "SourceEUIWN(kBtu/sf)",
    "SiteEnergyUse(kBtu)",
    "SiteEnergyUseWN(kBtu)",
    "SteamUse(kBtu)",
    "Electricity(kWh)",
    "Electricity(kBtu)",
    "NaturalGas(therms)",
    "NaturalGas(kBtu)",
    "TotalGHGEmissions",
    "GHGEmissionsIntensity",
})

COLUMN_RENAMES: dict[str, str] = {
    "PropertyGFABuildings": "PropertyGFABuilding(s)",
    "EPAPropertyType": "PrimaryPropertyType",
}

USE_COLUMNS: tuple[str, ...] = (
    "LargestPropertyUseType",
    "SecondLargestPropertyUseType",
    "ThirdLargestPropertyUseType",
)

NULL_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "nan", "null", "none"})


def clean_numeric_string(value: str | None) -> str:
    """Nettoie les séparateurs de milliers et espaces d'une valeur numérique CSV."""
    if value is None:
        return ""
    cleaned = value.replace(",", "").replace("\u00a0", "").replace(" ", "").strip()
    if cleaned.lower() in NULL_TOKENS:
        return ""
    try:
        float(cleaned)
    except ValueError:
        return ""
    return cleaned


def build_property_use_list(row: dict[str, str]) -> str:
    """Agrège, déduplique et trie les 3 principaux usages déclarés."""
    uses = {
        row[col].strip()
        for col in USE_COLUMNS
        if row.get(col) and row[col].strip()
    }
    return ", ".join(sorted(uses))


def normalize_row(row: dict[str, str], *, align_schema: bool = True) -> dict[str, str]:
    """Normalise une ligne selon le schéma cible et nettoie les colonnes numériques."""
    normalized = dict(row)

    if align_schema:
        for src_col, dst_col in COLUMN_RENAMES.items():
            if src_col in normalized and not normalized.get(dst_col):
                normalized[dst_col] = normalized[src_col]

        if not normalized.get("ListOfAllPropertyUseTypes"):
            normalized["ListOfAllPropertyUseTypes"] = build_property_use_list(normalized)

        if not normalized.get("DefaultData") and "ComplianceIssue" in normalized:
            issue = (normalized.get("ComplianceIssue") or "").strip()
            if issue:
                normalized["DefaultData"] = "True" if issue == "Default Data" else "False"

    for col in NUMERIC_COLUMNS:
        if col in normalized:
            normalized[col] = clean_numeric_string(normalized[col])

    return normalized


def is_malformed_row(row: dict[str, list[str] | str | None]) -> bool:
    """Détecte les lignes contenant un excès de colonnes (ex. ligne de virgules)."""
    return None in row and bool(row[None])


def reduce_csv(
        input_path: Path,
        output_path: Path,
        keep_columns: Iterable[str] = KEEP_COLUMNS,
        *,
        align_schema: bool = True,
) -> tuple[int, int]:
    """Filtre les colonnes d'un CSV en streaming et retourne (lignes_écrites, lignes_ignorées)."""
    target_cols = list(keep_columns)
    written_rows = 0
    skipped_rows = 0

    with input_path.open("r", newline="", encoding="utf-8-sig") as src_file:
        reader = csv.DictReader(src_file)
        fieldnames = reader.fieldnames or []

        effective_fields = set(fieldnames) | set(COLUMN_RENAMES.values())
        if align_schema:
            effective_fields.update({"ListOfAllPropertyUseTypes", "DefaultData"})

        missing = [col for col in target_cols if col not in effective_fields]
        if missing:
            print("Colonnes absentes du fichier source :", missing)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as dst_file:
            writer = csv.writer(dst_file)
            writer.writerow(target_cols)

            for raw_row in reader:
                if is_malformed_row(raw_row):
                    skipped_rows += 1
                    continue

                row = normalize_row(raw_row, align_schema=align_schema)
                writer.writerow([row.get(col, "") for col in target_cols])
                written_rows += 1

    return written_rows, skipped_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Réduit un CSV de benchmarking énergétique aux colonnes cibles."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("data/Building_Energy_Benchmarking_Data,_2015-Present_20261207.csv"),
        help="Chemin du fichier CSV source.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/seattle_2015_present_reduit.csv"),
        help="Chemin du fichier CSV de sortie.",
    )
    parser.add_argument(
        "--no-align",
        action="store_true",
        help="Désactive le renommage et la reconstruction des colonnes manquantes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    written, skipped = reduce_csv(
        args.input,
        args.output,
        KEEP_COLUMNS,
        align_schema=not args.no_align,
    )
    print(f"OK -> {args.output} ({written} lignes écrites, {skipped} lignes ignorées)")


if __name__ == "__main__":
    main()