from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


HARMONIZED_PATH = Path("data/processed/private_firm_full_industry_harmonized.csv")
G2B_CANDIDATES_PATH = Path("reports/g2b_business_registration_candidates_hashed.csv")
SUMMARY_JSON_PATH = Path("reports/g2b_manufacturing_brn_coverage_summary.json")
SUMMARY_MD_PATH = Path("reports/g2b_manufacturing_brn_coverage_summary.md")
MATCH_COVERAGE_PATH = Path("reports/g2b_manufacturing_brn_match_coverage.csv")
MATCH_SAMPLE_PATH = Path("reports/g2b_manufacturing_brn_match_sample.csv")


def normalize_name(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^0-9a-z가-힣]", "", text)
    return text


def normalize_text(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^0-9a-z가-힣]", "", text)
    return text


def load_manufacturing() -> pd.DataFrame:
    df = pd.read_csv(HARMONIZED_PATH, low_memory=False)
    manufacturing = df.loc[df["ksic10_section_code"].astype("string").eq("C")].copy()
    manufacturing["business_name_key"] = manufacturing["business_name"].map(normalize_name)
    manufacturing["region_key"] = (
        manufacturing["address_sido"].fillna("").astype(str)
        + manufacturing["address_sigungu"].fillna("").astype(str)
    ).map(normalize_text)
    manufacturing["address_key"] = manufacturing["road_address"].map(normalize_text)
    manufacturing["product_or_category_key"] = (
        manufacturing["ksic10_subclass_name"]
        .fillna(manufacturing["ksic10_class_name"])
        .fillna(manufacturing["ksic10_division_name"])
        .map(normalize_text)
    )
    return manufacturing


def load_g2b_candidates() -> pd.DataFrame:
    if not G2B_CANDIDATES_PATH.exists():
        raise FileNotFoundError(
            f"Missing {G2B_CANDIDATES_PATH}. Run scripts/collect_g2b_business_registration_candidates.py first."
        )
    candidates = pd.read_csv(G2B_CANDIDATES_PATH, dtype=str).fillna("")
    required = {"business_name_key", "business_registration_number_hash"}
    missing = sorted(required - set(candidates.columns))
    if missing:
        raise ValueError(f"Missing G2B candidate columns: {missing}")
    return candidates.loc[
        candidates["business_name_key"].ne("")
        & candidates["business_registration_number_hash"].ne("")
    ].copy()


def unambiguous_g2b_map(candidates: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        candidates.groupby("business_name_key", dropna=False)
        .agg(
            g2b_rows=("business_name_key", "size"),
            g2b_source_count=("source_id", "nunique"),
            brn_hash_count=("business_registration_number_hash", "nunique"),
            business_registration_number_hash=("business_registration_number_hash", "first"),
            g2b_region_key=("region_key", lambda values: "|".join(sorted({v for v in values if v})[:5])),
            g2b_address_key=("address_key", lambda values: "|".join(sorted({v for v in values if v})[:5])),
            g2b_product_or_category_key=("product_or_category_key", lambda values: "|".join(sorted({v for v in values if v})[:5])),
            example_g2b_name=("business_name", "first"),
        )
        .reset_index()
    )
    return grouped.loc[grouped["business_name_key"].ne("") & grouped["brn_hash_count"].eq(1)].copy()


def contains_any_token(left: str, right: str) -> bool:
    if not left or not right:
        return False
    right_values = [item for item in right.split("|") if item]
    return any(item in left or left in item for item in right_values)


def match_manufacturing(manufacturing: pd.DataFrame, g2b_map: pd.DataFrame) -> pd.DataFrame:
    matched = manufacturing.merge(g2b_map, on="business_name_key", how="left")
    matched["g2b_name_only_match"] = matched["business_registration_number_hash"].notna()
    matched["g2b_name_region_match"] = [
        bool(name_match and contains_any_token(region, g2b_region))
        for name_match, region, g2b_region in zip(
            matched["g2b_name_only_match"],
            matched["region_key"].fillna(""),
            matched["g2b_region_key"].fillna(""),
        )
    ]
    matched["g2b_name_address_match"] = [
        bool(name_match and contains_any_token(address, g2b_address))
        for name_match, address, g2b_address in zip(
            matched["g2b_name_only_match"],
            matched["address_key"].fillna(""),
            matched["g2b_address_key"].fillna(""),
        )
    ]
    matched["g2b_name_product_match"] = [
        bool(name_match and contains_any_token(product, g2b_product))
        for name_match, product, g2b_product in zip(
            matched["g2b_name_only_match"],
            matched["product_or_category_key"].fillna(""),
            matched["g2b_product_or_category_key"].fillna(""),
        )
    ]
    matched["g2b_high_confidence_match"] = (
        matched["g2b_name_address_match"]
        | matched["g2b_name_region_match"]
        | matched["g2b_name_product_match"]
    )
    return matched


def coverage_by_source(matched: pd.DataFrame) -> list[dict[str, Any]]:
    rows = []
    for source_dataset, segment in matched.groupby("source_dataset", dropna=False):
        total = int(len(segment))
        name_only = int(segment["g2b_name_only_match"].sum())
        high = int(segment["g2b_high_confidence_match"].sum())
        rows.append(
            {
                "source_dataset": source_dataset,
                "rows": total,
                "g2b_name_only_matches": name_only,
                "g2b_name_only_rate": name_only / total if total else 0.0,
                "g2b_high_confidence_matches": high,
                "g2b_high_confidence_rate": high / total if total else 0.0,
            }
        )
    return sorted(rows, key=lambda item: item["rows"], reverse=True)


def write_reports(matched: pd.DataFrame, candidates: pd.DataFrame, g2b_map: pd.DataFrame) -> dict[str, Any]:
    total = int(len(matched))
    name_only = int(matched["g2b_name_only_match"].sum())
    high = int(matched["g2b_high_confidence_match"].sum())
    by_source = coverage_by_source(matched)
    summary = {
        "inputs": {
            "harmonized_path": str(HARMONIZED_PATH),
            "g2b_candidates_path": str(G2B_CANDIDATES_PATH),
        },
        "safety": {
            "raw_business_registration_numbers_written": False,
            "hashed_outputs_only": True,
        },
        "g2b_candidates": {
            "rows": int(len(candidates)),
            "unique_business_name_keys": int(candidates["business_name_key"].nunique()),
            "unique_brn_hashes": int(candidates["business_registration_number_hash"].nunique()),
            "unambiguous_name_keys": int(len(g2b_map)),
            "ambiguous_name_keys_excluded": int(
                candidates.groupby("business_name_key")["business_registration_number_hash"].nunique().gt(1).sum()
            ),
        },
        "manufacturing_coverage": {
            "rows": total,
            "g2b_name_only_matches": name_only,
            "g2b_name_only_rate": name_only / total if total else 0.0,
            "g2b_high_confidence_matches": high,
            "g2b_high_confidence_rate": high / total if total else 0.0,
            "by_source_dataset": by_source,
        },
    }

    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(by_source).to_csv(MATCH_COVERAGE_PATH, index=False, encoding="utf-8-sig")

    safe_sample_cols = [
        "source_dataset",
        "business_name",
        "road_address",
        "ksic10_full_code",
        "ksic10_subclass_name",
        "business_registration_number_hash",
        "g2b_name_only_match",
        "g2b_high_confidence_match",
    ]
    matched.loc[matched["g2b_name_only_match"], safe_sample_cols].head(500).to_csv(
        MATCH_SAMPLE_PATH, index=False, encoding="utf-8-sig"
    )

    lines = [
        "# G2B Manufacturing BRN Coverage Summary",
        "",
        "## Safety",
        "- raw BRNs written: false",
        "- hashed outputs only: true",
        "",
        "## G2B Candidates",
        f"- rows: {summary['g2b_candidates']['rows']}",
        f"- unique business-name keys: {summary['g2b_candidates']['unique_business_name_keys']}",
        f"- unique BRN hashes: {summary['g2b_candidates']['unique_brn_hashes']}",
        f"- unambiguous name keys: {summary['g2b_candidates']['unambiguous_name_keys']}",
        f"- ambiguous name keys excluded: {summary['g2b_candidates']['ambiguous_name_keys_excluded']}",
        "",
        "## Manufacturing Coverage",
        f"- rows: {total}",
        f"- G2B name-only matches: {name_only} ({summary['manufacturing_coverage']['g2b_name_only_rate']:.4%})",
        f"- G2B high-confidence matches: {high} ({summary['manufacturing_coverage']['g2b_high_confidence_rate']:.4%})",
        "",
        "## Output Files",
        f"- summary json: {SUMMARY_JSON_PATH}",
        f"- source coverage csv: {MATCH_COVERAGE_PATH}",
        f"- safe match sample: {MATCH_SAMPLE_PATH}",
    ]
    SUMMARY_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    manufacturing = load_manufacturing()
    candidates = load_g2b_candidates()
    g2b_map = unambiguous_g2b_map(candidates)
    matched = match_manufacturing(manufacturing, g2b_map)
    summary = write_reports(matched, candidates, g2b_map)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
