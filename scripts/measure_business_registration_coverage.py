from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


HARMONIZED_PATH = Path("data/processed/private_firm_full_industry_harmonized.csv")
NAMYANGJU_MAIL_ORDER_PATH = Path("data/raw/public/retail/namyangju_mail_order.bin")
SUMMARY_JSON_PATH = Path("reports/business_registration_coverage_summary.json")
SUMMARY_MD_PATH = Path("reports/business_registration_coverage_summary.md")
MATCH_COVERAGE_PATH = Path("reports/business_registration_name_match_coverage.csv")
HASHED_SAMPLE_PATH = Path("reports/namyangju_mail_order_brn_hashed_sample.csv")

BRN_HASH_SALT = "KODATA_CONTEST_BRN_V1"


@dataclass(frozen=True)
class SegmentSpec:
    segment_id: str
    label: str
    mask: pd.Series


def normalize_name(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^0-9a-z가-힣]", "", text)
    return text


def normalize_region(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"[^0-9a-z가-힣]", "", text)
    return text


def normalize_brn(value: object) -> str:
    if pd.isna(value):
        return ""
    digits = re.sub(r"\D+", "", str(value))
    if len(digits) != 10:
        return ""
    return digits


def hash_brn(normalized_brn: str) -> str:
    return hashlib.sha256(f"{BRN_HASH_SALT}:{normalized_brn}".encode("utf-8")).hexdigest()


def read_namyangju_mail_order(path: Path = NAMYANGJU_MAIL_ORDER_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="cp949", dtype=str, low_memory=False)
    required = {"업체명", "사업자번호"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required Namyangju mail-order columns: {missing}")

    out = pd.DataFrame(
        {
            "source_dataset": "namyangju_mail_order",
            "business_name": df["업체명"],
            "business_name_key": df["업체명"].map(normalize_name),
            "business_registration_number_normalized": df["사업자번호"].map(normalize_brn),
            "product_or_category": df["취급품목"] if "취급품목" in df.columns else pd.NA,
            "report_date": df["신고일자"] if "신고일자" in df.columns else pd.NA,
        }
    )
    valid = out["business_registration_number_normalized"].ne("")
    out = out.loc[valid & out["business_name_key"].ne("")].copy()
    out["business_registration_number_hash"] = out["business_registration_number_normalized"].map(hash_brn)
    return out


def build_unambiguous_name_map(brn_frame: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        brn_frame.groupby("business_name_key", dropna=False)
        .agg(
            source_rows=("business_name_key", "size"),
            brn_hash_count=("business_registration_number_hash", "nunique"),
            business_registration_number_hash=("business_registration_number_hash", "first"),
            example_business_name=("business_name", "first"),
            example_product_or_category=("product_or_category", "first"),
        )
        .reset_index()
    )
    return grouped.loc[
        grouped["business_name_key"].ne("") & grouped["brn_hash_count"].eq(1)
    ].copy()


def add_entity_keys(harmonized: pd.DataFrame) -> pd.DataFrame:
    df = harmonized.copy()
    df["business_name_key"] = df["business_name"].map(normalize_name)
    df["sigungu_key"] = df["address_sigungu"].map(normalize_region)
    df["is_manufacturing"] = df["ksic10_section_code"].astype("string").eq("C")
    df["is_retail"] = df["ksic10_section_code"].astype("string").eq("G")
    df["is_mail_order"] = df["ksic10_full_code"].astype("string").eq("G-47911")
    return df


def segment_specs(df: pd.DataFrame) -> list[SegmentSpec]:
    return [
        SegmentSpec("all", "All harmonized firms", pd.Series(True, index=df.index)),
        SegmentSpec("manufacturing", "Manufacturing firms", df["is_manufacturing"]),
        SegmentSpec("retail", "Retail firms", df["is_retail"]),
        SegmentSpec("mail_order", "Mail-order retail firms", df["is_mail_order"]),
    ]


def coverage_rows(harmonized: pd.DataFrame, unambiguous_name_map: pd.DataFrame) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    matched = harmonized.merge(
        unambiguous_name_map[
            [
                "business_name_key",
                "business_registration_number_hash",
                "source_rows",
                "example_product_or_category",
            ]
        ],
        on="business_name_key",
        how="left",
    )
    matched["name_only_low_confidence_match"] = matched["business_registration_number_hash"].notna()
    matched["name_region_high_precision_match"] = (
        matched["name_only_low_confidence_match"]
        & matched["sigungu_key"].str.contains("남양주", na=False)
    )

    rows: list[dict[str, Any]] = []
    for spec in segment_specs(matched):
        segment = matched.loc[spec.mask.fillna(False)]
        total = int(len(segment))
        low = int(segment["name_only_low_confidence_match"].sum())
        high = int(segment["name_region_high_precision_match"].sum())
        rows.append(
            {
                "segment_id": spec.segment_id,
                "segment_label": spec.label,
                "rows": total,
                "name_only_low_confidence_matches": low,
                "name_only_low_confidence_rate": low / total if total else 0.0,
                "name_region_high_precision_matches": high,
                "name_region_high_precision_rate": high / total if total else 0.0,
            }
        )
    return rows, matched


def write_hashed_sample(brn_frame: pd.DataFrame, path: Path = HASHED_SAMPLE_PATH) -> None:
    safe = brn_frame[
        [
            "source_dataset",
            "business_name_key",
            "business_registration_number_hash",
            "product_or_category",
            "report_date",
        ]
    ].copy()
    safe.to_csv(path, index=False, encoding="utf-8-sig")


def build_summary(harmonized: pd.DataFrame, brn_frame: pd.DataFrame, coverage: list[dict[str, Any]]) -> dict[str, Any]:
    ambiguous_name_count = int(
        brn_frame.groupby("business_name_key")["business_registration_number_hash"].nunique().gt(1).sum()
    )
    product_counts = (
        brn_frame["product_or_category"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .replace("", "UNKNOWN")
        .value_counts()
        .head(20)
        .to_dict()
    )
    return {
        "inputs": {
            "harmonized_path": str(HARMONIZED_PATH),
            "namyangju_mail_order_path": str(NAMYANGJU_MAIL_ORDER_PATH),
        },
        "safety": {
            "raw_business_registration_numbers_written": False,
            "hashed_outputs_only": True,
            "hash_algorithm": "sha256",
            "hash_salt_id": "KODATA_CONTEST_BRN_V1",
        },
        "namyangju_mail_order": {
            "valid_brn_rows": int(len(brn_frame)),
            "unique_business_name_keys": int(brn_frame["business_name_key"].nunique()),
            "unique_brn_hashes": int(brn_frame["business_registration_number_hash"].nunique()),
            "ambiguous_name_keys_excluded_from_matching": ambiguous_name_count,
            "suggested_ksic10_full_code": "G-47911",
            "top_product_or_category": product_counts,
        },
        "harmonized": {
            "rows": int(len(harmonized)),
            "manufacturing_rows": int(harmonized["is_manufacturing"].sum()),
            "retail_rows": int(harmonized["is_retail"].sum()),
            "mail_order_rows": int(harmonized["is_mail_order"].sum()),
        },
        "coverage": coverage,
    }


def write_reports(summary: dict[str, Any], coverage: list[dict[str, Any]]) -> None:
    SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(coverage).to_csv(MATCH_COVERAGE_PATH, index=False, encoding="utf-8-sig")

    lines = [
        "# Business Registration Coverage Summary",
        "",
        "## Safety",
        "- raw BRNs written: false",
        "- hashed outputs only: true",
        "- hash algorithm: sha256",
        "",
        "## Namyangju Mail-order Source",
        f"- valid BRN rows: {summary['namyangju_mail_order']['valid_brn_rows']}",
        f"- unique business-name keys: {summary['namyangju_mail_order']['unique_business_name_keys']}",
        f"- unique BRN hashes: {summary['namyangju_mail_order']['unique_brn_hashes']}",
        f"- ambiguous name keys excluded: {summary['namyangju_mail_order']['ambiguous_name_keys_excluded_from_matching']}",
        f"- suggested KSIC10 full code: {summary['namyangju_mail_order']['suggested_ksic10_full_code']}",
        "",
        "## Existing Harmonized Coverage",
    ]
    for row in coverage:
        lines.append(
            "- "
            f"{row['segment_id']}: rows={row['rows']}, "
            f"name_only_low_confidence={row['name_only_low_confidence_matches']} "
            f"({row['name_only_low_confidence_rate']:.4%}), "
            f"name_region_high_precision={row['name_region_high_precision_matches']} "
            f"({row['name_region_high_precision_rate']:.4%})"
        )
    lines.extend(
        [
            "",
            "## Output Files",
            f"- summary json: {SUMMARY_JSON_PATH}",
            f"- match coverage csv: {MATCH_COVERAGE_PATH}",
            f"- hashed Namyangju sample: {HASHED_SAMPLE_PATH}",
        ]
    )
    SUMMARY_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    harmonized = add_entity_keys(pd.read_csv(HARMONIZED_PATH, low_memory=False))
    brn_frame = read_namyangju_mail_order()
    unambiguous_name_map = build_unambiguous_name_map(brn_frame)
    coverage, _ = coverage_rows(harmonized, unambiguous_name_map)
    write_hashed_sample(brn_frame)
    summary = build_summary(harmonized, brn_frame, coverage)
    write_reports(summary, coverage)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
