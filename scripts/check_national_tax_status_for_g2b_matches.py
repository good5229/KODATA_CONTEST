from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.collect_g2b_business_registration_candidates import (
    BRN_HASH_SALT,
    clean_param_value,
    fetch_endpoint_rows,
    load_dotenv,
    normalize_name,
    normalize_text,
    parse_fixed_query_params,
    service_key_candidates,
    split_candidates,
)


HARMONIZED_PATH = Path("data/processed/private_firm_full_industry_harmonized.csv")
ENDPOINT_CONFIG_PATH = Path("config/g2b_business_registration_endpoints.csv")
STATUS_SUMMARY_PATH = Path("reports/national_tax_g2b_name_only_status_summary.json")
STATUS_MD_PATH = Path("reports/national_tax_g2b_name_only_status_summary.md")
STATUS_RESULTS_PATH = Path("reports/national_tax_g2b_name_only_status_results.csv")
STATUS_MATCH_SAMPLE_PATH = Path("reports/national_tax_g2b_name_only_match_sample.csv")

NTS_STATUS_URL = "https://api.odcloud.kr/api/nts-businessman/v1/status"
DEFAULT_BATCH_SIZE = 100


def hash_brn(normalized_brn: str) -> str:
    return hashlib.sha256(f"{BRN_HASH_SALT}:{normalized_brn}".encode("utf-8")).hexdigest()


def normalize_brn(value: object) -> str:
    if pd.isna(value):
        return ""
    digits = re.sub(r"\D+", "", str(value))
    return digits if len(digits) == 10 else ""


def first_present(row: dict[str, Any], candidates: list[str]) -> Any:
    lowered = {str(key).lower(): key for key in row}
    for candidate in candidates:
        if candidate in row and row[candidate] not in (None, ""):
            return row[candidate]
        key = lowered.get(candidate.lower())
        if key is not None and row[key] not in (None, ""):
            return row[key]
    return ""


def data_go_kr_keys() -> list[tuple[str, str]]:
    return [
        (name, key)
        for name, key in service_key_candidates()
        if name.startswith("DATA_GO_KR") and key.strip()
    ]


def collect_raw_g2b_rows(endpoint_ids: list[str], max_pages: int) -> pd.DataFrame:
    config = pd.read_csv(ENDPOINT_CONFIG_PATH, dtype=str).fillna("")
    endpoints = config.loc[config["endpoint_id"].isin(endpoint_ids)].copy()
    if endpoints.empty:
        raise ValueError(f"No endpoints found: {endpoint_ids}")

    keys = data_go_kr_keys()
    if not keys:
        raise RuntimeError("No DATA_GO_KR service key found in .env")

    all_rows: list[dict[str, Any]] = []
    collection_stats = []
    for _, endpoint in endpoints.iterrows():
        raw_rows: list[dict[str, Any]] = []
        last_status: dict[str, Any] | None = None
        for key_name, key in keys:
            try:
                rows, status = fetch_endpoint_rows(endpoint, key, key_name, 1, max_pages)
                raw_rows = rows
                last_status = status
                if rows:
                    break
            except Exception as exc:
                last_status = {"status": "failed", "key_name": key_name, "error": f"{type(exc).__name__}: {exc}"}
        brn_fields = split_candidates(endpoint.get("brn_field_candidates"))
        name_fields = split_candidates(endpoint.get("name_field_candidates"))
        region_fields = split_candidates(endpoint.get("region_field_candidates"))
        address_fields = split_candidates(endpoint.get("address_field_candidates"))
        product_fields = split_candidates(endpoint.get("product_field_candidates"))
        record_date_fields = split_candidates(endpoint.get("record_date_field_candidates"))
        for row in raw_rows:
            brn = normalize_brn(first_present(row, brn_fields))
            name = str(first_present(row, name_fields)).strip()
            name_key = normalize_name(name)
            if not brn or not name_key:
                continue
            all_rows.append(
                {
                    "endpoint_id": endpoint["endpoint_id"],
                    "source_id": endpoint["source_id"],
                    "business_name": name,
                    "business_name_key": name_key,
                    "business_registration_number_raw": brn,
                    "business_registration_number_hash": hash_brn(brn),
                    "region_key": normalize_text(first_present(row, region_fields)),
                    "address_key": normalize_text(first_present(row, address_fields)),
                    "product_or_category_key": normalize_text(first_present(row, product_fields)),
                    "source_record_date": str(first_present(row, record_date_fields)).strip(),
                }
            )
        collection_stats.append(
            {
                "endpoint_id": endpoint["endpoint_id"],
                "raw_rows": len(raw_rows),
                "usable_rows": len([row for row in all_rows if row["endpoint_id"] == endpoint["endpoint_id"]]),
                "status": last_status,
            }
        )
    frame = pd.DataFrame(all_rows)
    frame.attrs["collection_stats"] = collection_stats
    return frame


def build_unambiguous_raw_map(candidates: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        candidates.groupby("business_name_key", dropna=False)
        .agg(
            g2b_rows=("business_name_key", "size"),
            brn_count=("business_registration_number_raw", "nunique"),
            business_registration_number_raw=("business_registration_number_raw", "first"),
            business_registration_number_hash=("business_registration_number_hash", "first"),
            g2b_region_key=("region_key", lambda values: "|".join(sorted({v for v in values if v})[:5])),
            g2b_address_key=("address_key", lambda values: "|".join(sorted({v for v in values if v})[:5])),
            g2b_product_or_category_key=("product_or_category_key", lambda values: "|".join(sorted({v for v in values if v})[:5])),
            example_g2b_name=("business_name", "first"),
        )
        .reset_index()
    )
    return grouped.loc[grouped["business_name_key"].ne("") & grouped["brn_count"].eq(1)].copy()


def select_name_only_manufacturing_matches(g2b_map: pd.DataFrame) -> pd.DataFrame:
    manufacturing = pd.read_csv(HARMONIZED_PATH, low_memory=False)
    manufacturing = manufacturing.loc[manufacturing["ksic10_section_code"].astype("string").eq("C")].copy()
    manufacturing["business_name_key"] = manufacturing["business_name"].map(normalize_name)
    matched = manufacturing.merge(g2b_map, on="business_name_key", how="inner")
    return matched


def call_national_tax_status(brns: list[str], service_key: str) -> list[dict[str, Any]]:
    params = {"serviceKey": service_key}
    query = "&".join(
        f"{key}={value if key == 'serviceKey' and '%' in value else urllib.parse.quote_plus(str(value))}"
        for key, value in params.items()
    )
    request = urllib.request.Request(
        f"{NTS_STATUS_URL}?{query}",
        data=json.dumps({"b_no": brns}, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload.get("data", [])


def query_statuses(brns: list[str], batch_size: int) -> list[dict[str, Any]]:
    keys = data_go_kr_keys()
    if not keys:
        raise RuntimeError("No DATA_GO_KR service key found in .env")
    last_error: Exception | None = None
    for key_name, service_key in keys:
        results: list[dict[str, Any]] = []
        try:
            for start in range(0, len(brns), batch_size):
                results.extend(call_national_tax_status(brns[start:start + batch_size], service_key))
            return results
        except Exception as exc:
            last_error = exc
            continue
    raise RuntimeError(f"All DATA_GO_KR keys failed for NTS status API: {last_error}")


def write_reports(
    candidates: pd.DataFrame,
    matches: pd.DataFrame,
    statuses: list[dict[str, Any]],
    max_pages: int,
) -> dict[str, Any]:
    status_frame = pd.DataFrame(statuses)
    if status_frame.empty:
        status_frame = pd.DataFrame(columns=["b_no", "b_stt", "b_stt_cd", "tax_type", "tax_type_cd", "end_dt"])
    status_frame["business_registration_number_hash"] = status_frame["b_no"].map(lambda value: hash_brn(normalize_brn(value)))
    safe_status = status_frame.drop(columns=["b_no"], errors="ignore").copy()
    safe_status.to_csv(STATUS_RESULTS_PATH, index=False, encoding="utf-8-sig")

    safe_matches = matches[
        [
            "source_dataset",
            "business_name",
            "road_address",
            "ksic10_full_code",
            "ksic10_subclass_name",
            "business_registration_number_hash",
            "example_g2b_name",
        ]
    ].drop_duplicates().head(500)
    safe_matches.to_csv(STATUS_MATCH_SAMPLE_PATH, index=False, encoding="utf-8-sig")

    status_counts = safe_status["b_stt"].fillna("UNKNOWN").replace("", "UNKNOWN").value_counts().to_dict()
    tax_type_counts = safe_status["tax_type"].fillna("UNKNOWN").replace("", "UNKNOWN").value_counts().head(20).to_dict()
    summary = {
        "safety": {
            "raw_business_registration_numbers_written": False,
            "hashed_outputs_only": True,
        },
        "g2b_collection": {
            "max_pages_per_endpoint": max_pages,
            "candidate_rows": int(len(candidates)),
            "unique_candidate_brn_hashes": int(candidates["business_registration_number_hash"].nunique()) if len(candidates) else 0,
            "collection_stats": candidates.attrs.get("collection_stats", []),
        },
        "manufacturing_name_only_matches": {
            "matched_rows": int(len(matches)),
            "unique_business_name_keys": int(matches["business_name_key"].nunique()) if len(matches) else 0,
            "unique_brn_hashes": int(matches["business_registration_number_hash"].nunique()) if len(matches) else 0,
        },
        "national_tax_status": {
            "queried_unique_brns": int(status_frame["business_registration_number_hash"].nunique()) if len(status_frame) else 0,
            "status_counts": status_counts,
            "tax_type_counts": tax_type_counts,
        },
        "outputs": {
            "status_results": str(STATUS_RESULTS_PATH),
            "match_sample": str(STATUS_MATCH_SAMPLE_PATH),
        },
    }
    STATUS_SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# National Tax Status for G2B Name-only Manufacturing Matches",
        "",
        "## Safety",
        "- raw BRNs written: false",
        "- hashed outputs only: true",
        "",
        "## G2B Candidates",
        f"- candidate rows: {summary['g2b_collection']['candidate_rows']}",
        f"- unique candidate BRN hashes: {summary['g2b_collection']['unique_candidate_brn_hashes']}",
        "",
        "## Manufacturing Name-only Matches",
        f"- matched rows: {summary['manufacturing_name_only_matches']['matched_rows']}",
        f"- unique business-name keys: {summary['manufacturing_name_only_matches']['unique_business_name_keys']}",
        f"- unique BRN hashes: {summary['manufacturing_name_only_matches']['unique_brn_hashes']}",
        "",
        "## National Tax Status",
        f"- queried unique BRNs: {summary['national_tax_status']['queried_unique_brns']}",
    ]
    for name, count in status_counts.items():
        lines.append(f"- {name}: {count}")
    lines.extend([
        "",
        "## Output Files",
        f"- status results: {STATUS_RESULTS_PATH}",
        f"- match sample: {STATUS_MATCH_SAMPLE_PATH}",
    ])
    STATUS_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Check National Tax status for G2B name-only manufacturing BRN matches.")
    parser.add_argument(
        "--endpoint-id",
        action="append",
        dest="endpoint_ids",
        default=None,
        help="G2B endpoint id to rebuild raw BRNs from; can be repeated.",
    )
    parser.add_argument("--max-pages", type=int, default=91)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    load_dotenv()
    endpoint_ids = args.endpoint_ids or ["g2b_open_std_contract", "g2b_open_std_successful_bid"]
    candidates = collect_raw_g2b_rows(
        endpoint_ids,
        max_pages=args.max_pages,
    )
    g2b_map = build_unambiguous_raw_map(candidates)
    matches = select_name_only_manufacturing_matches(g2b_map)
    brns = sorted(matches["business_registration_number_raw"].dropna().unique().tolist())
    statuses = query_statuses(brns, args.batch_size) if brns else []
    summary = write_reports(candidates, matches, statuses, args.max_pages)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
