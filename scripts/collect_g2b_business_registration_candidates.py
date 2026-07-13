from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
import urllib.error
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd


ENDPOINT_CONFIG_PATH = Path("config/g2b_business_registration_endpoints.csv")
OUTPUT_PATH = Path("reports/g2b_business_registration_candidates_hashed.csv")
SUMMARY_PATH = Path("reports/g2b_business_registration_collection_summary.json")

BRN_HASH_SALT = "KODATA_CONTEST_BRN_V1"
DEFAULT_PAGE_SIZE = 100


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def service_key_candidates() -> list[tuple[str, str]]:
    keys = [
        ("G2B_SERVICE_KEY_DECODED", os.getenv("G2B_SERVICE_KEY_DECODED", "")),
        ("DATA_GO_KR_SERVICE_KEY_DECODED", os.getenv("DATA_GO_KR_SERVICE_KEY_DECODED", "")),
        ("G2B_SERVICE_KEY_NORMAL", os.getenv("G2B_SERVICE_KEY_NORMAL", "")),
        ("DATA_GO_KR_SERVICE_KEY_NORMAL", os.getenv("DATA_GO_KR_SERVICE_KEY_NORMAL", "")),
        ("G2B_SERVICE_KEY", os.getenv("G2B_SERVICE_KEY", "")),
        ("DATA_GO_KR_SERVICE_KEY", os.getenv("DATA_GO_KR_SERVICE_KEY", "")),
        ("G2B_SERVICE_KEY_ENCODED", os.getenv("G2B_SERVICE_KEY_ENCODED", "")),
        ("DATA_GO_KR_SERVICE_KEY_ENCODED", os.getenv("DATA_GO_KR_SERVICE_KEY_ENCODED", "")),
    ]
    out: list[tuple[str, str]] = []
    for name, value in keys:
        clean = value.strip()
        if clean:
            out.append((name, clean))
    return out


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


def normalize_brn(value: object) -> str:
    if pd.isna(value):
        return ""
    digits = re.sub(r"\D+", "", str(value))
    if len(digits) != 10:
        return ""
    return digits


def hash_brn(normalized_brn: str) -> str:
    return hashlib.sha256(f"{BRN_HASH_SALT}:{normalized_brn}".encode("utf-8")).hexdigest()


def split_candidates(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split("|") if item.strip()]


def parse_fixed_query_params(value: object) -> dict[str, str]:
    if pd.isna(value) or not str(value).strip():
        return {}
    params: dict[str, str] = {}
    for part in str(value).split("&"):
        if "=" not in part:
            continue
        key, val = part.split("=", 1)
        key = key.strip()
        if key:
            params[key] = val.strip()
    return params


def clean_param_value(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0", text):
        return text[:-2]
    return text


def first_present(row: dict[str, Any], candidates: list[str]) -> Any:
    lowered = {str(key).lower(): key for key in row}
    for candidate in candidates:
        if candidate in row and row[candidate] not in (None, ""):
            return row[candidate]
        key = lowered.get(candidate.lower())
        if key is not None and row[key] not in (None, ""):
            return row[key]
    return ""


def parse_json_or_xml(payload: bytes) -> tuple[list[dict[str, Any]], int | None]:
    text = payload.decode("utf-8", errors="replace").strip()
    if not text:
        return [], None
    if text.startswith("{") or text.startswith("["):
        obj = json.loads(text)
        if isinstance(obj, list):
            return [item for item in obj if isinstance(item, dict)], None
        body = obj.get("response", {}).get("body", obj.get("body", obj))
        items = body.get("items", [])
        if isinstance(items, dict):
            items = items.get("item", [])
        if isinstance(items, dict):
            items = [items]
        total = body.get("totalCount") or body.get("total_count")
        return [item for item in items if isinstance(item, dict)], int(total) if total is not None else None

    root = ET.fromstring(text)
    items = []
    for item in root.findall(".//item"):
        items.append({child.tag: child.text or "" for child in list(item)})
    total_text = root.findtext(".//totalCount")
    return items, int(total_text) if total_text and total_text.isdigit() else None


def build_url(base_url: str, params: dict[str, Any], service_key_is_encoded: bool) -> str:
    encoded_params = []
    for key, value in params.items():
        if key == "serviceKey":
            service_key = str(value) if service_key_is_encoded else urllib.parse.quote_plus(str(value))
            encoded_params.append(f"{key}={service_key}")
        else:
            encoded_params.append(f"{urllib.parse.quote_plus(str(key))}={urllib.parse.quote_plus(str(value))}")
    return base_url + ("&" if "?" in base_url else "?") + "&".join(encoded_params)


def fetch_endpoint_rows(
    endpoint: pd.Series,
    service_key: str,
    key_name: str,
    start_page: int,
    max_pages: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_url = str(endpoint.get("base_url") or "").strip()
    if not base_url:
        return [], {"status": "skipped", "reason": "missing_base_url"}

    rows: list[dict[str, Any]] = []
    total_count: int | None = None
    end_page = start_page + max_pages
    for page_no in range(start_page, end_page):
        params = {
            "serviceKey": service_key,
            "pageNo": page_no,
            "numOfRows": DEFAULT_PAGE_SIZE,
            "type": "json",
        }
        params.update(parse_fixed_query_params(endpoint.get("fixed_query_params")))
        start_param = str(endpoint.get("date_param_start") or "").strip()
        end_param = str(endpoint.get("date_param_end") or "").strip()
        if start_param:
            params[start_param] = clean_param_value(endpoint.get("default_start_date"))
        if end_param:
            params[end_param] = clean_param_value(endpoint.get("default_end_date"))
        url = build_url(base_url, params, service_key_is_encoded=key_name.endswith("_ENCODED") or "%" in service_key)
        with urllib.request.urlopen(url, timeout=30) as response:
            page_rows, total_count = parse_json_or_xml(response.read())
        if not page_rows:
            break
        rows.extend(page_rows)
        if total_count is not None and len(rows) >= total_count:
            break
    return rows, {
        "status": "collected",
        "key_name": key_name,
        "start_page": start_page,
        "max_pages": max_pages,
        "rows": len(rows),
        "total_count": total_count,
    }


def fetch_with_available_keys(
    endpoint: pd.Series,
    keys: list[tuple[str, str]],
    start_page: int,
    max_pages: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    errors = []
    empty_status: dict[str, Any] | None = None
    for key_name, service_key in keys:
        try:
            rows, status = fetch_endpoint_rows(endpoint, service_key, key_name, start_page, max_pages)
            if rows:
                return rows, status
            if status.get("status") == "collected":
                empty_status = status
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            errors.append({"key_name": key_name, "error": f"HTTPError {exc.code}: {body}"})
        except Exception as exc:
            errors.append({"key_name": key_name, "error": f"{type(exc).__name__}: {exc}"})
    if empty_status is not None:
        empty_status = dict(empty_status)
        empty_status["tried_all_keys"] = True
        empty_status["errors"] = errors
        return [], empty_status
    return [], {"status": "failed", "reason": "all_service_keys_failed", "errors": errors}


def read_sample_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def transform_rows(endpoint: pd.Series, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    brn_fields = split_candidates(endpoint.get("brn_field_candidates"))
    name_fields = split_candidates(endpoint.get("name_field_candidates"))
    region_fields = split_candidates(endpoint.get("region_field_candidates"))
    address_fields = split_candidates(endpoint.get("address_field_candidates"))
    product_fields = split_candidates(endpoint.get("product_field_candidates"))
    record_date_fields = split_candidates(endpoint.get("record_date_field_candidates"))

    transformed: list[dict[str, Any]] = []
    stats = {"input_rows": len(rows), "valid_brn_rows": 0, "valid_name_rows": 0, "output_rows": 0}
    for row in rows:
        brn = normalize_brn(first_present(row, brn_fields))
        name = first_present(row, name_fields)
        name_key = normalize_name(name)
        if brn:
            stats["valid_brn_rows"] += 1
        if name_key:
            stats["valid_name_rows"] += 1
        if not brn or not name_key:
            continue
        transformed.append(
            {
                "source_id": endpoint["source_id"],
                "endpoint_id": endpoint["endpoint_id"],
                "business_name": str(name).strip(),
                "business_name_key": name_key,
                "business_registration_number_hash": hash_brn(brn),
                "region_key": normalize_text(first_present(row, region_fields)),
                "address_key": normalize_text(first_present(row, address_fields)),
                "product_or_category_key": normalize_text(first_present(row, product_fields)),
                "source_record_date": str(first_present(row, record_date_fields)).strip(),
                "source_match_quality": endpoint.get("notes", ""),
            }
        )
    stats["output_rows"] = len(transformed)
    return transformed, stats


def enabled_endpoints(config: pd.DataFrame, endpoint_id: str | None) -> pd.DataFrame:
    if endpoint_id:
        return config.loc[config["endpoint_id"] == endpoint_id].copy()
    return config.loc[config["enabled"].astype("string").str.lower().eq("true")].copy()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Collect G2B/Nara BRN candidates as hashed outputs only.")
    parser.add_argument("--endpoint-id", help="Endpoint id from config/g2b_business_registration_endpoints.csv")
    parser.add_argument("--sample-file", type=Path, help="Local CSV sample with raw G2B-like columns for offline validation")
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    config = pd.read_csv(ENDPOINT_CONFIG_PATH)
    endpoints = enabled_endpoints(config, args.endpoint_id)
    if endpoints.empty:
        raise SystemExit("No enabled endpoint found. Set enabled=true in config or pass --endpoint-id.")

    keys = service_key_candidates()
    all_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "raw_business_registration_numbers_written": False,
        "hashed_outputs_only": True,
        "hash_algorithm": "sha256",
        "endpoints": [],
    }

    for _, endpoint in endpoints.iterrows():
        if args.sample_file:
            raw_rows = read_sample_rows(args.sample_file)
            fetch_status = {"status": "sample_file", "rows": len(raw_rows)}
        elif not keys:
            fetch_status = {
                "status": "skipped",
                "reason": "missing_G2B_or_DATA_GO_KR_service_key_in_environment_or_dotenv",
            }
            raw_rows = []
        else:
            raw_rows, fetch_status = fetch_with_available_keys(endpoint, keys, args.start_page, args.max_pages)

        transformed, stats = transform_rows(endpoint, raw_rows)
        all_rows.extend(transformed)
        summary["endpoints"].append(
            {
                "endpoint_id": endpoint["endpoint_id"],
                "source_id": endpoint["source_id"],
                "fetch": fetch_status,
                "transform": stats,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_frame = pd.DataFrame(all_rows)
    if args.append and args.output.exists():
        existing = pd.read_csv(args.output, dtype=str).fillna("")
        output_frame = pd.concat([existing, output_frame], ignore_index=True, sort=False)
        subset = [
            col
            for col in [
                "source_id",
                "endpoint_id",
                "business_name_key",
                "business_registration_number_hash",
                "source_record_date",
            ]
            if col in output_frame.columns
        ]
        output_frame = output_frame.drop_duplicates(subset=subset)
    output_frame.to_csv(args.output, index=False, encoding="utf-8-sig")
    summary["output_path"] = str(args.output)
    summary["new_rows"] = len(all_rows)
    summary["output_rows"] = int(len(output_frame))
    summary["unique_business_name_keys"] = int(output_frame["business_name_key"].nunique()) if len(output_frame) else 0
    summary["unique_brn_hashes"] = int(output_frame["business_registration_number_hash"].nunique()) if len(output_frame) else 0
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if not all_rows:
        sys.exit(2)


if __name__ == "__main__":
    main()
