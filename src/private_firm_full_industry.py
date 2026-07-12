from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.ksic10 import classify_ksic10
from src.private_firm_mvp_v2 import _extract_region, _to_numeric


CATALOG_PATH = Path('config/localdata_dataset_catalog.csv')
PROCESSED_PATH = Path('data/processed/private_firm_full_industry_harmonized.csv')
SUMMARY_PATH = Path('reports/private_firm_full_industry_summary.md')
METRICS_PATH = Path('reports/private_firm_full_industry_summary.json')


@dataclass
class FullIndustryArtifacts:
    harmonized_frame: pd.DataFrame
    summary: dict[str, Any]


def load_catalog(path: Path = CATALOG_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def _read_one(spec: pd.Series) -> pd.DataFrame:
    raw_path = Path(spec['raw_path'])
    if not raw_path.exists():
        raise FileNotFoundError(f'Missing dataset file: {raw_path}')
    df = pd.read_csv(raw_path, encoding=spec['encoding'], low_memory=False, on_bad_lines='skip')
    df['source_dataset'] = spec['source_dataset']
    return df


def _pick(df: pd.DataFrame, col: str) -> pd.Series:
    if not isinstance(col, str) or not col or col not in df.columns:
        return pd.Series(pd.NA, index=df.index)
    return df[col]


def harmonize_one(df: pd.DataFrame, spec: pd.Series) -> pd.DataFrame:
    permit_date = pd.to_datetime(_pick(df, spec['permit_date_col']), errors='coerce')
    closure_date = pd.to_datetime(_pick(df, spec['closure_date_col']), errors='coerce')
    last_modified = pd.to_datetime(_pick(df, spec['last_modified_col']), errors='coerce')
    road_address = _pick(df, spec['road_address_col'])
    business_name = _pick(df, spec['business_name_col'])
    subtype = _pick(df, spec['subtype_col']).fillna('UNKNOWN')
    legal_form = _pick(df, spec['legal_form_col']).fillna('UNKNOWN')
    status_code = _to_numeric(_pick(df, spec['status_code_col']))

    ksic = classify_ksic10(spec['ksic10_division_code'])

    out = pd.DataFrame({
        'source_dataset': spec['source_dataset'],
        'business_name': business_name,
        'status_code': status_code,
        'status_name': _pick(df, spec['status_name_col']),
        'detail_status_name': _pick(df, spec['detail_status_name_col']),
        'permit_date': permit_date,
        'closure_date': closure_date,
        'last_modified_at': last_modified,
        'road_address': road_address,
        'phone_number': _pick(df, spec['phone_col']),
        'legal_form': legal_form,
        'subtype': subtype,
        'region': road_address.map(_extract_region),
        'coord_x': _to_numeric(_pick(df, spec['x_coord_col'])),
        'coord_y': _to_numeric(_pick(df, spec['y_coord_col'])),
        'employee_count': _to_numeric(_pick(df, spec['employee_count_col'])),
        'capital_amount': _to_numeric(_pick(df, spec['capital_col'])),
        'site_area': _to_numeric(_pick(df, spec['area_col'])),
        'permit_year': permit_date.dt.year,
        'firm_age_days': (last_modified - permit_date).dt.days,
        'name_len': business_name.fillna('').astype(str).str.len(),
        'phone_missing': _pick(df, spec['phone_col']).isna().astype(int),
        'road_address_missing': road_address.isna().astype(int),
        'target_inactive': (status_code != 1).astype('Int64'),
        'target_future_closure_available': closure_date.notna().astype(int),
        'ksic10_division_code': spec['ksic10_division_code'],
        'ksic10_division_name': spec['ksic10_division_name'],
        'ksic10_granularity': spec['ksic10_granularity'],
        'ksic10_normalized_code': ksic.normalized_code,
    })
    return out


def build_full_industry_frame(catalog: pd.DataFrame | None = None) -> pd.DataFrame:
    catalog = load_catalog() if catalog is None else catalog
    frames = []
    for _, spec in catalog.iterrows():
        frames.append(harmonize_one(_read_one(spec), spec))
    full = pd.concat(frames, ignore_index=True, sort=False)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(PROCESSED_PATH, index=False, encoding='utf-8-sig')
    return full


def summarize(frame: pd.DataFrame) -> dict[str, Any]:
    by_division = (
        frame.groupby(['ksic10_division_code', 'ksic10_division_name'], dropna=False)
        .size()
        .reset_index(name='rows')
        .sort_values(['ksic10_division_code', 'rows'])
    )
    summary = {
        'rows': int(len(frame)),
        'source_datasets': sorted(frame['source_dataset'].dropna().unique().tolist()),
        'ksic10_division_count': int(frame['ksic10_division_code'].nunique(dropna=True)),
        'by_ksic10_division': by_division.to_dict(orient='records'),
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '# Full Industry KSIC10 Summary',
        '',
        f"- rows: {summary['rows']}",
        f"- source datasets: {', '.join(summary['source_datasets'])}",
        f"- KSIC10 divisions: {summary['ksic10_division_count']}",
        '',
        '## By KSIC10 Division',
    ]
    for row in summary['by_ksic10_division']:
        lines.append(f"- {row['ksic10_division_code']} | {row['ksic10_division_name']} | rows={row['rows']}")
    SUMMARY_PATH.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    METRICS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def run() -> FullIndustryArtifacts:
    frame = build_full_industry_frame()
    summary = summarize(frame)
    return FullIndustryArtifacts(harmonized_frame=frame, summary=summary)
