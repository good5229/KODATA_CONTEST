from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.address_korea import parse_korean_address
from src.ksic10 import (
    classify_ksic10,
    compose_full_ksic_code,
    extract_primary_ksic_code,
    infer_division_name,
    infer_section_code_from_division,
)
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
    raw_path_value = spec.get("raw_path")
    if not isinstance(raw_path_value, str) or not raw_path_value.strip():
        raise FileNotFoundError(f"Missing dataset file path for: {spec.get('source_dataset')}")
    raw_path = Path(raw_path_value)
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
    address_parts = road_address.map(parse_korean_address)
    business_name = _pick(df, spec['business_name_col'])
    subtype = _pick(df, spec['subtype_col']).fillna('UNKNOWN')
    legal_form = _pick(df, spec['legal_form_col']).fillna('UNKNOWN')
    status_code = _to_numeric(_pick(df, spec['status_code_col']))

    dynamic_ksic_col = spec.get("ksic10_source_code_col")
    if isinstance(dynamic_ksic_col, str) and dynamic_ksic_col and dynamic_ksic_col in df.columns:
        primary_codes = _pick(df, dynamic_ksic_col).map(extract_primary_ksic_code)
        ksic_dynamic = primary_codes.map(classify_ksic10)
        section_code = ksic_dynamic.map(lambda item: item.section_code or infer_section_code_from_division(item.division_code))
        expected_section = spec.get('ksic10_section_code')
        if isinstance(expected_section, str) and expected_section:
            valid_mask = section_code.fillna(expected_section) == expected_section
            primary_codes = primary_codes.where(valid_mask)
            ksic_dynamic = primary_codes.map(classify_ksic10)
            section_code = ksic_dynamic.map(lambda item: item.section_code or infer_section_code_from_division(item.division_code))
        division_code = ksic_dynamic.map(lambda item: item.division_code)
        group_code = ksic_dynamic.map(lambda item: item.group_code)
        class_code = ksic_dynamic.map(lambda item: item.class_code)
        subclass_code = ksic_dynamic.map(lambda item: item.subclass_code)
        normalized_code = ksic_dynamic.map(lambda item: item.normalized_code)
        detected_granularity = ksic_dynamic.map(lambda item: item.granularity)
        full_code = [
            compose_full_ksic_code(sec, div, grp, cls, subcls)
            for sec, div, grp, cls, subcls in zip(section_code, division_code, group_code, class_code, subclass_code)
        ]
        source_name = _pick(df, spec.get('ksic10_source_name_col')) if isinstance(spec.get('ksic10_source_name_col'), str) else pd.Series(pd.NA, index=df.index)
        section_name = spec.get('ksic10_section_name')
        division_name = division_code.map(infer_division_name)
        group_name = pd.Series(pd.NA, index=df.index)
        class_name = source_name.where(class_code.notna(), pd.NA)
        subclass_name = source_name.where(subclass_code.notna(), class_name)
    else:
        ksic_seed = spec.get("ksic10_full_code") or spec.get("ksic10_subclass_code") or spec.get("ksic10_class_code") or spec.get("ksic10_group_code") or spec.get("ksic10_division_code")
        ksic = classify_ksic10(ksic_seed)
        section_code = spec.get('ksic10_section_code')
        division_code = spec.get('ksic10_division_code')
        group_code = spec.get('ksic10_group_code')
        class_code = spec.get('ksic10_class_code')
        subclass_code = spec.get('ksic10_subclass_code')
        normalized_code = ksic.normalized_code
        detected_granularity = ksic.granularity
        full_code = compose_full_ksic_code(
            spec.get("ksic10_section_code"),
            spec.get("ksic10_division_code"),
            spec.get("ksic10_group_code"),
            spec.get("ksic10_class_code"),
            spec.get("ksic10_subclass_code"),
            spec.get("ksic10_detail_code"),
        )
        section_name = spec.get('ksic10_section_name')
        division_name = spec.get('ksic10_division_name')
        group_name = spec.get('ksic10_group_name')
        class_name = spec.get('ksic10_class_name')
        subclass_name = spec.get('ksic10_subclass_name')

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
        'address_sido': address_parts.map(lambda item: item.sido),
        'address_sigungu': address_parts.map(lambda item: item.sigungu),
        'address_eupmyeondong': address_parts.map(lambda item: item.eupmyeondong),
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
        'ksic10_section_code': section_code,
        'ksic10_section_name': section_name,
        'ksic10_division_code': division_code,
        'ksic10_division_name': division_name,
        'ksic10_group_code': group_code,
        'ksic10_group_name': group_name,
        'ksic10_class_code': class_code,
        'ksic10_class_name': class_name,
        'ksic10_subclass_code': subclass_code,
        'ksic10_subclass_name': subclass_name,
        'ksic10_detail_code': spec.get('ksic10_detail_code'),
        'ksic10_detail_name': spec.get('ksic10_detail_name'),
        'ksic10_full_code': full_code,
        'ksic10_mapping_level': spec.get('ksic10_mapping_level'),
        'ksic10_mapping_status': spec.get('ksic10_mapping_status'),
        'ksic10_detected_granularity': detected_granularity,
        'ksic10_normalized_code': normalized_code,
    })
    return out


def build_full_industry_frame(catalog: pd.DataFrame | None = None) -> pd.DataFrame:
    catalog = load_catalog() if catalog is None else catalog
    if "collection_status" in catalog.columns:
        catalog = catalog.loc[catalog["collection_status"] == "ready"].copy()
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
    by_mapping_unit = (
        frame.groupby(
            [
                'ksic10_full_code',
                'ksic10_mapping_level',
                'ksic10_section_name',
                'ksic10_division_name',
                'ksic10_group_name',
                'ksic10_class_name',
                'ksic10_subclass_name',
            ],
            dropna=False,
        )
        .size()
        .reset_index(name='rows')
        .sort_values(['ksic10_full_code', 'rows'])
    )
    summary = {
        'rows': int(len(frame)),
        'source_datasets': sorted(frame['source_dataset'].dropna().unique().tolist()),
        'ksic10_division_count': int(frame['ksic10_division_code'].nunique(dropna=True)),
        'ksic10_group_count': int(frame['ksic10_group_code'].nunique(dropna=True)),
        'ksic10_class_count': int(frame['ksic10_class_code'].nunique(dropna=True)),
        'ksic10_subclass_count': int(frame['ksic10_subclass_code'].nunique(dropna=True)),
        'ksic10_full_code_count': int(frame['ksic10_full_code'].nunique(dropna=True)),
        'ksic10_mapping_levels': frame['ksic10_mapping_level'].dropna().value_counts().to_dict(),
        'ksic10_mapping_status': frame['ksic10_mapping_status'].dropna().value_counts().to_dict(),
        'by_ksic10_division': by_division.to_dict(orient='records'),
        'by_ksic10_mapping_unit': by_mapping_unit.to_dict(orient='records'),
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '# Full Industry KSIC10 Summary',
        '',
        f"- rows: {summary['rows']}",
        f"- source datasets: {', '.join(summary['source_datasets'])}",
        f"- KSIC10 divisions: {summary['ksic10_division_count']}",
        f"- KSIC10 groups: {summary['ksic10_group_count']}",
        f"- KSIC10 classes: {summary['ksic10_class_count']}",
        f"- KSIC10 subclasses: {summary['ksic10_subclass_count']}",
        f"- KSIC10 full-code values: {summary['ksic10_full_code_count']}",
        '',
        '## By KSIC10 Mapping Unit',
    ]
    for row in summary['by_ksic10_mapping_unit']:
        best_name = row['ksic10_subclass_name'] or row['ksic10_class_name'] or row['ksic10_group_name'] or row['ksic10_division_name'] or row['ksic10_section_name']
        lines.append(f"- {row['ksic10_full_code']} | level={row['ksic10_mapping_level']} | {best_name} | rows={row['rows']}")
    lines.extend([
        '',
        '## By KSIC10 Division',
    ])
    for row in summary['by_ksic10_division']:
        lines.append(f"- {row['ksic10_division_code']} | {row['ksic10_division_name']} | rows={row['rows']}")
    SUMMARY_PATH.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    METRICS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def run() -> FullIndustryArtifacts:
    frame = build_full_industry_frame()
    summary = summarize(frame)
    return FullIndustryArtifacts(harmonized_frame=frame, summary=summary)
