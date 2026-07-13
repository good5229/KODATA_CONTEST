from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


INPUT_PATH = Path('data/processed/private_firm_full_industry_harmonized.csv')
SUMMARY_JSON_PATH = Path('reports/manufacturing_entity_feature_summary.json')
SUMMARY_MD_PATH = Path('reports/manufacturing_entity_feature_summary.md')
SOURCE_PATH = Path('reports/manufacturing_entity_source_quality.csv')
DUPLICATE_PATH = Path('reports/manufacturing_potential_duplicate_keys.csv')


def _normalize_text(value: object) -> str:
    if pd.isna(value):
        return ''
    text = str(value).strip().lower()
    text = re.sub(r'\s+', '', text)
    text = re.sub(r'[^0-9a-z가-힣]', '', text)
    return text


def _normalize_phone(value: object) -> str:
    if pd.isna(value):
        return ''
    digits = re.sub(r'\D+', '', str(value))
    if digits.startswith('82') and len(digits) > 9:
        digits = '0' + digits[2:]
    return digits


def _coverage(series: pd.Series) -> float:
    if len(series) == 0:
        return 0.0
    values = series.astype('string').str.strip()
    present = values.notna() & ~values.isin(['', 'nan', 'None', '<NA>', 'UNKNOWN'])
    return float(present.mean())


def main() -> None:
    df = pd.read_csv(INPUT_PATH, low_memory=False)
    manufacturing = df.loc[df['ksic10_section_code'].astype('string') == 'C'].copy()

    manufacturing['entity_name_key'] = manufacturing['business_name'].map(_normalize_text)
    manufacturing['entity_address_key'] = manufacturing['road_address'].map(_normalize_text)
    manufacturing['entity_phone_key'] = manufacturing['phone_number'].map(_normalize_phone)
    manufacturing['entity_region_key'] = (
        manufacturing['address_sido'].fillna('').astype(str)
        + '|'
        + manufacturing['address_sigungu'].fillna('').astype(str)
    ).map(_normalize_text)
    manufacturing['entity_strict_key'] = manufacturing['entity_name_key'] + '|' + manufacturing['entity_address_key']
    manufacturing['entity_soft_key'] = manufacturing['entity_name_key'] + '|' + manufacturing['entity_region_key']

    strict_usable = manufacturing['entity_name_key'].ne('') & manufacturing['entity_address_key'].ne('')
    soft_usable = manufacturing['entity_name_key'].ne('') & manufacturing['entity_region_key'].ne('')

    strict_duplicates = (
        manufacturing.loc[strict_usable]
        .groupby('entity_strict_key')
        .agg(
            rows=('entity_strict_key', 'size'),
            source_count=('source_dataset', 'nunique'),
            business_name=('business_name', 'first'),
            road_address=('road_address', 'first'),
        )
        .reset_index()
        .query('rows > 1')
        .sort_values(['rows', 'source_count'], ascending=False)
    )
    strict_duplicates.head(200).to_csv(DUPLICATE_PATH, index=False, encoding='utf-8-sig')

    source_quality = (
        manufacturing.groupby('source_dataset', dropna=False)
        .agg(
            rows=('source_dataset', 'size'),
            unique_strict_entities=('entity_strict_key', lambda s: int(s[manufacturing.loc[s.index, 'entity_strict_key'].ne('|')].nunique())),
            name_coverage=('business_name', _coverage),
            road_address_coverage=('road_address', _coverage),
            phone_coverage=('phone_number', _coverage),
            employee_coverage=('employee_count', _coverage),
            site_area_coverage=('site_area', _coverage),
            permit_date_coverage=('permit_date', _coverage),
            ksic_full_code_coverage=('ksic10_full_code', _coverage),
        )
        .reset_index()
        .sort_values('rows', ascending=False)
    )
    source_quality.to_csv(SOURCE_PATH, index=False, encoding='utf-8-sig')

    metrics = {
        'manufacturing_rows': int(len(manufacturing)),
        'source_dataset_count': int(manufacturing['source_dataset'].nunique(dropna=True)),
        'strict_entity_key_usable_rows': int(strict_usable.sum()),
        'strict_entity_key_usable_ratio': float(strict_usable.mean()) if len(manufacturing) else 0.0,
        'strict_unique_entities': int(manufacturing.loc[strict_usable, 'entity_strict_key'].nunique()),
        'strict_duplicate_key_count': int(len(strict_duplicates)),
        'strict_duplicate_rows': int(strict_duplicates['rows'].sum()) if len(strict_duplicates) else 0,
        'soft_entity_key_usable_rows': int(soft_usable.sum()),
        'soft_entity_key_usable_ratio': float(soft_usable.mean()) if len(manufacturing) else 0.0,
        'feature_coverage': {
            'business_name': _coverage(manufacturing['business_name']),
            'road_address': _coverage(manufacturing['road_address']),
            'phone_number': _coverage(manufacturing['phone_number']),
            'employee_count': _coverage(manufacturing['employee_count']),
            'site_area': _coverage(manufacturing['site_area']),
            'permit_date': _coverage(manufacturing['permit_date']),
            'ksic10_full_code': _coverage(manufacturing['ksic10_full_code']),
            'address_sido': _coverage(manufacturing['address_sido']),
            'address_sigungu': _coverage(manufacturing['address_sigungu']),
        },
        'top_sources': source_quality.head(20).to_dict(orient='records'),
    }
    SUMMARY_JSON_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')

    lines = [
        '# Manufacturing Entity Feature Summary',
        '',
        f"- manufacturing rows: {metrics['manufacturing_rows']}",
        f"- source datasets: {metrics['source_dataset_count']}",
        f"- strict entity key usable rows: {metrics['strict_entity_key_usable_rows']}",
        f"- strict entity key usable ratio: {metrics['strict_entity_key_usable_ratio']:.4f}",
        f"- strict unique entities: {metrics['strict_unique_entities']}",
        f"- strict duplicate key count: {metrics['strict_duplicate_key_count']}",
        f"- strict duplicate rows: {metrics['strict_duplicate_rows']}",
        f"- soft entity key usable ratio: {metrics['soft_entity_key_usable_ratio']:.4f}",
        '',
        '## Feature Coverage',
    ]
    for name, value in metrics['feature_coverage'].items():
        lines.append(f'- {name}: {value:.4f}')
    lines.extend(['', '## Top Sources'])
    for row in metrics['top_sources']:
        lines.append(
            f"- {row['source_dataset']}: rows={row['rows']}, "
            f"road_address={row['road_address_coverage']:.4f}, "
            f"phone={row['phone_coverage']:.4f}, ksic={row['ksic_full_code_coverage']:.4f}"
        )
    SUMMARY_MD_PATH.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
