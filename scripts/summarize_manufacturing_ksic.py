from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


INPUT_PATH = Path('data/processed/private_firm_full_industry_harmonized.csv')
SUMMARY_MD_PATH = Path('reports/manufacturing_ksic_summary.md')
SUMMARY_JSON_PATH = Path('reports/manufacturing_ksic_summary.json')
TOP_DIVISIONS_PATH = Path('reports/manufacturing_top_divisions.csv')
TOP_FULL_CODES_PATH = Path('reports/manufacturing_top_full_codes.csv')
SOURCE_BREAKDOWN_PATH = Path('reports/manufacturing_source_breakdown.csv')


def _clean_text(series: pd.Series) -> pd.Series:
    cleaned = series.astype('string').replace({'<NA>': pd.NA, 'nan': pd.NA, 'None': pd.NA})
    cleaned = cleaned.str.replace(r'\.0$', '', regex=True)
    return cleaned.fillna('UNKNOWN')


def main() -> None:
    df = pd.read_csv(INPUT_PATH, low_memory=False)
    manufacturing = df.loc[df['ksic10_section_code'].astype('string') == 'C'].copy()

    source_breakdown = (
        manufacturing.assign(coded_row=manufacturing['ksic10_division_code'].notna().astype(int))
        .groupby('source_dataset', dropna=False)
        .agg(rows=('source_dataset', 'size'), coded_rows=('coded_row', 'sum'))
        .reset_index()
        .assign(coded_ratio=lambda frame: frame['coded_rows'] / frame['rows'])
        .sort_values('rows', ascending=False)
    )
    source_breakdown.to_csv(SOURCE_BREAKDOWN_PATH, index=False, encoding='utf-8-sig')

    coded_mask = manufacturing['ksic10_division_code'].notna()
    coded = manufacturing.loc[coded_mask].copy()
    uncoded = manufacturing.loc[~coded_mask].copy()

    top_divisions = (
        coded.assign(ksic10_division_code=_clean_text(coded['ksic10_division_code']))
        .groupby('ksic10_division_code', dropna=False)
        .size()
        .reset_index(name='rows')
        .sort_values(['rows', 'ksic10_division_code'], ascending=[False, True])
    )
    top_divisions.to_csv(TOP_DIVISIONS_PATH, index=False, encoding='utf-8-sig')

    name_col = manufacturing['ksic10_subclass_name'].copy()
    name_col = name_col.fillna(manufacturing['ksic10_class_name'])
    name_col = name_col.fillna(manufacturing['ksic10_group_name'])
    name_col = _clean_text(name_col)

    top_full_codes = (
        manufacturing.assign(
            ksic10_full_code=_clean_text(manufacturing['ksic10_full_code']),
            ksic10_best_name=name_col,
        )
        .groupby(['ksic10_full_code', 'ksic10_best_name'], dropna=False)
        .size()
        .reset_index(name='rows')
        .sort_values(['rows', 'ksic10_full_code'], ascending=[False, True])
    )
    top_full_codes.to_csv(TOP_FULL_CODES_PATH, index=False, encoding='utf-8-sig')

    metrics = {
        'manufacturing_rows': int(len(manufacturing)),
        'manufacturing_source_count': int(manufacturing['source_dataset'].nunique(dropna=True)),
        'coded_rows': int(len(coded)),
        'uncoded_rows': int(len(uncoded)),
        'coded_ratio': float(len(coded) / len(manufacturing)) if len(manufacturing) else 0.0,
        'division_count': int(coded['ksic10_division_code'].nunique(dropna=True)),
        'group_count': int(coded['ksic10_group_code'].nunique(dropna=True)),
        'class_count': int(coded['ksic10_class_code'].nunique(dropna=True)),
        'subclass_count': int(coded['ksic10_subclass_code'].nunique(dropna=True)),
        'full_code_count': int(coded['ksic10_full_code'].nunique(dropna=True)),
        'top_divisions': top_divisions.head(20).to_dict(orient='records'),
        'top_full_codes': top_full_codes.head(30).to_dict(orient='records'),
        'source_breakdown': source_breakdown.to_dict(orient='records'),
    }
    SUMMARY_JSON_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')

    lines = [
        '# Manufacturing KSIC Summary',
        '',
        f"- manufacturing rows: {metrics['manufacturing_rows']}",
        f"- manufacturing source datasets: {metrics['manufacturing_source_count']}",
        f"- row-level coded rows: {metrics['coded_rows']}",
        f"- uncoded manufacturing rows: {metrics['uncoded_rows']}",
        f"- coded ratio: {metrics['coded_ratio']:.4f}",
        f"- KSIC divisions observed: {metrics['division_count']}",
        f"- KSIC groups observed: {metrics['group_count']}",
        f"- KSIC classes observed: {metrics['class_count']}",
        f"- KSIC subclasses observed: {metrics['subclass_count']}",
        f"- KSIC full codes observed: {metrics['full_code_count']}",
        '',
        '## Source Breakdown',
    ]
    for row in metrics['source_breakdown']:
        lines.append(f"- {row['source_dataset']}: {row['rows']}")
    lines.extend(['', '## Top Divisions'])
    for row in metrics['top_divisions']:
        lines.append(f"- {row['ksic10_division_code']}: {row['rows']}")
    lines.extend(['', '## Top Full Codes'])
    for row in metrics['top_full_codes']:
        lines.append(f"- {row['ksic10_full_code']} | {row['ksic10_best_name']} | rows={row['rows']}")

    SUMMARY_MD_PATH.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
