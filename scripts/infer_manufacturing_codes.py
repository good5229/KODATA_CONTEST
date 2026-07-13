from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


REFERENCE_SOURCES = [
    {
        'name': 'paju',
        'path': Path('data/raw/public/manufacturing/paju_manufacturing_factories.csv'),
        'encoding': 'utf-8',
        'code_col': '업종번호',
        'name_col': '업종명',
    },
    {
        'name': 'asan',
        'path': Path('data/raw/public/manufacturing/asan_manufacturing_factories.bin'),
        'encoding': 'cp949',
        'code_col': '업종번호',
        'name_col': '업종명',
    },
]

TARGET_SOURCES = [
    {
        'name': 'busan',
        'input_path': Path('data/raw/public/manufacturing/busan_manufacturing_factories.csv'),
        'encoding': 'cp949',
        'industry_name_col': '업종명',
        'output_path': Path('data/raw/public/manufacturing/busan_manufacturing_factories_inferred.csv'),
    },
    {
        'name': 'bucheon',
        'input_path': Path('data/raw/public/manufacturing/bucheon_manufacturing_factories.bin'),
        'encoding': 'cp949',
        'industry_name_col': '업종명',
        'output_path': Path('data/raw/public/manufacturing/bucheon_manufacturing_factories_inferred.csv'),
    },
    {
        'name': 'jeonju',
        'input_path': Path('data/raw/public/manufacturing/jeonju_manufacturing_factories.bin'),
        'encoding': 'utf-8-sig',
        'industry_name_col': '업종명',
        'output_path': Path('data/raw/public/manufacturing/jeonju_manufacturing_factories_inferred.csv'),
    },
    {
        'name': 'siheung',
        'input_path': Path('data/raw/public/manufacturing/siheung_manufacturing_factories.csv'),
        'encoding': 'cp949',
        'industry_name_col': '업종명',
        'output_path': Path('data/raw/public/manufacturing/siheung_manufacturing_factories_inferred.csv'),
    },
    {
        'name': 'changwon',
        'input_path': Path('data/raw/public/manufacturing/changwon_manufacturing_factories.csv'),
        'encoding': 'utf-8-sig',
        'industry_name_col': '업종명',
        'output_path': Path('data/raw/public/manufacturing/changwon_manufacturing_factories_inferred.csv'),
    },
    {
        'name': 'hadong',
        'input_path': Path('data/raw/public/manufacturing/hadong_manufacturing_factories.csv'),
        'encoding': 'cp949',
        'industry_name_col': '업종명',
        'output_path': Path('data/raw/public/manufacturing/hadong_manufacturing_factories_inferred.csv'),
    },
    {
        'name': 'gongju',
        'input_path': Path('data/raw/public/manufacturing/gongju_manufacturing_factories.csv'),
        'encoding': 'cp949',
        'industry_name_col': '업종명',
        'output_path': Path('data/raw/public/manufacturing/gongju_manufacturing_factories_inferred.csv'),
    },
    {
        'name': 'yeongdeok',
        'input_path': Path('data/raw/public/manufacturing/yeongdeok_manufacturing_factories.csv'),
        'encoding': 'cp949',
        'industry_name_col': '업종명',
        'output_path': Path('data/raw/public/manufacturing/yeongdeok_manufacturing_factories_inferred.csv'),
    },
]


def normalize_industry_name(value: str) -> str:
    text = str(value or '').strip()
    text = re.sub(r'\s*외\s*\d+\s*종', '', text)
    text = text.replace(',', '+')
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def build_lookup() -> dict[str, str]:
    frames: list[pd.DataFrame] = []
    for source in REFERENCE_SOURCES:
        df = pd.read_csv(source['path'], encoding=source['encoding'], low_memory=False)
        df = df.loc[df[source['code_col']].notna() & df[source['name_col']].notna()].copy()
        df['normalized_industry_name'] = df[source['name_col']].map(normalize_industry_name)
        df[source['code_col']] = df[source['code_col']].astype(str).str.strip()
        frames.append(df[[source['code_col'], source['name_col'], 'normalized_industry_name']])

    merged = pd.concat(frames, ignore_index=True)
    lookup = (
        merged.groupby(['normalized_industry_name', REFERENCE_SOURCES[0]['code_col']])
        .size()
        .reset_index(name='rows')
        .sort_values(['normalized_industry_name', 'rows', REFERENCE_SOURCES[0]['code_col']], ascending=[True, False, True])
        .drop_duplicates(subset=['normalized_industry_name'])
    )
    return dict(zip(lookup['normalized_industry_name'], lookup[REFERENCE_SOURCES[0]['code_col']]))


def infer_one(source: dict[str, object], lookup_map: dict[str, str]) -> dict[str, object]:
    df = pd.read_csv(source['input_path'], encoding=source['encoding'], low_memory=False)
    industry_name_col = str(source['industry_name_col'])
    df['normalized_industry_name'] = df[industry_name_col].map(normalize_industry_name)
    df['inferred_업종번호'] = df['normalized_industry_name'].map(lookup_map)
    df['inferred_match_flag'] = df['inferred_업종번호'].notna().astype(int)

    output_path = Path(str(source['output_path']))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')

    return {
        'name': source['name'],
        'rows': int(len(df)),
        'matched_rows': int(df['inferred_match_flag'].sum()),
        'match_ratio': float(df['inferred_match_flag'].mean()) if len(df) else 0.0,
        'unique_matched_codes': int(df['inferred_업종번호'].nunique(dropna=True)),
        'output_path': str(output_path),
    }


def main() -> None:
    lookup_map = build_lookup()
    results = [infer_one(source, lookup_map) for source in TARGET_SOURCES]
    print({'reference_sources': [item['name'] for item in REFERENCE_SOURCES], 'targets': results})


if __name__ == '__main__':
    main()
