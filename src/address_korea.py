from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class KoreanAddressParts:
    full_address: str | None
    sido: str | None
    sigungu: str | None
    eupmyeondong: str | None


SIDO_SUFFIXES = (
    '특별시',
    '광역시',
    '특별자치시',
    '특별자치도',
    '자치시',
    '자치도',
    '도',
    '시',
)

SIGUNGU_SUFFIXES = ('시', '군', '구')
EUPMYEONDONG_SUFFIXES = ('읍', '면', '동', '가', '리')


def _normalize_address(value: str | float | None) -> str | None:
    if not isinstance(value, str):
        return None
    text = ' '.join(value.strip().split())
    return text or None


def parse_korean_address(value: str | float | None) -> KoreanAddressParts:
    normalized = _normalize_address(value)
    if normalized is None:
        return KoreanAddressParts(None, None, None, None)

    tokens = normalized.split()
    sido = None
    sigungu = None
    eupmyeondong = None

    if tokens and tokens[0].endswith(SIDO_SUFFIXES):
        sido = tokens[0]

    search_tokens = tokens[1:] if sido else tokens

    parenthetical_tokens = re.findall(r'\(([^)]+)\)', normalized)
    for token_group in parenthetical_tokens:
        for candidate in re.split(r'[,\s]+', token_group.strip()):
            if candidate.endswith(EUPMYEONDONG_SUFFIXES):
                eupmyeondong = candidate
                break
        if eupmyeondong is not None:
            break

    for token in search_tokens:
        if sigungu is None and token.endswith(SIGUNGU_SUFFIXES):
            sigungu = token
            continue
        if eupmyeondong is None and token.endswith(EUPMYEONDONG_SUFFIXES):
            eupmyeondong = token
            if sigungu is not None:
                break

    if sido and sido == '세종특별자치시' and sigungu is None:
        sigungu = '세종특별자치시'

    return KoreanAddressParts(
        full_address=normalized,
        sido=sido,
        sigungu=sigungu,
        eupmyeondong=eupmyeondong,
    )
