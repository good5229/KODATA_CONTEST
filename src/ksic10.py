from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any


@dataclass(frozen=True)
class KSIC10Classification:
    raw_code: str | None
    normalized_code: str | None
    section_code: str | None
    division_code: str | None
    group_code: str | None
    class_code: str | None
    subclass_code: str | None
    granularity: str


def normalize_ksic_code(value: Any) -> str | None:
    if value is None:
        return None

    if isinstance(value, Integral):
        text = str(int(value))
    elif isinstance(value, Real) and float(value).is_integer():
        text = str(int(value))
    else:
        text = str(value).strip()

    if not text or text.lower() in {'nan', 'none'}:
        return None

    if text.endswith('.0'):
        integer_head, dot, fractional = text.partition('.')
        if dot and fractional and set(fractional) == {'0'}:
            text = integer_head

    cleaned = ''.join(ch for ch in text if ch.isalnum())
    return cleaned or None


def classify_ksic10(value: Any) -> KSIC10Classification:
    normalized = normalize_ksic_code(value)
    if normalized is None:
        return KSIC10Classification(None, None, None, None, None, None, None, 'unknown')

    digits = ''.join(ch for ch in normalized if ch.isdigit())
    letters = ''.join(ch for ch in normalized if ch.isalpha())
    section_code = letters[:1] if letters else None
    division_code = digits[:2] if len(digits) >= 2 else None
    group_code = digits[:3] if len(digits) >= 3 else None
    class_code = digits[:4] if len(digits) >= 4 else None
    subclass_code = digits[:5] if len(digits) >= 5 else None

    if subclass_code:
        granularity = 'subclass'
    elif class_code:
        granularity = 'class'
    elif group_code:
        granularity = 'group'
    elif division_code:
        granularity = 'division'
    elif section_code:
        granularity = 'section'
    else:
        granularity = 'unknown'

    return KSIC10Classification(
        raw_code=str(value),
        normalized_code=normalized,
        section_code=section_code,
        division_code=division_code,
        group_code=group_code,
        class_code=class_code,
        subclass_code=subclass_code,
        granularity=granularity,
    )


def compose_full_ksic_code(
    section_code: Any,
    division_code: Any,
    group_code: Any = None,
    class_code: Any = None,
    subclass_code: Any = None,
    detail_code: Any = None,
) -> str | None:
    section = normalize_ksic_code(section_code)
    if section:
        section = ''.join(ch for ch in section if ch.isalpha())[:1]

    for candidate in [detail_code, subclass_code, class_code, group_code, division_code]:
        normalized = normalize_ksic_code(candidate)
        if normalized:
            digits = ''.join(ch for ch in normalized if ch.isdigit())
            if section and digits:
                return f"{section}-{digits}"
            if digits:
                return digits
    return section
