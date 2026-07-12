from __future__ import annotations

from dataclasses import dataclass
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
    text = str(value).strip()
    if not text or text.lower() in {'nan', 'none'}:
        return None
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
