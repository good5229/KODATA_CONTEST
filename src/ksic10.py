from __future__ import annotations

import re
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


SECTION_BY_DIVISION = {
    '01': 'A', '02': 'A', '03': 'A',
    '05': 'B', '06': 'B', '07': 'B', '08': 'B',
    **{f'{i:02d}': 'C' for i in range(10, 35)},
    '35': 'D',
    '36': 'E', '37': 'E', '38': 'E', '39': 'E',
    '41': 'F', '42': 'F', '43': 'F',
    '45': 'G', '46': 'G', '47': 'G',
    '49': 'H', '50': 'H', '51': 'H', '52': 'H',
    '55': 'I', '56': 'I',
    '58': 'J', '59': 'J', '60': 'J', '61': 'J', '62': 'J', '63': 'J',
    '64': 'K', '65': 'K', '66': 'K',
    '68': 'L',
    '70': 'M', '71': 'M', '72': 'M', '73': 'M', '74': 'M', '75': 'M',
    '76': 'N', '77': 'N', '78': 'N', '79': 'N', '80': 'N', '81': 'N', '82': 'N',
    '84': 'O',
    '85': 'P',
    '86': 'Q', '87': 'Q', '88': 'Q',
    '90': 'R', '91': 'R',
    '94': 'S', '95': 'S', '96': 'S',
    '97': 'T', '98': 'T',
    '99': 'U',
}


DIVISION_NAME_BY_CODE = {
    '01': '농업',
    '02': '임업',
    '03': '어업',
    '05': '석탄, 원유 및 천연가스 광업',
    '06': '금속 광업',
    '07': '비금속광물 광업; 연료용 제외',
    '08': '광업 지원 서비스업',
    '10': '식료품 제조업',
    '11': '음료 제조업',
    '12': '담배 제조업',
    '13': '섬유제품 제조업; 의복 제외',
    '14': '의복, 의복 액세서리 및 모피제품 제조업',
    '15': '가죽, 가방 및 신발 제조업',
    '16': '목재 및 나무제품 제조업; 가구 제외',
    '17': '펄프, 종이 및 종이제품 제조업',
    '18': '인쇄 및 기록매체 복제업',
    '19': '코크스, 연탄 및 석유정제품 제조업',
    '20': '화학물질 및 화학제품 제조업; 의약품 제외',
    '21': '의료용 물질 및 의약품 제조업',
    '22': '고무 및 플라스틱제품 제조업',
    '23': '비금속 광물제품 제조업',
    '24': '1차 금속 제조업',
    '25': '금속가공제품 제조업; 기계 및 가구 제외',
    '26': '전자부품, 컴퓨터, 영상, 음향 및 통신장비 제조업',
    '27': '의료, 정밀, 광학기기 및 시계 제조업',
    '28': '전기장비 제조업',
    '29': '기타 기계 및 장비 제조업',
    '30': '자동차 및 트레일러 제조업',
    '31': '기타 운송장비 제조업',
    '32': '가구 제조업',
    '33': '기타 제품 제조업',
    '34': '산업용 기계 및 장비 수리업',
    '35': '전기, 가스, 증기 및 공기조절 공급업',
    '36': '수도업',
    '37': '하수, 폐수 및 분뇨 처리업',
    '38': '폐기물 수집, 운반, 처리 및 원료 재생업',
    '39': '환경 정화 및 복원업',
    '41': '종합 건설업',
    '42': '전문직별 공사업',
    '43': '건축기술, 엔지니어링 및 기타 과학기술 서비스업',
    '45': '자동차 및 부품 판매업',
    '46': '도매 및 상품 중개업',
    '47': '소매업; 자동차 제외',
    '49': '육상 운송 및 파이프라인 운송업',
    '50': '수상 운송업',
    '51': '항공 운송업',
    '52': '창고 및 운송관련 서비스업',
    '55': '숙박업',
    '56': '음식점 및 주점업',
    '58': '출판업',
    '59': '영상·오디오 기록물 제작 및 배급업',
    '60': '방송업',
    '61': '우편 및 통신업',
    '62': '컴퓨터 프로그래밍, 시스템 통합 및 관리업',
    '63': '정보서비스업',
    '64': '금융업',
    '65': '보험 및 연금업',
    '66': '금융 및 보험 관련 서비스업',
    '68': '부동산업',
    '70': '연구개발업',
    '71': '전문 서비스업',
    '72': '건축기술, 엔지니어링 및 기타 과학기술 서비스업',
    '73': '기타 전문, 과학 및 기술 서비스업',
    '74': '사업시설 관리 및 조경 서비스업',
    '75': '수의업',
    '76': '임대업; 부동산 제외',
    '77': '사업지원 서비스업',
    '78': '고용알선 및 인력공급업',
    '79': '여행사 및 기타 여행보조 서비스업',
    '80': '경비, 경호 및 탐정업',
    '81': '건물·산업설비 청소 및 방제 서비스업',
    '82': '사무지원 및 기타 사업지원 서비스업',
    '84': '공공행정, 국방 및 사회보장 행정',
    '85': '교육 서비스업',
    '86': '보건업',
    '87': '사회복지 서비스업',
    '88': '협회 및 단체, 수리 및 기타 개인 서비스업',
    '90': '창작, 예술 및 여가관련 서비스업',
    '91': '스포츠 및 오락관련 서비스업',
    '94': '협회 및 단체',
    '95': '개인 및 소비용품 수리업',
    '96': '기타 개인 서비스업',
    '97': '가구 내 고용활동',
    '98': '달리 분류되지 않은 자가소비 생산활동',
    '99': '국제 및 외국기관',
}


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


def extract_primary_ksic_code(value: Any) -> str | None:
    if value is not None and not isinstance(value, (Integral, Real)):
        first_match = re.search(r'\d+', str(value))
        if first_match:
            return first_match.group(0)
    normalized = normalize_ksic_code(value)
    if normalized is None:
        return None
    digits = ''.join(ch if ch.isdigit() else ' ' for ch in normalized)
    first = digits.split()[0] if digits.split() else None
    return first


def infer_section_code_from_division(division_code: Any) -> str | None:
    normalized = normalize_ksic_code(division_code)
    if not normalized:
        return None
    digits = ''.join(ch for ch in normalized if ch.isdigit())[:2]
    return SECTION_BY_DIVISION.get(digits)


def infer_division_name(division_code: Any) -> str | None:
    normalized = normalize_ksic_code(division_code)
    if not normalized:
        return None
    digits = ''.join(ch for ch in normalized if ch.isdigit())[:2]
    return DIVISION_NAME_BY_CODE.get(digits)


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
