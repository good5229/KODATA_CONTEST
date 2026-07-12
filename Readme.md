# KODATA_CONTEST

제1회 KODATA BDAI AI 데이터 활용 금융 아이디어 공모전을 위한 프로젝트 저장소입니다.

이 프로젝트는 공개 가능한 공공데이터와 Open API를 기반으로, 재무정보가 부족하거나 비상장인 기업까지 포괄할 수 있는 **기업 위험 신호 탐지 및 조기 스크리닝 파이프라인**을 구축하는 것을 목표로 합니다.

핵심 방향은 다음과 같습니다.

- `KSIC 10차` 기준 산업 분류 정규화
- 인허가·상태·주소·업종 등 비재무 공개데이터 기반 기업 위험 신호 추출
- 업종별 데이터셋을 하나의 표준 학습 프레임으로 통합
- 폐업/이상 가능성에 대한 초기 위험점수 산출

현재 저장소에는 다음과 같은 내용이 포함되어 있습니다.

- 실제 공개데이터 기반 MVP 및 확장형 파이프라인 코드
- KSIC 소분류/세분류 중심 산업군 매핑 로직
- 데이터 수집, 전처리, 학습, 검증 스크립트
- 제안서용 시각 자료와 간단한 프로젝트 설명 자산

## Project Overview

![Process Diagram](assets/proposal/kodata_process_diagram.svg)

## Example Result Snapshot

![MVP Result Chart](assets/proposal/kodata_mvp_results_chart.svg)

## Notes

- 원천 데이터, 중간 산출물, 제안서 원문 문서는 `.gitignore`로 제외했습니다.
- 저장소에는 공개 가능한 코드, 설정, 시각 자료 중심으로 정리했습니다.
- 세부 제안서 문안과 내부 작업 문서는 별도 관리 대상입니다.
