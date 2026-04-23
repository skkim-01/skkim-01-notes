# PII Designed 2026

> 🇺🇸 **English version**: [README.md](./README.md)

> **기간**: 2026-04 — 현재 설계 스냅샷
>
> **TL;DR** — 2026년 4월 시점의 한국어 PII 탐지·마스킹 아키텍처 설계 문서
> 묶음. 세 문서로 구성된다: (1) 전체 설계 — regex(결정적 엔티티) → encoder
> NER(의미 엔티티) 2단계 순차 파이프라인, 세션 단위 deterministic mapping,
> 기본 fail-closed 정책; (2) encoder NER 서비스 배포 가이드 — Go + ONNX
> Runtime + CPU 환경 기준; (3) 대안 경로 — PII-capable decoder(open-weight
> + tool-calling) 기반, 두 접근법 비교를 위한 평가 방법론 포함. **회고가
> 아니라 현재 시점의 설계 스냅샷**이다. 운영 스택(호스팅, 스토리지 키,
> 감사 로그 배선)에 종속된 구현 세부는 의도적으로 범위 밖.

## 한눈에 보기

| # | 문서 | 다루는 내용 |
|---|---|---|
| 01 | [설계](./01-pii-detection-design.md) | 2단계 순차 파이프라인(regex → encoder NER), 세션 단위 deterministic mapping, fail-closed 정책, 엔티티 등록·확장 |
| 02 | [NER 배포](./02-pii-ner-deployment.md) | Go + ONNX Runtime + CPU 서비스: session-pool 패턴, 토크나이저 선택, CGO 메모리 관리, Docker 멀티스테이지, 모니터링 |
| 03 | [Decoder 대안](./03-pii-decoder-alternative.md) | PII-capable decoder(open-weight + tool-calling) 를 대안 경로로 활용; tool 기반 span 검증; 두 접근 비교를 위한 평가 방법론 |

## 세 문서의 관계

- **01 이 기준선.** 설계 제약(CPU, 저지연, 결정론성, fail-closed)과 아키텍처(regex → encoder NER)를 확정한다. 02 와 03 은 모두 01 에 맞춰진다.
- **02 는 주 구현 경로.** encoder NER 서비스가 기본 의미 단계다. 운영상 가장 지루한 선택지이고, 그게 목적이다.
- **03 은 대안이지 대체가 아니다.** 대상 도메인에 encoder NER 학습 데이터가 없을 때, PII-capable decoder (엄격히 *open-weight + tool-calling* 으로 정의) 가 의미 단계를 대체할 수 있다. regex 단계는 그대로. Closed-weight API(Claude/GPT/Gemini)는 제외 — PII 는 외부 API 경계를 넘으면 안 된다. 03 은 두 경로를 비교하기 위한 평가 프레임워크도 정의한다.

## 범위 경계

문서가 다루는 것:

- 설계 결정과 그 근거
- 아키텍처 다이어그램과 파이프라인 단계
- encoder NER 경로의 배포 패턴
- PII-capable decoder 기반 대안 경로와 평가 방법론

의도적으로 다루지 않는 것:

- PII 레이어가 통합되는 상·하위 시스템. PII 레이어는 독립 컴포넌트로 문서화된다.
- 호스팅 선택, 스토리지 키, 감사 로깅 — 운영 스택의 영역이지 설계의 영역이 아니다.
- 벤치마크 수치. 03 은 *측정 방법*을 정의할 뿐, 실제 수치는 워크로드 의존이므로 배포 시점에 수집해야 한다.
