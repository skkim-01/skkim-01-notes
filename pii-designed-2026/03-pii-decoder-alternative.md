# PII 탐지 — 디코더 LLM 대안과 성능 비교 방안

> **Summary** — Alternative PII detection pipeline built around a
> **PII-capable decoder**, defined here as an **open-weight model
> with native tool-calling support** (current candidates: Llama 3.1+,
> Qwen 2.5+, and equivalent open-weight families with declared tool
> schemas). Closed-weight APIs (Claude, GPT, Gemini) are excluded
> because PII would cross an external API boundary; open-weight
> models without tool-calling are excluded because free-text masking
> cannot guarantee span integrity. The decoder's only role is
> calling `mask_entity(span, type)` on detected PII; the Python tool
> implementation validates that the span exists verbatim in the
> original text (blocking hallucination), queries the session mapping
> store for consistency, allocates a new `[TYPE_N]` token if needed,
> and returns it to the decoder. Reuses the regex-first stage from
> `01-pii-detection-design.md` unchanged, and adds a lightweight
> Python substitution + integrity pass afterward. Covers where the
> decoder approach is preferable (MVP, low volume, novel entity
> domains without training data), where it still breaks (latency,
> cost at scale, and residual non-determinism in span *selection*),
> and a free-form prompt fallback for models without tool-calling
> support. The evaluation framework defines test-set composition
> (synthetic + real anonymized + adversarial), per-entity
> precision/recall scoring, latency distribution (p50/p95/p99),
> throughput, cost per 1000 requests, and a determinism check
> protocol, with regex-only and human-annotated baselines as
> floor/ceiling controls. Actual benchmark numbers are intentionally
> omitted because they are workload-dependent and must be measured
> per-deployment.
>
> **Language**: Korean · **작성일**: 2026년 4월

## 개요

`01-pii-detection-design.md`의 기본 설계는 regex + encoder NER 2단계 순차 파이프라인이다. 본 문서는 동일 문제를 **decoder LLM으로 푸는 대안 파이프라인**과, 두 접근을 공정하게 비교하기 위한 평가 방법론을 정의한다.

Encoder 접근을 기본으로 두면서도 decoder 대안을 병행 설계하는 이유:

- **MVP 단계**: 커스텀 NER 학습 전에 빠르게 PII 마스킹이 필요한 경우
- **학습 예산 제약**: 한국어 NER 학습 데이터 확보·라벨링 비용이 큰 상황
- **희귀 도메인 엔티티**: pretrained NER이 보지 못한 유형 (의료 환자 ID, 법무 사건번호 등)
- **교차 검증 baseline**: encoder의 성능을 측정하기 위한 대조군
- **비상 대체 경로**: encoder 학습이 재개되기 전 일시 운영

Encoder와 decoder는 상호 배타가 아니라 **같은 문제에 대한 다른 해법**이며, 워크로드에 따라 적합성이 갈린다.

## 디코더 파이프라인

```
사용자 입력
   ↓
[① Regex 패스]
   RRN / CARD / PHONE / EMAIL / ACCOUNT — 결정적 패턴 즉시 치환
   (01 문서의 ① 패스와 동일)
   ↓  (부분 마스킹된 텍스트 + 세션 mapping store 업데이트)
[② Decoder LLM 패스 — Tool-calling 기반]
   Decoder가 mask_entity(span, type) tool을 반복 호출
   Tool 구현 (Python) 이 span 존재 검증 + 토큰 발급 + mapping store 기록
   ↓  (decoder가 식별한 span 리스트)
[③ Python 치환 + 무결성 확인]
   기록된 span을 원문에 적용해 최종 마스킹 텍스트 생성
   Regex 재확인: ① 토큰이 모두 보존됐는지 / 누락된 결정적 패턴 없는지
   ↓
완전 마스킹 결과
```

핵심 차이: **마스킹 토큰 자체를 decoder가 만들지 않는다**. Decoder의 역할은 "이 span이 이런 타입의 PII다" 라고 **tool을 호출**하는 것까지. 토큰 발급·substitution·mapping store 기록은 전부 Python 쪽 tool 구현이 결정적으로 수행한다.

### ① Regex 패스

`01-pii-detection-design.md` §탐지 파이프라인 ①과 동일. 변경 없음.

### ② Decoder LLM 패스 — Tool-calling 기반

Decoder에게 다음 tool 시그니처를 노출한다.

```python
def mask_entity(span: str, entity_type: Literal["PERSON", "ADDRESS", "ORG", ...]) -> str:
    """
    입력 텍스트에서 발견한 PII span을 마스킹한다.

    Args:
        span: 원문에 존재하는 exact substring. 원문에 없으면 에러.
        entity_type: 사전 정의된 엔티티 타입 중 하나.

    Returns:
        할당된 마스킹 토큰 (예: "[PERSON_042]").
        같은 span이 세션 내 이미 마스킹된 경우 동일 토큰 재사용.
    """
```

Tool 구현(Python)이 수행:

1. **Span 존재 검증**: `span` 이 원문에 verbatim 으로 존재하는지 확인. 존재하지 않으면 에러 반환 (hallucination 차단).
2. **Mapping store 조회**: 같은 span이 세션 내 이미 할당된 토큰이 있는지 확인.
3. **신규 토큰 발급**: 없으면 `[{TYPE}_{COUNTER}]` 형식으로 신규 발급. Counter 는 세션·타입별 단조 증가.
4. **Mapping store 기록**: forward/reverse 양방향 기록.
5. **토큰 반환**: Decoder 에게 실제 할당된 토큰 리턴.

**Decoder prompt**:

- System: "주어진 텍스트에서 PII를 찾아 각각에 대해 `mask_entity` tool을 호출하라. 이미 `[`로 시작하는 토큰은 건드리지 마라."
- Few-shot 예시 2~3개 (tool call 예시 포함)
- Temperature 0

**PII-capable decoder의 정의**

본 파이프라인에 사용할 수 있는 decoder 는 다음 두 조건을 **동시에** 만족해야 한다.

1. **Open-weight** — 가중치가 공개되어 로컬·온프레미스에서 직접 운영 가능. PII 원문이 외부 API 경계를 넘지 않는다.
2. **Tool-calling 지원** — 네이티브 tool-calling 인터페이스를 제공. `mask_entity` 같은 구조화된 호출이 schema 수준에서 강제된다.

두 조건 중 하나라도 빠지면 **PII-capable 모델이 아니다**.

- **Closed-weight API** (Claude, GPT, Gemini 등): PII 원문이 외부 서비스에 전송되므로 PII 마스킹 파이프라인의 전제 (호스트 경계 내 처리) 를 구조적으로 위반. Tool-calling 품질과 무관하게 **탈락**.
- **Open-weight, tool-calling 미지원**: 구조적 안전망이 없어 hallucination·형식 오류 제어를 prompt 에 맡겨야 함. 본 문서의 권장 파이프라인 적용 불가. 필요 시 free-form prompt 방식으로 fallback 가능하나 **같은 보증 수준은 기대 못 함**.

**현 시점에서 PII-capable 분류에 들어가는 후보**:

- Llama 3.1+ / Llama 4 계열 (tool-calling 공식 지원 버전)
- Qwen 2.5+ 계열
- 기타 오픈 weight 공개 + 공식 tool schema 지원을 선언한 모델

각 모델의 실제 tool-calling 품질·지연·메모리 footprint 는 §평가 방법론에서 측정. 정의는 자격 조건일 뿐, 자격을 통과한 모델 중 어느 것을 쓸지는 측정 결과로 결정.

### ③ Python 치환 + 무결성 확인

Decoder 가 모든 tool call을 완료하면, Python 쪽에서 기록된 span 리스트를 원문에 적용하여 최종 마스킹 텍스트를 생성한다. 이 단계는 완전히 결정적.

이후 짧은 regex 재확인:

- **① 토큰 보존**: regex 패스에서 발급한 토큰이 최종 출력에 모두 살아있는지 (decoder 가 건드리지 않았는지 확인)
- **결정적 패턴 누락**: decoder 가 놓쳤을 수 있는 주민번호·카드번호 패턴 재검사. 있으면 escalate.

이 단계는 decoder 의 **선택(coverage)** 오류는 잡을 수 있으나 **형식(format)** 오류는 이미 tool 구현에서 원천 차단되어 있어 가볍다.

## 디코더가 적합한 시나리오

- **MVP / 프로토타이핑**: NER 학습 전 이행 경로
- **낮은 트래픽**: 분당 수~수십 건 수준. API 비용이 감당 가능한 구간
- **희귀 엔티티 도메인**: 의료·법무·공공 등 공개 pretrained NER이 못 보는 영역
- **설명 가능성이 감사 요건**: 일부 decoder는 마스킹 이유 제공 가능 (CoT)
- **Encoder 교차 검증**: 두 결과 비교로 confidence 측정

## Encoder vs Decoder 비교 축

### 정확도

- **Precision** (탐지된 것 중 진짜 PII 비율) — 엔티티 타입별
- **Recall** (실제 PII 중 탐지된 비율) — 엔티티 타입별
- **F1** — 타입별 + 전체
- **False positive rate** — 특히 과도한 마스킹 측정
- **Tool call rejection rate** (decoder with tool-calling) — Python tool 이 span 존재 검증 실패로 거절한 비율. 0에 가까워야 함. 높으면 prompt 또는 모델 문제 시사.

### 지연시간

- p50, p95, p99
- Cold start vs warm
- 입력 길이별 (short / medium / long)

### 처리량

- RPS at saturation
- 동시성 상한 (이상에서 degradation 시작)

### 비용

- `$/1000 req`
- Encoder: CPU 서버 운영비 분할
- Decoder API: token 기반 과금
- Decoder local: GPU 운영비 + 전기

### 결정론

- 동일 입력 N회 반복 시 완전 일치율
- 마스킹 토큰 번호 일관성 (세션 내)

### 운영 특성

- 장애 복구 시간
- Cold start 시간
- 메모리 사용량
- 배포 파이프라인 복잡도

## 평가 방법론

### 테스트셋 구성

**규모**: 최소 500건, 권장 1,000~2,000건.

**구성**:

- **Synthetic (예: 400건)**: 템플릿 기반 생성. 엔티티 타입별 분포 제어.
- **Real (예: 100건 이상, anonymized)**: 실제 고객 입력 패턴 반영. 공개 안전 처리 필수.
- **Adversarial (예: 100건)**: 경계 케이스 — 조사 붙은 인명, 약칭, 오타 포함, 신종 PII 변형.

각 건에 대해 **ground truth span labels** (엔티티 시작·끝 위치 + 타입) 필수.

### 평가 프로세스

1. 동일 테스트셋을 양 파이프라인에 입력
2. 출력의 마스킹 span 추출
3. Ground truth와 비교:
   - **Span-level match**: 시작·끝 위치까지 일치해야 true positive
   - **Type-level match**: 엔티티 타입 일치
4. 엔티티 타입별 confusion matrix 생성
5. 지연시간·throughput·비용은 별도 로드 테스트 (평가 프로세스 외부)

### Baseline 컨트롤

공정 비교를 위해 상·하한 baseline을 함께 측정:

- **Regex-only**: ① 패스만. 두 파이프라인의 공통 하한선
- **Random**: 확률적 마스킹. 의미 있는 지표의 floor
- **Perfect human**: 소규모 (예: 50건)에 사람이 직접 라벨링. 상한선

Encoder 또는 decoder의 점수는 반드시 이 3개 baseline 사이에 위치해야 한다. Regex-only보다 낮으면 해당 파이프라인 자체가 실패.

### 리포트 포맷 예시

```
| 지표                       | Encoder | Decoder (Tool) | Decoder (Prompt) | Regex-only |
|----------------------------|---------|----------------|------------------|------------|
| Precision (overall)        |         |                |                  |            |
| Recall (overall)           |         |                |                  |            |
| F1 — PERSON                |         |                |                  |            |
| F1 — ADDRESS               |         |                |                  |            |
| F1 — ORG                   |         |                |                  |            |
| Tool rejection rate        | n/a     |                | n/a              | n/a        |
| Output format error        | 0       | 0              |                  | 0          |
| p50 latency (ms)           |         |                |                  |            |
| p95 latency (ms)           |         |                |                  |            |
| Throughput (RPS)           |         |                |                  |            |
| $/1000 req                 |         |                |                  |            |
| Determinism rate (%)       |         |                |                  |            |
```

"Decoder (Tool)" 는 tool-calling 기반 (본 문서 권장 방식). "Decoder (Prompt)" 는 free-form prompt fallback — tool-calling 미지원 모델 비교용으로만 포함. 둘의 gap 이 tool-calling 적용의 직접 효과를 보여준다.

엔티티 타입별 F1은 전체 F1 단일 값보다 훨씬 정보량이 크다 — encoder가 PERSON에서 강하고 decoder가 ORG에서 강한 식의 분포를 읽어야 한다.

### 재현성 요건

- 테스트셋은 공개 버전 관리 (변경 시 버전 bump)
- 모델 버전·prompt 버전·regex 패턴 버전 기록
- 평가 스크립트는 결정적 (랜덤 시드 고정)
- Decoder temperature·top-p 명시

## 결정 가이드

| 조건 | 추천 |
|---|---|
| Production, 고트래픽, 저지연 요건 | **Encoder** |
| MVP / prototype, 학습 전 단계 | **Decoder** (open-weight + tool-calling) |
| 저트래픽, 희귀 도메인 엔티티 | **Decoder** |
| Encoder primary + 낮은 빈도 엔티티만 decoder 로 | **Hybrid** |
| PII 가 외부 API 경계를 넘어도 되는 환경 | 해당 전제 자체를 재검토. 본 문서 적용 밖. |

모든 decoder 경로는 **open-weight + tool-calling** 자격을 통과한 모델에 한정. Closed-weight API (Claude/GPT/Gemini) 는 PII 파이프라인 채택 대상이 아님.

최종 선택은 **본 평가 방법론으로 측정한 자기 도메인 수치** 기반으로 결정한다. 일반론적 우위 주장은 의미 없음.

## 경계 — 본 문서 범위 밖

- **구체 모델 선택**: 자격 조건을 통과한 후보 중 어느 것을 쓸지 — 모델 생태계 변화 속도가 빨라 별도 관리.
- **Closed-weight API 활용**: 본 문서의 PII-capable 정의에 해당하지 않음. 필요 시 별도 문서에서 다룸.
- **실제 벤치마크 수치**: 워크로드·데이터·하드웨어에 의존적이라 본 문서에 포함 안 함. 각 배포에서 측정 필수.

## 결론

Decoder 기반 PII 파이프라인은 encoder의 **대체재가 아니라 다른 제약 조건에서의 해법**이다. 두 접근이 공존하는 설계에서는 동일한 regex 패스를 공유하고 ②번 단계만 encoder NER 또는 decoder LLM으로 스왑하는 구조가 가능하다.

본 문서의 핵심은 **어느 쪽이 낫다는 결론이 아니라, 어떻게 측정할 것인가**다. Encoder vs decoder 선택은 측정 결과 + 운영 제약 조합으로 결정한다. 01·02 문서가 encoder 쪽 구체 설계·배포를 다뤘다면, 본 문서는 decoder 쪽 대안과 두 접근을 비교할 검증 프레임을 제공한다.
