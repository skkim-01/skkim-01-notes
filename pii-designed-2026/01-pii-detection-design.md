# 한국어 PII 탐지 및 마스킹 설계

> **Summary** — Design document for a production-oriented Korean PII
> detection and masking architecture. Centers on three decisions: a
> two-stage sequential pipeline (regex for deterministic entities →
> encoder NER for semantic entities), deterministic per-session mapping
> so the same PII value maps to the same masked token within a
> multi-turn conversation, and a fail-closed policy where NER failure
> blocks by default (optional relaxed mode still masks deterministic
> PII via regex). The body is the current design snapshot;
> implementation specifics (hosting, storage keys, audit wiring) are
> intentionally not included because they belong to the operational
> stack.
>
> **Language**: Korean · **작성일**: 2026년 4월

## 개요

본 문서는 한국어 텍스트에서 개인정보(PII)를 탐지·마스킹하는 시스템 설계문서이다.

설계의 전제는 다음과 같다.

- **운영 환경**: CPU 기반. GPU 의존성은 제거한다.
- **지연시간 요건**: 건당 수십 ms 수준. 대화형 UX가 끊기지 않아야 한다.
- **결정론성**: 동일 입력에 대해 동일 출력. 추론마다 달라지는 확률적 방식은 배제한다.
- **멀티턴 맥락**: 같은 대화 세션 안에서 동일 PII는 동일 마스킹 토큰으로 유지되어야 한다.
- **안전성**: 마스킹 실패 시 요청을 통과시키지 않는다 (fail-closed).

이 조건을 만족하는 조합으로 **regex(결정적 패턴) + 한국어 pretrained BERT/RoBERTa 계열 encoder(의미 엔티티) 2단계 순차 파이프라인 + 세션 단위 deterministic mapping + 엄격 fail-closed 정책**을 채택한다.

## 설계 원칙

### 1. Pre-LLM 마스킹

PII는 **LLM에 입력되기 전**에 마스킹한다. LLM 내부 파인튜닝으로 PII를 제거·회피하게 만드는 방식이 아니라, 입력 파이프라인 단에서 선제적으로 치환한다.

이유:

- **프로세스 격리**: 마스킹된 텍스트만 LLM 프로세스 메모리에 진입한다. 메모리 덤프, 로그 수집, 디버거 어태치 등 경로로 원본 PII가 샐 위험이 구조적으로 차단된다.
- **모델 교체 용이성**: 어떤 LLM을 쓰든 마스킹 레이어는 그대로다. OpenAI → Anthropic → 로컬 모델 이전 시 재학습이 필요하지 않다.
- **검증 가능성**: 무엇이 LLM에 들어갔는지는 마스킹 단에서 log로 남는다. Fine-tuning된 decoder가 "가끔 PII를 누락한다"는 확률적 상태와 달리, 입력 텍스트에 PII가 남아 있는지는 결정적으로 확인 가능하다.

### 2. Deterministic Mapping

동일한 PII 값은 동일한 세션 내에서 동일한 마스킹 토큰으로 치환된다.

```
"홍길동 대리님"이 세션 내 3번 등장 → 항상 같은 [PERSON_042]로 치환
다른 세션에서는 다른 토큰으로 치환될 수 있음
```

이유:

- **멀티턴 맥락 유지**: LLM이 "이전 턴의 [PERSON_042]는 이번 턴의 [PERSON_042]와 같은 인물"임을 인식해야 제대로 된 답변이 가능하다. 랜덤 마스킹은 이 맥락을 파괴한다.
- **역마스킹(unmasking) 가능**: LLM 응답에 등장한 `[PERSON_042]`를 원본 `홍길동`으로 되돌리려면 1:1 매핑이 필요하다. 양방향 매핑을 유지해야만 사용자에게 원문 흐름대로 응답을 전달할 수 있다.

세션 단위는 **대화 세션** 범위. 세션이 종료되면 매핑도 만료된다. 세션을 넘는 영구 매핑(= 사용자 단위 vault)은 별도 설계 대상이며 본 문서 범위 밖.

### 3. Fail-closed

마스킹이 실패하면 원본 텍스트를 LLM에 **통과시키지 않는다**. 이 원칙은 우선순위가 다른 모든 최적화보다 위다.

탐지는 두 단계 순차로 진행한다. 각 단계가 다른 종류의 엔티티를 담당한다.

```
1) Regex 패스 — 결정적 패턴 필터
   대상: RRN / CARD / PHONE / EMAIL / ACCOUNT
   이 단계에서 걸린 엔티티는 즉시 마스킹 토큰으로 치환.

2) NER 패스 — 의미 기반 탐지
   대상: PERSON / ADDRESS / ORG
   Regex로 이미 마스킹된 토큰은 건드리지 않음. 남은 원문에서만 semantic 엔티티 탐지.

3) Fail-closed 판정:
   - Regex 엔진 실패 (프로세스 내부이므로 거의 없음) → 차단
   - NER 서버 실패 → 정책에 따라
     · 엄격 모드 (기본): 차단. PERSON·ADDRESS 누락을 용납하지 않음
     · 완화 모드 (테넌트별 정책): 통과 + audit log.
       Regex가 결정적 PII (주민·카드·전화·이메일·계좌)는 이미 잡은 상태
   - 둘 다 실패 → 차단
   (감사 이벤트: pii.mask_fallback / security.pii_bypass_attempt)
```

차단이 false positive를 유발하더라도 PII bypass보다는 낫다는 판단. Regex는 NER의 fallback이 아니라 **결정적 엔티티의 primary detector**이며, NER은 의미 추론이 필요한 영역에서 primary다. 두 도구가 각자 자기 영역을 맡는 구조.

## 아키텍처 개요

```
사용자 입력
   ↓
[PII Masking 레이어]
   ┌─────────────────────────────────────┐
   │ ① Regex 패스                          │
   │    RRN / CARD / PHONE / EMAIL /       │
   │    ACCOUNT — 결정적 패턴 즉시 치환     │
   └─────────────────────────────────────┘
          ↓  (부분 마스킹된 텍스트)
   ┌─────────────────────────────────────┐
   │ ② NER 패스                            │
   │    PERSON / ADDRESS / ORG —           │
   │    남은 원문에서 semantic 엔티티 탐지 │
   └─────────────────────────────────────┘
          ↓
   ┌─────────────────────────────────────┐
   │ ③ Deterministic Mapping 조회/갱신     │
   └─────────────────────────────────────┘
   ↓  (완전 마스킹된 텍스트 + 세션 매핑 키)
[LLM 추론]
   ↓  (마스킹 토큰 포함 응답)
[PII Unmasking 레이어]
   - 세션 매핑 역조회
   - 스트리밍 응답의 부분 토큰 버퍼링 처리
   ↓
사용자 응답
```

네 개의 핵심 컴포넌트:

1. **Regex 탐지 모듈** — 결정적 패턴 엔티티 (RRN, CARD, PHONE, EMAIL, ACCOUNT) 의 primary detector. 프로세스 내부에서 실행되어 NER 서버 가용성과 무관하게 항상 동작. 각 패턴에는 검증 로직 동반 (주민번호 체크 숫자, 카드 Luhn 등).
2. **Encoder NER 서버** — 의미 기반 엔티티 (PERSON, ADDRESS, ORG) 의 primary detector. Go + ONNX Runtime + 한국어 BERT/RoBERTa 계열 NER 모델. 세팅 상세는 `02-pii-ner-deployment.md` 참조.
3. **Deterministic Mapping Store** — 세션별 `{원본 PII → 마스킹 토큰}` 양방향 해시. Redis 또는 메모리 캐시 기반. TTL은 세션 유지 시간과 일치.
4. **Streaming Unmask** — LLM 스트리밍 응답에서 마스킹 토큰이 토큰 경계를 걸쳐 나타나는 경우(`[PERS` + `ON_042]`)를 위한 버퍼링 상태 머신.

## Deterministic Mapping 상세

### 자료 구조

```
session:{session_id}:mapping
  forward:  홍길동       → [PERSON_042]
           010-1234-5678 → [PHONE_017]
  reverse: [PERSON_042]  → 홍길동
           [PHONE_017]   → 010-1234-5678
```

forward/reverse 양방향을 동시에 유지. 마스킹 시 forward 조회 (없으면 신규 발급), 언마스킹 시 reverse 조회.

### 토큰 발급 규칙

```
[{ENTITY_TYPE}_{COUNTER}]
  ENTITY_TYPE: PERSON, PHONE, EMAIL, ADDRESS, RRN(주민번호), ACCOUNT 등
  COUNTER: 세션 내 해당 엔티티 타입의 단조 증가 카운터
```

카운터는 세션 내 엔티티 타입별로 독립. 세션이 다르면 카운터도 독립. 이는 서로 다른 세션의 텍스트를 섞어 분석해도 토큰 충돌이 매핑 오류로 직결되지 않게 하기 위함이다.

### Entity 분류

모두 고객이 실제로 입력할 수 있는 값이므로 탐지 대상에 포함한다. 엔티티별 탐지 전략은 서로 다르다.

- **PERSON** — 인명. NER로 탐지, 조사 제외.
- **PHONE** — 전화번호. regex 우선, NER 보조.
- **EMAIL** — 이메일. regex 우선.
- **RRN** — 주민등록번호. regex 전용, 검증 숫자 체크까지.
- **ACCOUNT** — 계좌번호. regex + 은행 컨텍스트 NER.
- **CARD** — 카드번호. regex + Luhn 체크.
- **ADDRESS** — 주소. NER 전용. 한국어 주소 구조 다양성 고려.
- **ORG** — 기관·회사명. NER 전용.
  단, 공개된 상장사·공공기관·글로벌 브랜드는 마스킹이 오히려 문맥을 파괴할 수 있다
  (예: "우리 회사는 Acme다" → 마스킹 / "삼성전자 주가가..." → 유지).
  이 판단은 NER 단에서 완결되지 않으며, 조직 단위·도메인 리스트 등 정책 레이어와 연동되어야 한다.

NER 모델 학습 단계에서는 위 엔티티 전부에 대한 라벨링이 권장된다. 프로덕션에서 ② NER 패스가 regex 결과 토큰을 건드리지 않도록 제어되더라도, 학습 시점에 regex 대상 엔티티까지 라벨이 풍부하면 모델의 컨텍스트 이해도가 향상되어 PERSON·ADDRESS·ORG 탐지의 주변 문맥 해석도 정교해진다.

### Entity 등록 및 확장

위 8종은 **기본 제공(default) 엔티티 세트**이며, 시스템은 엔티티 정의를 **런타임에 등록·확장**할 수 있도록 설계된다. 엔티티 세트가 닫혀 있는 구조는 도메인·규제 변화에 대응이 어렵기 때문.

엔티티 등록 시 정의해야 할 속성:

- **Type code** — 마스킹 토큰 prefix (예: `PATIENT_ID`, `EMPL_NUM`, `CASE_NUM`)
- **탐지 전략** — `regex` / `ner` / `regex+ner` 중 선택
- **Regex 패턴** (regex 전략인 경우) — 정규식 + 선택적 검증 로직 (check digit, Luhn 등)
- **NER 라벨** (ner 전략인 경우) — 해당 엔티티 타입에 대응하는 NER 모델 출력 라벨
- **정책 메타** — 어느 테넌트·도메인에서 활성화되는지, 마스킹 강제/선택 여부

확장성이 필요한 주요 케이스:

- **도메인 특화 PII**: 의료(환자 ID, 진료번호), 금융(거래번호, 세무신고번호), 법무(사건번호) 등
- **조직별 식별자**: 사번, 프로젝트 코드, 내부 문서 번호 — 공개 PII는 아니지만 유출 시 민감한 내부 식별자
- **규제 변경 대응**: 신규 PII 유형이 법제화될 때 빠른 반영

전략별 추가 비용 차이:

- **Regex 기반 엔티티**: 정의 등록만으로 즉시 적용. 모델 재학습 불필요.
- **NER 기반 엔티티**: 학습 데이터 준비 + 모델 재학습·재배포 필요. 배포 리드 타임 있음.

"빠르게 대응해야 하는 엔티티는 regex, 의미 추론이 필요한 엔티티는 NER" 이라는 기본 원칙이 확장 시점에도 그대로 적용된다. 도메인 PII의 상당수는 결정적 포맷 (환자 ID 8자리, 세무번호 checksum 등) 을 가지므로 regex만으로 커버되는 경우가 많다.

### TTL / 만료

세션 TTL과 매핑 TTL은 동일. 세션 종료 시 매핑 키 삭제. 중간에 매핑만 살아남는 상태 금지 — LLM 응답에 있는 토큰을 역조회하지 못하면 사용자 경험이 완전히 깨진다.

## 탐지 파이프라인

### ① Regex 패스

대상 엔티티: **RRN, CARD, PHONE, EMAIL, ACCOUNT**. 모두 결정적 포맷을 가지며, 정규식 + 검증 로직으로 ground-truth 수준 탐지가 가능하다.

- **RRN**: `\d{6}-\d{7}` 패턴 + 주민등록번호 체크 숫자 검증
- **CARD**: 카드사별 자릿수 패턴 + Luhn 알고리즘 검증
- **PHONE**: 지역번호·휴대전화 패턴 + 구분자 다양성 (`-`, `.`, 공백, 없음) 커버
- **EMAIL**: RFC 5322 준수 정규식
- **ACCOUNT**: 은행별 계좌 자릿수 패턴 (은행 컨텍스트 확인은 NER 패스가 보조)

이 단계에서 걸린 엔티티는 **즉시 마스킹 토큰으로 치환**. NER 패스에게 넘길 때는 이미 `[RRN_003]` 같은 토큰이 박힌 텍스트가 전달된다.

정규식 엔진은 프로세스 내부에서 실행되므로 외부 서비스 가용성과 무관하다. 엔진 자체의 실패 가능성은 극히 낮으며, 실패 시 요청 차단.

### ② NER 패스

대상 엔티티: **PERSON, ADDRESS, ORG**. Regex로 정의할 수 없는 의미 기반 엔티티.

입력은 ① 패스 결과 (부분 마스킹된 텍스트). NER 모델은 이미 마스킹된 토큰을 건드리지 않고 남은 원문에서 semantic 엔티티만 찾는다.

- **PERSON**: 한국어 인명 인식. 조사 제외 (`홍길동님` → `홍길동`만 마스킹).
- **ADDRESS**: 한국어 주소 구조의 다양성 (도로명·지번·건물명 혼재) 고려.
- **ORG**: 기관·회사명. 정책 레이어와 연동 — 공개 상장사·공공기관·글로벌 브랜드는 마스킹 제외 가능.

NER 모델 학습 시점에는 **regex가 처리하는 엔티티까지 동시에 라벨링**해 두면 좋다 — 프로덕션에서는 ② 패스가 regex 결과를 건드리지 않도록 제어하지만, 학습 시 라벨이 풍부하면 모델의 컨텍스트 이해도가 높아진다.

### ③ Deterministic Mapping 반영

① + ② 에서 탐지된 엔티티를 세션별 매핑 스토어에 기록. 동일 값은 동일 토큰으로 재사용 (세션 내 일관성).

### Fail-closed 동작

- Regex 엔진 실패 → **차단**
- NER 서버 실패 → 정책 결정:
  - **엄격 모드 (기본)**: 차단. Semantic 엔티티 누락을 용납하지 않음.
  - **완화 모드 (테넌트별 옵트인)**: 통과 + `pii.ner_unavailable` audit log. Regex가 결정적 PII는 이미 잡은 상태이므로 유출 위험이 제한적이라는 전제 하에서만.
- 둘 다 실패 → 차단

차단은 **명시적 결정**이다. "혹시 PII가 없는 안전한 입력일 수도 있으니 통과시키자"는 선택지는 의도적으로 배제한다. 이것이 fail-closed의 정의다.

## 경계 — 본 문서 범위 밖

다음은 의도적으로 본 설계에서 제외한다.

- **운영 스택과의 통합 지점**: 호출 프로토콜, 감사 로그 이벤트 스키마, 테넌시/권한 모델 등은 각 운영 환경에 종속적이므로 별도 문서에서 다룬다.
- **전역 vault (사용자·테넌트 단위 영구 매핑)**: 세션 단위 매핑만으로는 "같은 사용자가 다른 세션에서도 같은 토큰을 쓰도록" 보장할 수 없다. 이 요건이 생기면 세션 단위 위에 영구 저장소를 얹어야 하며, 키 체계·ACL·compliance 요건이 한꺼번에 들어오므로 별도 설계가 필요하다.
- **LLM 쪽에서의 PII 누수 대응**: 사용자가 "홍길동"을 직접 입력하지 않고 "우리 팀 리더가 누구였더라?" 식으로 물었을 때 LLM이 학습된 세계 지식에서 PII를 인용하는 경우. 본 설계는 **입력 텍스트의 PII만** 다룬다. LLM 출력 필터링은 별도 레이어.

## 결론

본 설계의 핵심은 다음 세 문장으로 줄일 수 있다.

1. PII 마스킹을 모델 학습 문제가 아닌 **파이프라인 설계 문제**로 정의한다.
2. 세션 단위 **deterministic mapping**을 통해 멀티턴 맥락과 역마스킹을 동시에 해결한다.
3. **Fail-closed** 원칙으로 성능·정확도 최적화가 통과 실패로 이어지지 않음을 구조적으로 보장한다.

배포·운영 세부는 `02-pii-ner-deployment.md` 참조.
