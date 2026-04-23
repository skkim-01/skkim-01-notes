# PII NER 서버 배포 가이드 (Go + ONNX Runtime + CPU)

> **Summary** — Production deployment guide for a CPU-based Korean PII
> NER server built with Go + ONNX Runtime. Covers the architecture chain
> (HTTP → Go server → native Go tokenizer → ONNX Runtime via CGO → FP32
> encoder model), the session-pool pattern that replaces shared-session +
> mutex contention with per-goroutine isolation, tokenizer selection
> (`sugarme/tokenizer` as a pure-Go HF-compatible tokenizer so the only
> CGO boundary stays on ONNX), multi-stage Dockerfile for CGO + glibc
> builds on `debian:bullseye-slim`, CGO memory management via worker
> recycling, and monitoring points (pool usage, timeout rate, latency
> p95/p99, RSS, GC pause, restart count). Notable for the session-pool
> poisoning-prevention policy — panic-ed sessions are dropped rather
> than returned to the pool, avoiding repeated panics on a corrupt
> session. The design decisions in this doc pair with `01-pii-detection-design.md`.
>
> **Language**: Korean · **작성일**: 2026년 4월

## 1. 개요

본 문서는 한국어 PII NER 모델을 **CPU 환경에서 프로덕션으로 운영**하기 위한 배포 가이드를 정의한다.

설계 근거와 상위 아키텍처는 `01-pii-detection-design.md` 참조. 본 문서는 **구현·운영 레벨의 결정**만 다룬다.

## 2. 아키텍처

```
[HTTP 요청]
   ↓
[PII NER Server (Go)]
   ↓
[Tokenizer (Go Native)]
   ↓
[ONNX Runtime (CGO)]
   ↓
[FP32 Encoder Model]
```

단일 Go 바이너리가 HTTP 서버, 토큰화, ONNX 추론을 모두 처리한다. 외부 CGO 의존성은 ONNX Runtime 하나로 제한한다.

## 3. 모델 선택

한국어 BERT/RoBERTa 계열 pretrained 모델에 BIO 태깅을 위한 토큰 분류 헤드를 올린 구조를 사용한다. 구체적 모델명·학습 하이퍼파라미터는 요건에 따라 달라지므로 본 문서의 범위 밖. 공통 조건:

- HuggingFace `transformers` 호환 구조
- Token classification head
- 엔티티 타입: PERSON, PHONE, EMAIL, RRN, ADDRESS 등 (`01-pii-detection-design.md` §Entity 분류 참조)
- FP32 가중치 (양자화 이슈는 §8 참조)

## 4. ONNX 변환

PyTorch 모델을 ONNX로 export 한다. 표준 `torch.onnx.export` 흐름을 따르며, 입력 shape는 `(batch, seq_len)` dynamic axis 처리. opset version은 런타임과 맞춰 결정.

변환 검증 체크리스트:

- PyTorch 출력과 ONNX 출력의 logits 수치 일치 (tolerance 1e-4 이하)
- `seq_len`이 가변일 때도 정상 추론
- tokenizer vocab과 모델 input_ids의 정합성

## 5. ONNX Runtime (Go)

```go
opts := onnxruntime.NewSessionOptions()
opts.SetIntraOpNumThreads(1)

session, err := onnxruntime.NewSessionWithOptions(
    "model.onnx",
    opts,
)
```

`IntraOpNumThreads=1`이 핵심이다. ONNX 내부 병렬성을 끄고, 대신 **Session Pool 레벨에서 병렬 실행**을 관리한다 (§7 참조).

## 6. Tokenizer

### 6.1 라이브러리

```
github.com/sugarme/tokenizer
```

### 6.2 선택 이유

- HuggingFace tokenizer 호환 (동일한 vocab·pre-tokenization 규칙)
- **Pure Go 구현** — CGO 미사용
- offset_mapping 지원 — 원본 텍스트 위치로 역매핑 가능 (마스킹 결과 적용에 필수)

### 6.3 설계 의미

ONNX Runtime 외 **추가 CGO 없음**. 이는:

- 메모리 안정성 향상 (CGO 경계가 하나면 trace 가능한 failure 지점이 줄어든다)
- 배포 단순화 (추가 라이브러리 설치·링크 불필요)
- 크로스컴파일 가능성 확대

## 7. 동시성 제어 — Session Pool

### 7.1 설계 목적

ONNX Runtime + CGO 환경에서 thread-safety와 성능을 동시에 확보하기 위해, **단일 session 공유 + mutex** 대신 **session pool** 패턴을 적용한다.

목표:

- Thread-safety 이슈 원천 차단
- Mutex 없는 병렬 처리 (lock-free)
- CPU 자원의 효율적 활용
- 과도한 동시 실행으로 인한 thrashing 방지

### 7.2 구조

```go
var sessionPool chan *onnxruntime.Session

func InitSessionPool(modelPath string, poolSize int) error {
    sessionPool = make(chan *onnxruntime.Session, poolSize)

    for i := 0; i < poolSize; i++ {
        opts := onnxruntime.NewSessionOptions()
        opts.SetIntraOpNumThreads(1)

        session, err := onnxruntime.NewSessionWithOptions(
            modelPath,
            opts,
        )
        if err != nil {
            return err
        }

        sessionPool <- session
    }

    return nil
}
```

### 7.3 추론 실행 — concurrency-safe

```go
func DetectSafe(input Input) (Output, error) {
    select {
    case s := <-sessionPool:
        defer func() {
            if r := recover(); r != nil {
                // 손상된 session은 pool에 반환하지 않고 폐기
                panic(r)
            }
            sessionPool <- s
        }()

        return DetectWithSession(s, input), nil

    case <-time.After(200 * time.Millisecond):
        return Output{}, errors.New("timeout: no available session")
    }
}
```

### 7.4 설계 특징

**Thread-safety 보장**
- 각 goroutine이 독립적인 session 사용
- shared state 없음
- mutex 불필요

**True parallelism**
- poolSize 만큼 병렬 실행
- session contention 없음

**Backpressure 제어**
- channel 기반 blocking
- 과도한 요청 시 대기 또는 timeout

**CGO 안정성 확보**
- session 단위 isolation
- ONNX 내부 충돌 리스크 감소

### 7.5 Session 생성 전략

Session 생성은 고비용 (그래프 최적화 포함). 반드시 **애플리케이션 시작 시 pre-warm** 수행.

```
금지: 요청 처리 중 session 생성
필수: 초기화 단계에서 전체 session 생성
```

### 7.6 Pool size 결정

```
poolSize ≠ CPU 코어 수
```

권장 출발점:

```go
poolSize := runtime.NumCPU() / 2
// 또는
const poolSize = 4
```

고려할 요소:

- ONNX 내부 연산 (IntraOp=1 이라도 일부 연산자는 내부 병렬성 가짐)
- Tokenizer CPU 사용
- Go runtime 스케줄링 부담

과도한 poolSize는 오히려 성능 저하를 유발한다. 측정 기반으로 튜닝 필요.

### 7.7 메모리 구조

Session pool의 메모리 사용은 직관과 어긋난다.

**잘못된 가정**

```
model_size × poolSize = 총 메모리
```

**실제 구조**

```
[공유 메모리 영역]
  - 모델 weights (mmap 기반 공유)

[Session 별 영역]
  - execution context
  - intermediate buffers
  - graph state
```

**계산식**

```
총 메모리 ≈ model_size + (session_overhead × poolSize)
```

모델 weights는 OS 레벨에서 공유되므로 session 수에 비례 증가하지 않는다. Session 단위로 증가하는 것은 context + buffer.

### 7.8 메모리 설계 예시

```
모델 크기: 300MB
Session overhead: 약 50~150MB

총 메모리 ≈ 300MB + (100MB × 4) = 약 700MB
```

운영 시 주의:

- Docker memory limit 설정 필수
- OOM 방지를 위한 headroom 확보

### 7.9 Timeout

Session 부족 시 무한 대기 가능성. Channel read에 timeout 부여:

```go
case <-time.After(200 * time.Millisecond):
    return error
```

### 7.10 Session Poisoning 방지

ONNX Runtime (CGO) 내부 오류로 특정 session의 상태가 손상(corruption)될 가능성이 존재한다. 손상된 session을 재사용하면 **이후 요청에서도 연속 panic**이 발생하는 "session poisoning" 문제가 생긴다.

정책:

- panic 발생 시 해당 session은 pool에 반환하지 않고 **폐기**
- 정상 완료된 session만 pool에 반환

```go
defer func() {
    if r := recover(); r != nil {
        // 손상된 session 폐기 (pool에 반환하지 않음)

        // 선택적 복구 전략
        go func() {
            newSession := mustCreateSession()
            sessionPool <- newSession
        }()

        panic(r)
    }

    sessionPool <- s
}()
```

### 7.11 모니터링 포인트

- `sessionPool` 사용률 (대기 중 session 수)
- timeout 발생률
- latency p95 / p99
- goroutine 수

### 7.12 금지 패턴

**전역 mutex**

```go
mu.Lock() // 병렬성 붕괴
```

**무제한 goroutine**

```go
go Detect() // CPU thrashing
```

**동적 session 생성**

```go
NewSession() // per request → latency 급증, 시스템 불안정
```

### 7.13 핵심 요약

- Session pool은 선택이 아닌 필수 구조
- Mutex 제거
- Pre-warm 필수
- mmap 기반 메모리 구조 이해 필요
- poolSize는 반드시 튜닝 (기본값 맹신 금지)

### 7.14 결론

Session pool은 성능 최적화가 아니다. ONNX Runtime 기반 시스템의 **안정성과 예측 가능한 성능을 보장하는 핵심 아키텍처**다.

## 8. 정밀도 전략

- **FP32 기본** — 정확도 최우선. CPU 환경에서 FP32가 표준
- **FP16 조건부** — ARM CPU 또는 지원 환경에서만 고려. 정확도 하락 측정 필수
- **INT8 금지** — PII 탐지 정확도에 심각한 영향. 특히 주민번호·전화 같은 구조적 패턴은 양자화에 민감

## 9. 후처리

NER 모델 출력은 BIO 태그 시퀀스. 다음 단계 필요:

- BIO span 병합 (`B-PERSON` + `I-PERSON` → 하나의 PERSON span)
- offset_mapping을 이용해 원본 텍스트 위치 복원
- 엔티티 타입별 후처리 (예: PHONE은 숫자 이외 제거, RRN은 검증 체크섬)
- 중첩 엔티티 처리 (inside-outside-beginning만으로 커버 안 되는 경우 룰 기반)

## 10. Docker — 멀티스테이지

### 10.1 Build stage

```dockerfile
FROM golang:1.21 AS builder

WORKDIR /app

# 빌드 시점 CGO 의존성을 위한 ONNX Runtime 설치
RUN apt-get update && apt-get install -y wget \
 && wget https://github.com/microsoft/onnxruntime/releases/download/v1.17.0/onnxruntime-linux-x64-1.17.0.tgz \
 && tar -xzf onnxruntime-linux-x64-1.17.0.tgz \
 && mv onnxruntime-linux-x64-1.17.0 /opt/onnxruntime \
 && rm -rf /var/lib/apt/lists/*

COPY . .

# CGO 활성화 및 링커 플래그 설정 후 빌드
RUN CGO_ENABLED=1 \
    CGO_CFLAGS="-I/opt/onnxruntime/include" \
    CGO_LDFLAGS="-L/opt/onnxruntime/lib" \
    go build -o server
```

### 10.2 Runtime stage

```dockerfile
FROM debian:bullseye-slim

WORKDIR /app

# 빌드 스테이지에서 라이브러리 통째로 복사
COPY --from=builder /opt/onnxruntime /opt/onnxruntime
ENV LD_LIBRARY_PATH=/opt/onnxruntime/lib:$LD_LIBRARY_PATH

# 컴파일된 바이너리 복사
COPY --from=builder /app/server .

CMD ["./server"]
```

### 10.3 설계 원칙

- 빌드/런타임 분리 (이미지 크기 최소화)
- 최소 이미지 구성
- **glibc 기반 OS 사용 — Alpine 금지** (ONNX Runtime은 musl과 호환되지 않음)

## 11. CGO 메모리 관리

### 11.1 영향 범위

- ONNX Runtime — CGO 경계. 관리 대상
- Tokenizer — pure Go. 영향 없음

### 11.2 대응 전략

**Worker recycling**
- 일정 요청 수 처리 후 프로세스 재시작
- 장시간 운영 시 CGO 영역에 누적되는 allocation 해소

**Memory limit**
- 컨테이너 memory limit 설정
- OOM 조기 감지 + 재시작으로 복구

**Session singleton (within pool)**
- Pool 내 session은 생성 후 끝까지 재사용 (poisoning 시만 폐기)
- 동적 생성 금지 (§7.12)

## 12. 모니터링

운영 중 추적할 지표:

- RSS memory
- GC pause
- latency p99
- restart count
- session pool utilization (§7.11)
- timeout rate

이 지표 중 하나라도 비정상 추세를 보이면 pool size, worker recycling 주기, memory limit 재조정 필요.

## 13. 핵심 구현 원칙

1. ONNX 변환은 검증된 export 흐름 사용, 수치 일치 검증 필수
2. `IntraOpNumThreads = 1` + session pool이 기본 조합
3. Tokenizer는 Go native 포팅 라이브러리만 사용 (CGO 확대 금지)
4. Docker는 멀티스테이지 + glibc 기반
5. CGO 메모리는 운영 전략으로 제어 (worker recycling + memory limit)
6. Session poisoning 대응은 설계 시점부터 포함 (사후 추가 어려움)

## 14. 본 문서의 경계

본 가이드는 **NER 서버 자체의 배포**까지 다룬다. 다음은 범위 밖:

- 세션별 deterministic mapping 저장소 (Redis 또는 대체 스토리지의 키 설계·ACL·TTL)
- 상위 레이어와의 통합 프로토콜 (HTTP API 스펙, 인증, 요청 rate limit)
- 감사 로그 이벤트 스키마
- 여러 NER 서버 인스턴스의 로드 밸런싱 / failover

이들은 운영 환경에 종속적이므로 각 배포 맥락에 맞춰 별도 문서화한다. 본 문서는 **단일 NER 서버가 안정적으로 돌아가기 위한 최소 조건**에 집중한다.
