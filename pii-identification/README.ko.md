# PII Identification

> 🇺🇸 **English version**: [README.md](./README.md)

> **기간**: 2024-04 ~ 2024-10 (pre-study 2024-04, 본편 2024-05 ~ 2024-08, deep-dive 노트는 2024-10까지 이어짐)
>
> **TL;DR** — ML/LLM 경험이 거의 없던 상태에서 2024년 5월~8월, **3개월 동안 혼자** 한국어 PII 탐지 시스템을 end-to-end로 만든 학습 기록. 8×H100 인프라 구축부터 110만 건 규모 데이터셋 만들기, DeepSpeed ZeRO-2 + LoRA로 Llama-3-8B 파인튜닝, 코사인 유사도 기반 평가, vLLM + FastAPI + Go LB 서빙까지 각 단계를 순서대로 부딪쳐가며 **시도한 것, 실패한 것, 이해한 것**을 그대로 써내려갔다. 최종 산출물은 실재한다 — 1.1M 데이터셋, 체크포인트 10개, HuggingFace private repo에 올라간 최종 머지 모델, 돌아가는 서비스. 다만 공개 벤치마크 수치는 테스트셋에 내부 고객 데이터가 포함되어 공개하지 못한다. 이 repo의 목적은 **작성 당시의 학습내용을 보존하기 위함**이라는 점이다. 나중에 알게 된 오류·오해는 본문을 조용히 고치지 않고 각 문서의 `Errata`에 별도로 남겼다.

## 한눈에 보기

| # | 단계 | 산출물 | 그 시점에 헤쳐나간 것 |
|---|---|---|---|
| 01 | GPU 인프라 | 4×H100 학습/추론 리그 | 첫 CUDA 호출에서 `Error 802: system not yet initialized`. NVLink에서 Fabric Manager가 필수 서비스인 줄 몰랐다. 포럼 뒤지고 `systemctl` 뜯어보며 원인 규명 → `cuda-drivers-fabricmanager-535` + `systemctl enable --now` + DKMS로 드라이버/커널 쌍 고정 |
| 02 | 데이터셋 | 1,102,385건 코퍼스 (1.1M 합성 + 2,297 실데이터) | GPT-4 없이 10만 건 이상 라벨링된 데이터를 어떻게 만들 것인가 (EULA 제약). 템플릿 + 슬롯 채우기 생성기(패밀리 5종 × 랜덤 슬롯) + 수작업 Freshdesk 티켓 혼합으로 해결. 이 과정에서 "디코더 SFT에서 라벨 포맷 호환성이 뭘 의미하는지" 체감 |
| 03 | 학습 | 10개 파인튜닝 체크포인트 | DeepSpeed ZeRO-2 fp16 + LoRA (r=16, α=32), Llama-3-8B / Llama-3.1-8B 베이스, 4 GPU에서 effective batch 128. 에포크 중간 OOM으로 3일치 학습 손실 → 사전 VRAM 계산기 자체 구현. 프로젝트 전체에서 가장 크게 **실패로 배운** 순간 |
| 04 | 평가 | 코사인 유사도 리포트 | AWS Titan Text Embeddings (1,536차원) + scikit-learn 코사인 유사도로 120건 hold-out 셋 평가 구축. vLLM의 Llama-3.1 `rope_scaling` 미지원을 degenerate 출력과 baseline 대비로 역추적하며 식별 |
| 05 | 서빙 | vLLM + FastAPI + Go LB 스택 | 문서 05의 Concurrency 섹션에선 문제만 제기했고 답은 한 iteration 뒤에 왔다. Go HTTP 프록시 LB가 6개 vLLM 백엔드를 round-robin + least-conn로 분산, circuit breaker(3회 실패 → 30초), 200-slot 큐, `/health` 액티브 체크, SIGTERM graceful shutdown |

## 기술적 하이라이트

### Phase 01 — GPU 인프라

[→ `01-ubuntu-22.04-h100-driver-settings/`](./01-ubuntu-22.04-h100-driver-settings/)

4×H100 신규 리그(Ubuntu 22.04.3 LTS, NVIDIA 드라이버 535.161.08, CUDA 12.1)에서 `nvidia-smi`는 정상이었으나 CUDA 초기화 시 `Error 802: system not yet initialized` 발생. 근본 원인은 **호스트 부팅 시 Fabric Manager가 실행되지 않은 것**이었다. H100 NVLink 토폴로지는 `nvidia-fabricmanager.service` 없이 CUDA 초기화를 거부하는데, 이 의존성은 드라이버 설치 성공 로그에는 드러나지 않고 첫 CUDA 호출까지 조용히 숨어 있다.

**해결 경로**:
- `apt install cuda-drivers-fabricmanager-535` + `systemctl enable --now nvidia-fabricmanager` (`enable` 단계 누락으로 재부팅 후 재발; Errata 기록).
- DKMS로 드라이버/커널 쌍을 고정해 `apt upgrade` 사이클에서도 생존.
- `nvidia-smi -pm 1` persistence 모드; `nvidia-smi topo -m`으로 NVLink 토폴로지 확인.

**이 단계에서 배운 것**: 드라이버 인스톨러가 모든 런타임 의존성을 성공 출력에 드러내지는 않는다 — `apt install`이 배포한 systemd unit이 항상 `enable` 상태인 건 아니고, `nvidia-smi`가 성공한다고 CUDA 초기화가 보장되는 것도 아니다. Error 802을 헤쳐나가는 과정에서 "fresh 설치 후 각 서비스 상태를 일일이 확인하는 습관"이 생겼고, 이후 단계에도 그대로 이어졌다.

### Phase 02 — 데이터셋 수집

[→ `02-dataset-collection/`](./02-dataset-collection/)

목표: 마스킹이 필요한 PII를 포함한 한국어 문장을 `(source_text, target_text-with-[MASK])` 페어로 **110만 건 이상** 확보 (decoder SFT용).

**접근법을 규정한 제약 조건**:
- GPT-4 EULA가 출력물을 경쟁 모델 학습에 쓰는 것을 금지 → GPT로 대량 생성 불가.
- 인코더 NER(BIO 태깅, 5,272건 별도 구축)는 디코더 SFT 포맷과 직접 호환되지 않음 → 블로커가 아니라 방법론적 인사이트로 인식.
- 10만 건 이상 스케일에서는 **human review 대역폭이 지배적 제약**. 이건 에르고노믹스가 아니라 프로세스 병목이다.

**해결책 — [`gen.py`](./02-dataset-collection/code/gen.py) 템플릿 + 슬롯 채우기**:
- 패밀리 5종 (single-name, double-name, name+phone, name+AWS resource, name+email) × 랜덤 슬롯 생성기:
  - 한국어 이름: `korean_name_generator`
  - 전화번호: 지역번호 18종 × 구분자 5종 × 10% 확률의 국가번호 prefix → 실제 포맷 엔트로피 재현
  - 이메일: 5~20자 랜덤 로컬파트 + 실제 도메인 풀
  - AWS 리소스: 약 100개 실제 서비스명 (고객 지원 티켓 도메인을 반영)
- 출력 포맷: `{"source_text": ..., "target_text": "<PII가 [MASK]로 치환된 문장>"}` jsonl.

**왜 순수 합성이 아닌 템플릿 + 실데이터 혼합인가**: 템플릿은 스케일에서 라벨 일관성을 보장한다 (`[MASK]` 위치가 템플릿에서 결정적으로 확정). 단점은 skeleton 과적합 위험 — 모델이 PII 형태가 아닌 10~20개의 문장 뼈대를 학습해버릴 수 있다. 수작업 Freshdesk 티켓 2,297건을 혼합해 분포를 실제 고객 지원 프로즈로 앵커링했고, validation 과정에서 skeleton 과적합 패턴을 완화했다.

**GPT-4 hallucination 관찰**: GPT-4 생성 샘플을 스팟 체크한 결과, 미묘하게 비문이거나 문맥이 어긋난 한국어가 무시 못 할 비율로 존재. 개별 검수 없이는 대량 학습 데이터로 신뢰 불가 — 이는 스케일 관점에서도 템플릿 경로를 택한 또 하나의 근거.

**"2~3백만 건도 부족하다"는 느낌**: Chinchilla scaling law(Hoffmann et al. 2022) 관점에서 해석 가능 — 타겟 도메인을 프리트레이닝에서 본 적 없는 베이스 모델을 태스크 데이터 양만으로 끌어올리는 데엔 구조적 한계가 있다.

### Phase 03 — 모델 학습

[→ `03-model-training/`](./03-model-training/)

**설정**: `per_device_batch=8 × grad_accum=4 × world_size=4 = 128` effective batch, LoRA `r=16, α=32, dropout=0.1`을 `q, k, v, o, gate_proj, up_proj, down_proj`에 적용, `AdamW β=(0.9, 0.95), weight_decay=0.1, lr=1e-5, linear scheduler, warmup_steps=0`. 데이터셋 크기에 따라 1~4 epoch. 에포크당 체크포인트 저장, 최근 3개 유지.

**실행**: [`train.sft.py`](./03-model-training/code/train.sft.py)를 다음 명령으로 기동

```bash
WANDB_DISABLED=true \
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 \
    deepspeed --include=localhost:4,5,6,7 --master_port 29502 train.sft.py
```

**머지 드라이버**: [`save_peft_lora.py`](./03-model-training/code/save_peft_lora.py)가 10개의 `(adapter_path, target_path)` 쌍에 대해 LoRA 어댑터를 베이스 모델에 머지하여 서빙 준비.

**본문에 회고로 기록한 이슈**:
- `total_batch_size` 튜닝 실수로 에포크 중간에 OOM 발생 — 체크포인트 없이 3일 학습 손실. 대응으로 full step 체인에서 VRAM 사용량을 사전 계산하는 메모리 계산기를 구현해 `trainer.train()` 호출 전에 OOM을 예측.
- `learning_rate` 튜닝 실수 → TensorBoard에 조기 plateau 패턴 관측. 정상 곡선과 나란히 기록해 패턴을 인식 가능하게 남김.

**사후 관찰** (2024-08 원본 본문은 그대로 두고 Appendix에 기록):
- `target_modules=['q', 'k', 'v', 'o', ...]`는 PEFT의 substring 매칭에 의존해 `q_proj`, `k_proj` 등에 맵핑된다 — Llama-3에서는 동작하지만 다른 아키텍처에서는 오매칭 위험. 이식성 관점에서 풀네임 사용이 일반적 권장.
- **Hopper에서 fp16 vs bf16**: 전 구간 fp16 + `loss_scale`/`hysteresis` 안정화. bf16은 지수 범위가 넓어 H100에서 일반적으로 선호되므로 재학습 시 기본 선택. 버그가 아닌 기술적 판단 회고로 기록.

### Phase 04 — 모델 평가

[→ `04-model-evaluation/`](./04-model-evaluation/)

**방법론**: Freshdesk 티켓 100건 + 영문 샘플 20건 (모두 학습 시점에 노출되지 않음)이 hold-out 셋. 각 후보 모델이 마스킹된 출력을 생성 → AWS Titan Text Embeddings (1,536차원)로 모델 출력과 정답 마스킹 레퍼런스를 벡터화 → scikit-learn 코사인 유사도로 거리 측정.

**선정 규칙**: `sft` postfix가 붙은 체크포인트만 최종 평가 진입. 튜닝하지 않은 `llama-3-8b` 베이스를 명시적 baseline 행으로 유지하여 절대 유사도 값의 기준을 제공.

**기술적 관찰**:
- **vLLM × Llama-3.1 `rope_scaling` 비호환**: 당시 vLLM이 Llama-3.1의 `rope_scaling` 설정을 전달하지 못해 degenerate 생성 ("문장이 제멋대로 생성"). vLLM upstream 지원 전까지 Llama-3.1 variant는 최종 평가에서 제외.
- **자동 지표 vs 육안 검수의 괴리**: 코사인 유사도 순위가 사람의 병렬 검수와 가끔 불일치. 자동 지표에 과도하게 의존하는 대신 두 신호를 함께 유지 — 회고 섹션의 주의 사항으로 기록.
- **Llama-3-8B 튜닝 없음 baseline**: 결과 표에서 이 행이 없으면 절대 유사도 점수가 튜닝 여부와 무관하게 "좋아 보인다". baseline 행이 축(axis)을 앵커링하는 역할.

### Phase 05 — 서비스 제공

[→ `05-service-deployment/`](./05-service-deployment/)

**스택**:
- **추론 엔진**: `VLLMInferencer(model_path, sampling_params)`로 vLLM 래핑.
- **API 레이어**: FastAPI ([`inf.py`](./05-service-deployment/code/inf.py))가 `/ping`, `/info`, `/invocations`, `/models/set`, `/playgrounds` 제공.
- **동시성 레이어**: Go HTTP 프록시 로드밸런서 ([`multi_inference/main.go`](./05-service-deployment/code/multi_inference/main.go))가 N개 독립 vLLM 백엔드(기본 6개)를 앞단에서 관리:
  - Round-robin + least-connection 백엔드 선택
  - Circuit breaker: 연속 3회 실패 → `CircuitOpenUntil = now + 30초`
  - 200-slot 요청 큐 + backpressure (full 시 503 반환)
  - 요청당 다른 백엔드로 최대 2회 재시도
  - 5초 간격 `/health` 액티브 체크
  - SIGINT/SIGTERM 30초 timeout graceful shutdown
  - `/lb/stats` 관측 엔드포인트 (요청 카운터, 큐 깊이, 백엔드별 circuit 상태)

**왜 in-process 큐가 아닌 프록시 LB인가**: 단일 vLLM 엔진 큐로 요청을 직렬화하면 throughput 천장을 숨길 뿐 올리지 못한다. N개 독립 엔진을 프록시 LB로 앞단에서 분산하면 모델 코드 변경 없이 수평 확장 가능하며, circuit breaker 패턴으로 한 GPU 장애가 서비스 전체를 내리지 않는다.

## 시리즈 구조

3계층 구조: **Main (01–05)**는 프로젝트 타임라인, **Appendix**는 본편을 뒷받침한 2개의 집중 deep-dive, **Notes (01–10)**는 본편 작업과 나란히 작성한 짧은 기술 노트.

### Pre-study

- **00** — [GPT-2 test](./00-gpt-2-test/) — 본편 시작 전 GPT-2 / TF 1.15 핸즈온 워밍업 (2024-04). 학습 곡선의 실제 시작점 기록.

### Main

- **01** — [Ubuntu 22.04.3 LTS H100 Driver Settings](./01-ubuntu-22.04-h100-driver-settings/)
- **02** — [개인 정보 데이터셋 수집](./02-dataset-collection/)
- **03** — [개인 정보 식별 모델 학습](./03-model-training/)
- **04** — [개인 정보 식별 모델 평가](./04-model-evaluation/)
- **05** — [개인 정보 식별 서비스 제공](./05-service-deployment/)

### Appendix

- **Appendix 01** — [llama3 모델 코드 분석](./appendix-01-llama3-code-analysis/) — Meta의 Llama-3 reference 구현 독해 노트. 파인튜닝 작업의 모델 내부 이해 기반.
- **Appendix 02** — [LiMA: Effective fine tuning with small datasets](./appendix-02-lima-small-datasets/) — unsloth 기반 SFT에서 LiMA 논문 하이퍼파라미터를 적용한 pseudo-labeling / BIO + full fine-tuning 방향 전환 제안.

### Notes

- [Note 01 — 한국어 민감 정보 필터 기초 모델 제작](./note-01-korean-pii-filter-base-model/) — 본편 시리즈 이전의 mBERT 기반 NER 기초 실험. 전체 파인튜닝 jupyter notebook 포함 ([`kr_pii_finetune_full.ipynb`](./note-01-korean-pii-filter-base-model/code/kr_pii_finetune_full.ipynb)).
- [Note 02 — Hyper-Parameters](./note-02-hyper-parameters/) — 본편에서 사용하는 `TrainingArguments` 필드 레퍼런스.
- [Note 03 — Inference + FastAPI](./note-03-inference-fastapi/) — 추론 클래스 설계 노트. 실제 필터 출력 스크린샷은 공개본에서 제거 — 모델이 개인 PII는 마스킹하지만 조직 레벨 식별자(자사명, 고객사명, 내부 프로젝트 ID)는 그대로 통과시키는 한계가 드러났기 때문. 이 한계 자체가 기록할 가치 있음.
- [Note 04 — Training metric](./note-04-training-metric/) — `TrainerCallback` + pyplot 패턴으로 학습 곡선 시각화. 언더피팅 케이스 스터디.
- [Note 05 — vLLM serving test](./note-05-vllm-serving-test/) — 벤치마크 + RoPE scaling 리그레션 노트.
- [Note 06 — termination: learning params](./note-06-termination-learning-params/) — 하이퍼파라미터 조기 종료 조건.
- [Note 07 — Transformers: Multiple GPU and parallelism](./note-07-transformers-multi-gpu-parallelism/) — DP / TP / PP / ZeRO / DDP 트레이드오프 서베이. Phase 03의 ZeRO-2 선택의 근거.
- [Note 08 — DeepSpeed](./note-08-deepspeed/) — 학습 스택의 DeepSpeed 측 심화.
- [Note 09 — Model Quantization](./note-09-model-quantization/) — AWQ / GPTQ 탐색 노트.
- [Note 10 — Vector DB Comparison](./note-10-vector-db-comparison/) — 검색 사이드 리서치 트랙의 Milvus / Qdrant / Chroma / Weaviate 스크래치패드.
- [Note 11 — PEFT / SFTTrainer / TrainResult](./note-11-peft-sfttrainer-trainresult/) — HuggingFace의 PEFT, `SFTTrainer`, `TrainResult` 파라미터 문서를 학습 스택 옆에 복사·주석한 레퍼런스. 원문 인용 위주라 대부분 영문.

## 3개월 동안 배운 것

- **순수 합성 데이터만으로는 일반화가 잘 안 된다. 소량의 실데이터 섞기가 생각보다 큰 역할을 했다.** 처음엔 "생성기 스케일업 해서 커버리지 늘리자"가 본능이었다. 수작업 Freshdesk 약 2.3K 건을 혼합한 것이 합성 데이터 10만 건을 더 넣는 것보다 출력 품질에 훨씬 크게 기여했다. 감으로만 갔으면 합성 쪽에 과투자했을 것.
- **라벨 포맷 선택의 파급 효과가 크다. 빨리 하나로 정해야 한다.** `[MASK]` 치환 기반 디코더 SFT 확정이 인코더 NER 코퍼스(5,272건)를 사실상 변환 없이 쓸 수 없게 만들었다. 데이터셋 시점엔 이 문제를 못 봤고 학습 시점에 드러났다. 다시 한다면 생성기 코드 작성 전에 라벨 포맷을 한쪽으로 수렴시켰을 것.
- **PII 탐지는 기밀 정보 redaction과 다르다.** 모델은 개인 레벨 PII(이름·전화·이메일·주소)를 처리하지만 조직 레벨 식별자(자사명, 고객사명, 내부 GCP 프로젝트 ID)는 학습 대상이 아니라 그대로 통과한다. 이 한계는 이 공개본을 준비하며 스크린샷을 재검토하다가 비로소 눈에 들어왔다. 대외 채널에 모델 출력을 연결하기 **전에** 플래깅해야 할 제약이다. Note 03에 명시적으로 문서화.
- **사후 정정은 본문 밖에 둔다.** Hopper에서의 fp16 vs bf16, LoRA `target_modules` substring matching, DDP vs ZeRO 개념 구분 — 모두 원본 작성 시점으로부터 몇 개월 뒤에야 제대로 이해한 것들이다. Appendix 혹은 Errata에 기록하고 본문은 그대로 유지.
- **Chinchilla 프레이밍이 SFT에 대한 기대를 재조정했다.** 처음엔 "태스크 데이터 더 넣으면 더 좋은 모델"이라는 가정으로 시작했다. Hoffmann et al. 논문을 읽고 내 수치를 보며 관점이 바뀌었다 — Compute-optimal은 pre-training 결과지만 SFT가 고칠 수 있는 한계 범위를 규정한다. 타겟 도메인을 못 본 베이스 모델은 SFT 토큰을 더 투입해도 구해지지 않는다. 답은 "데이터 더"가 아니라 "베이스 모델 더 나은 것"이다.

## 언어

본문 문서는 대부분 한국어 현장 기록을 원본 그대로 보존 (리포지토리 [언어 정책](../README.md#language-policy) 참조). 이 README와 각 문서의 summary 블록은 GitHub 검색·국제 리뷰어가 빠르게 탐색·스캔할 수 있도록 영문/한글 양쪽을 유지한다.
