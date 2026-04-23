# Transformers: Multiple GPU and parallelism

> **Summary** — Methodology log and retrospective for multi-GPU training
> strategies available via the HuggingFace Transformers library, framing
> the PII-identification series' eventual DeepSpeed ZeRO-2 + 4×H100
> choice. Surveys the parallelism taxonomy (DP, TP, PP, ZeRO, DDP),
> floating-point formats relevant to training (fp32, bf16, fp16) and the
> mixed-precision trick, and lays out three scalability cases — single
> GPU, model-doesn't-fit, largest-layer-doesn't-fit — mapping each to the
> preferred parallelism strategy. Concludes by focusing on ZeRO
> (ZeRO-DP + ZeRO-R, stages 1–3) because, unlike TP/PP, it requires no
> changes to the model code. The body is preserved as originally written;
> an `Errata` section at the bottom records factual reversals and
> imprecise statements found in later review.
>
> **Language**: Korean · **작성일**: 2024년 7월

## 참고자료

transformers parallelism

<https://huggingface.co/docs/transformers/v4.15.0/parallelism>

<https://huggingface.co/docs/transformers/main/en/perf_train_gpu_many>

ZeRO

<https://arxiv.org/abs/1910.02054>

bf16

<https://arxiv.org/abs/1905.12322>

mixed precision training

<https://arxiv.org/abs/1710.03740>

## Purpose

모델 학습 과정에서 단일 GPU를 사용하여 학습하는 속도가 느리거나, 모델 weight가 너무 커서 단일 GPU에서 수행 할 수 없는 경우 다중 GPU를 사용한 학습을 하는 방안을 고려 할 수 있다.

단일 GPU에서 멀티 GPU로 전환하기 위하여 모델 또는 학습 파이프라인의 변경이 필연적이다. 그리고 변경 방법에 대한 정답은 없으며 상황에 맞게 선택하면 된다.

## Prerequisite

### Concept of Parallelism

병렬 처리는 부족한 gpu 자원을 최대한 활용 할 수 있는 방법을 이야기하며, DP, TP, PP, ZeRO, DDP에 대한 간략한 소개를 한다.

DP: 전체 데이터를 동일하게 복제하여 배포, 연산 마지막에 동기화

TP: 텐서를 분할하여 지정된 GPU에 분배. 연산 마지막에 동기화

PP: 모델을 수직 레이어로 구분하여 GPU에 분배. 개별 GPU는 파이프라인 단계만 처리

ZeRO: TP와 유사하지만 순전파 역전파 계산 시 텐서 전체를 병합. 모델 코드 수정 불필요

DDP: ZeRO의 다른 구현에 사용하는 이름

![](./assets/media/image4.png)

### Floating point

일반적으로 실수를 표현하기 위하여 float(floating point, 부동소수점) 데이터 타입을 사용한다.

float는 아래 fp32와 정확히 일치하며, 부호 | 지수부 | 가수부로 구분 가능하다.

float 표준에 따르면 표현 할 수 있는 범위는 7자리 정수로 제한된다. 이걸 개선하는 방법은 몇가지가 있는데, 여기서 할 이야기는 아니고.

fp32: 1-sign bit | 8 exponent-bit | 23 mantissa-bit

bf16: 1-sign bit | 8 exponent-bit | 7 mantissa-bit

fp16: 1-sign bit | 5 exponent-bit | 10 mantissa-bit

부동소수점의 처리 방식에 따라 학습 및 추론의 성능에 영향을 미친다.

머신 러닝 학습에서는 bf16을 많이 사용한다고 한다.

fp32의 경우 정밀도가 올라가지만, 가중치에 32비트를 사용하기 때문에 대규모 학습에 필요한 리소스가 기하급수적으로 늘어난다.

그래서 그 대안으로 bf16을 이용하여 학습한다. 약 50%의 메모리 사용량이 절감된다고 한다.

fp16은 bf16보다 정확도가 더 떨어지는 경향이 있어 학습이 아닌 추론에 더 많이 사용한다고 한다.

상세한 이유는 찾아봐야 할 듯 하다.

fp32와 bf16을 혼합한 mixed precision training 기법도 있는데, 간단하게 요약하면 fp32 가중치를 저장하지만, 학습하는 과정에서는 bf16으로 가중치를 쌓아나가다가 중간에 한번씩 fp32 가중치에 더해준다고 한다.

자세한건 공부해야한다.

중요한 것은 부동소수점 처리 방법에 따라 모델에 필요한 vRam 크기가 달라지며, 하나의 GPU로 사용 할 수 있는 메모리의 크기를 예측 할 수 있다는 점이 중요하다.

## Scalability strategy

확장성 전략은 모델 훈련에 필요한 vRam의 크기를 추정을 시작으로 계획한다.

모델의 파라미터 크기, 학습 배치 사이즈, 그라디언트 누적 스텝의 수, 부동 소수점 처리 방법 등으로 학습에 필요한 메모리의 크기가 결정된다.

모델과 하이퍼파라미터에 따른 GPU 사용 방식을 결정한다.

### Case 1. 단일 GPU

1.  DDP - Distributed DataParallel

2.  ZeRO - Zero Redundancy Optimizer

### Case 2. 단일 GPU에 맞지 않음

1.  PipelineParallel (PP)

2.  ZeRO

3.  TensorParallel (TP)

### Case 3. 모델의 가장 큰 레이어가 단일 GPU에 맞지 않음 (사례 2보다 더 큰 모델)

1.  TP - PP는 대규모 레이어를 수용하기 어렵다

2.  ZeRO

PP, TP를 이용한 병렬 처리는 모델 코드의 변경이 필요하다. (fairscale, torch 등)

TP의 경우, 하나의 mother gpu가 나머지 gpu의 연산 결과를 처리하는 과정이 필요하다.

원본 데이터를 복제하는 과정에서 gpu간 데이터 교환이 5회 필요하다.

![](./assets/media/image7.png)

ZeRO 사용 시 모델 코드의 변경은 불필요하다.

따라서, ZeRO에 집중한다.

## ZeRO: Memory Optimizations Toward Training Trillion Parameter Models

마이크로소프트가 2019년 발표한 논문으로 효율적인 분산 처리를 위한 메모리 최적화를 설명하는 논문이다.

<https://arxiv.org/abs/1910.02054>

![](./assets/media/image3.png)

ZeRO의 핵심은 ZeRO-DP, ZeRO-R이다.

### ZeRO-DP

데이터를 병렬로 처리하는 방법이다.

![](./assets/media/image6.png)

### ZeRO-R

메모리를 효과적으로 관리하는 방법이다.

![](./assets/media/image9.png)

### Stage

![](./assets/media/image1.png)

![](./assets/media/image10.png)

![](./assets/media/image2.png)

![](./assets/media/image8.png)

![](./assets/media/image5.png)

---

## Errata (보완 사항, 본문 미반영)

- **DDP에 대한 설명이 부정확함** — "DDP: ZeRO의 다른 구현에 사용하는 이름" 은 사실과 다르다. DDP(`torch.nn.parallel.DistributedDataParallel`) 는 PyTorch가 제공하는 표준 데이터 병렬 구현으로, 각 프로세스가 모델 전체를 복제하고 그라디언트를 all-reduce 로 동기화한다. ZeRO(DeepSpeed/FairScale) 는 옵티마이저 상태·그라디언트·파라미터 샤딩으로 메모리 중복을 제거하는 별개 기법이며, 단계(Stage 1/2/3)에 따라 DDP 대비 추가 메모리 절감을 제공한다. *작성 당시 학습 단계에서의 개념 혼동이며, 본문은 그 상태를 보존.*
- **fp32 precision 범위 서술의 의미가 모호함** — "float 표준에 따르면 표현 할 수 있는 범위는 7자리 정수로 제한된다" 는 표현은 표현 범위(range) 와 유효 자릿수(significant digits) 를 혼동할 수 있다. fp32 의 경우 유효 십진 자릿수가 약 7자리(≈7.22) 이지만 표현 가능한 지수 범위는 ±10^38 수준이다. 정확히는 "유효 정밀도가 약 7 십진 자리" 가 맞다.
- **TP all-reduce 횟수 5회 주장의 출처 불명** — "원본 데이터를 복제하는 과정에서 gpu간 데이터 교환이 5회 필요하다" 는 서술은 transformer block 당 TP 통신 횟수(일반적으로 순전파 2회 + 역전파 2회 = 4회 all-reduce, Megatron-LM 기준) 와 다르다. 5회로 서술한 참조 자료가 있다면 근거를 명시하는 편이 좋다. *작성 당시 학습 단계에서의 오해로 판단되며, 본문은 그 상태를 보존.*