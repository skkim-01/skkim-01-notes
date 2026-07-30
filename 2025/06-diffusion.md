# Diffusion 알고리즘

> 논문: <https://arxiv.org/pdf/2006.11239>
> 구현 코드 (TensorFlow): <https://github.com/hojonathanho/diffusion>

Diffusion 모델은 확산 확률 모델(diffusion probabilistic models)로, 고품질 이미지 합성 결과를 생성한다.

이 모델은 점진적 손실 압축 방식(progressive lossy decompression)을 지원하며, 이는 자동회귀 디코딩(autoregressive decoding)의 일반화로 해석할 수 있다.

## Introduction 핵심

### 1. Diffusion Model = Parameterized Markov Chain

- 확산 모델은 마르코프 체인 구조를 가진 모델
- 각 단계의 상태 `xt`는 바로 이전 상태 `xt-1`에만 의존

### 2. Variational Inference로 학습

- 모델이 최종적으로 데이터 분포와 일치하는 샘플을 생성하도록 학습
- 학습 과정에서 **확률적 전이(transition)**를 파라미터화

### 3. Forward Diffusion Process

- 데이터에 점진적으로 노이즈를 추가하는 마르코프 체인
- 샘플링 방향과 반대로 진행 → 원본 신호가 점점 사라짐

### 4. Reverse Diffusion Process (Sampling)

- 학습된 전이를 사용하여 노이즈 이미지를 원본 이미지로 복원
- 작은 가우시안 노이즈를 사용하는 경우, 샘플링도 조건부 가우시안으로 모델링 가능 → 신경망 구조 단순화

## Forward Process

- 원본 이미지에 노이즈를 추가하는 과정
- 매 단계 t마다 작은 가우시안 노이즈 `bt`를 더함
- T 단계를 지나면 이미지가 거의 완전히 노이즈화
- 이 전체 단계는 마르코프 체인 구조로 만들어짐

![](./assets/media/image20.png)

## Reverse Process

- Forward에서 노이즈를 추가한 과정을 역으로 학습하여 이미지를 생성
- 모델이 학습한 가우시안 전이 확률 사용
- 노이즈 이미지로부터 단계별로 노이즈를 제거하여 원본 이미지 복원

![](./assets/media/image6.png)

## Training

- Negative log likelihood에 대한 variational bound 최적화
- Forward에서 정의한 마르코프 체인의 Reverse 과정을 비교하여 학습
- 학습 목표는 Reverse 과정이 최대한 Forward와 유사하도록
- 사실상 사후결과 `P(x0|xt)`의 근사치를 계산하는 것
- Forward(likelihood), Reverse(posterior) 비교

![](./assets/media/image3.png)

## Sampling

- Forward 과정에서 임의 시점 t에서 `xt`를 closed form으로 샘플링
- Forward, Reverse 둘 다 가우시안
  - Monte Carlo 추정이 아니므로 샘플링에 의존하지 않고 수식으로 정확한 계산

![](./assets/media/image7.png)

## KL Divergence

- Reverse 학습 결과를 Forward 과정과 유사한지 계산하는 방법
- KL divergence로 두 확률 분포를 비교
- Rao-Blackwellization 방식
  - 샘플링 없이 정확한 계산이 가능하여 분산 감소 및 안정성 향상

![](./assets/media/image17.png)




