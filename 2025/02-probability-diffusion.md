# 확률 모델 — Bayes에서 Diffusion까지

> **Summary** — Concept notes tracing a probability-model lineage from
> Bayes' theorem through Markov chains to Diffusion. The three sections
> connect explicitly: Bayesian inversion underpins the backward direction
> of conditional probabilities and is derived from the two conditional
> probability definitions, with the evidence term computed by the law of
> total probability. Markov chains structure step-by-step state
> transitions through a row-stochastic transition matrix, with the
> stationary distribution defined as πP = π and distinguished from the
> limiting distribution it becomes only under irreducibility and
> aperiodicity. DDPM (Ho et al. 2020) combines the two — a first-order
> Markov forward process with noise schedule β_t (linear in the original
> paper, cosine in Nichol & Dhariwal 2021), closed-form sampling at an
> arbitrary timestep t, and a learnable reverse process (U-Net fed a
> sinusoidal time embedding, with variance held fixed in the original
> paper) that approximates the per-step posterior q(x_{t-1} | x_t, x_0).
> The variational bound decomposes into KL terms with closed-form
> posteriors; the objective actually optimized is the simplified
> ε-prediction loss L_simple. A short Extensions section notes the
> post-DDPM lineage (DDIM, score-based generative modeling, latent
> diffusion).
>
> **Language**: Korean · **작성일**: 2025년

## 목차

1. [베이즈 정리](#1-베이즈-정리)
2. [마르코프 체인](#2-마르코프-체인)
3. [Diffusion](#3-diffusion)

---

## 1. 베이즈 정리

베이즈 정리는 불확실한 상황에서 의사 결정 문제를 수학적으로 계산할 때 사용.
임의의 두 사건에 대해 성립하는 조건부 확률의 역산 공식.
사건 B를 관찰한 뒤 사건 A의 확률을 사전확률, 우도, 증거를 통해 갱신.

- $P(A)$: 사전확률 (Prior). 사건 B가 발생하기 전에 가지고 있던 사건 A의 확률.
- 사건 B가 발생하면 이 정보를 반영. 사건 A의 확률은 $P(A|B)$로 변함 — 사후확률(Posterior).

A 사건의 사후확률 계산:

$$P(A|B) = \frac{P(B|A) \, P(A)}{P(B)}$$

- $P(B|A)$: 사건 A가 발생한 경우 사건 B의 확률 (Likelihood)
- $P(B)$: 정규화 상수 또는 증거 (Evidence)

### 공식의 도출

별도의 공리가 아님. 조건부 확률 정의 두 개에서 바로 나옴.

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}, \qquad P(B \mid A) = \frac{P(A \cap B)}{P(A)}$$

양쪽 모두 $P(A \cap B)$ 를 품고 있음.
두 번째 식을 $P(A \cap B) = P(B \mid A) \, P(A)$ 로 정리. 첫 번째 식에 대입하면 베이즈 정리.

### Evidence의 계산

$P(B)$ 는 관찰만으로 주어지는 값이 아님. 전확률 정리로 계산.

$$P(B) = \sum_{A} P(B \mid A) \, P(A)$$

가능한 모든 A에 대해 "A가 일어나고 그 아래에서 B가 일어날 확률"을 합산한 값.
분모가 이렇게 풀리기 때문에 사후확률이 0과 1 사이로 정규화됨.

### 예시 및 Diffusion과의 연결

깨끗한 사진 A에 노이즈 n이 추가되어 노이즈 사진 B가 생성됐다고 가정.
노이즈 사진 B를 관찰. 원래 사진 A를 추정하는 과정에 베이즈 정리 적용.

- $P(A)$: 이미지 공간에 깨끗한 사진이 존재할 확률. 실제 생성 모델에서는 **학습 데이터의 분포(데이터셋)** 자체가 Prior 역할.
- $P(B|A)$: 깨끗한 사진에서 특정 노이즈 사진이 생성될 확률.
- $P(A|B)$: 노이즈 사진을 관찰했을 때 원본이 깨끗한 사진일 확률.

이 조건부 확률 갱신 논리가 마르코프 체인의 전이 확률(Transition Probability) 구성 원리로 연결.

다만 마르코프 체인에 베이즈를 얹으면 역방향 추론이 저절로 풀린다는 뜻은 아님.
일반적인 마르코프 체인의 backward inference는 forward-backward 알고리즘(HMM 등) 같은 별도 절차가 필요.
Diffusion의 reverse posterior $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$ 가 closed form으로 떨어지는 것은 forward process가 **가우시안 + 마르코프**라는 특수 구조를 갖기 때문.
이 조건이 갖춰진 위에서 Diffusion의 Reverse process가 성립.

---

## 2. 마르코프 체인

다음 상태가 오직 현재 상태에만 의존. 과거 상태에는 영향받지 않는 확률 과정.
여기서는 과거 1단계 전 상태에만 의존하는 **1차(first-order) 마르코프 체인**을 다룸.

### 수식 표현

시간에 따른 상태 변화를 확률변수 $X$로 표현. 무기억성(Memorylessness)은 다음 수식과 같음.

$$P(X_{n+1} = x_{n+1} \mid X_n = x_n, X_{n-1} = x_{n-1}, \dots, X_0 = x_0) = P(X_{n+1} = x_{n+1} \mid X_n = x_n)$$

현재 상태 $X_n$을 $i$, 다음 상태 $X_{n+1}$을 $j$로 표기. 전이 확률은 $p_{ij} = P(X_{n+1} = j \mid X_n = i)$.

### 전이 확률 행렬

상태 개수를 $N$이라 할 때 전이 확률을 $N \times N$ 행렬로 묶은 것.

$$P = \begin{pmatrix} p_{11} & p_{12} & \cdots & p_{1N} \\ p_{21} & p_{22} & \cdots & p_{2N} \\ \vdots & \vdots & \ddots & \vdots \\ p_{N1} & p_{N2} & \cdots & p_{NN} \end{pmatrix}$$

각 행은 하나의 현재 상태에서 갈 수 있는 모든 다음 상태의 확률.
따라서 행마다 합이 1 — $\sum_j p_{ij} = 1$.
이 조건을 만족하는 행렬을 **stochastic matrix**라 함. 마르코프 체인의 형식적 정의에 들어가는 조건.

용어 구분: 엄밀하게는 이산 상태 공간이면 Markov chain, 연속 상태 공간이면 Markov process.
Diffusion의 $\mathbf{x}_t$ 는 실수 벡터라 후자에 해당. 이 노트에서는 관례를 따라 체인으로 표기.

### 정상 분포 (Stationary Distribution)

$\pi P = \pi$ 를 만족하는 분포 $\pi$.
이 분포에서 출발하면 한 단계 전이 후에도 같은 분포가 유지됨. 자기일치 분포.

극한 분포(limiting distribution)와 구분 필요.
극한 분포는 $\lim_{n \to \infty} P(X_n = j)$ 가 한 점으로 수렴한 결과.
모든 극한 분포는 정상 분포. 역은 성립하지 않음.
정상 분포가 극한 분포가 되려면 **기약성(irreducibility)** 과 **비주기성(aperiodicity)** 등의 조건이 추가로 필요.

Diffusion 모델의 Forward process는 $T$가 커질수록 원본 데이터 파괴.
최종적으로 **표준 가우시안(Standard Gaussian) 분포**로 수렴. 이것이 해당 마르코프 체인의 정상 분포.
단 이 수렴이 무조건 보장되지는 않음. 노이즈 스케줄 $\beta_t$ 가 적절한 조건을 만족할 때 성립.

### 응용 예시 및 Diffusion으로의 확장

깨끗한 이미지 $x_0$에 노이즈를 점진적으로 추가. 그리고 다시 제거.
이 전 과정을 마르코프 체인 구조로 표현 가능.

```
Forward process:  x0 → x1 → x2 → x3 → ... → xT
Reverse process:  xT → xT-1 → xT-2 → ... → x0
```

Forward process는 수식에 따라 노이즈를 추가하는 방향.
Reverse process는 노이즈를 제거하는 방향.
**이 역방향(Reverse) 전이 확률을 신경망으로 근사해 학습하는 것**이 Diffusion 모델의 핵심.

---

## 3. Diffusion

확산 확률 모델(Diffusion Probabilistic Models). 고품질 이미지 합성 결과 생성.

점진적 손실 압축 방식(progressive lossy decompression) 지원.
한 차원씩 순차 생성하는 자동회귀(Autoregressive) 모델과 다름. 모든 차원을 한 번에 처리.
노이즈로부터 전체 구조를 점진적으로 복원. 자동회귀 디코딩의 일반화 모델로 해석 가능.

**일반화로 읽히는 이유**: 자동회귀 모델도 차원 축을 따라 한 칸씩 진행하는 마르코프 체인으로 볼 수 있음.
이미 생성한 차원에 조건을 걸어 다음 차원을 만드는 구조.
Diffusion은 진행 축이 차원이 아니라 노이즈 수준. 매 단계 모든 차원을 함께 다루되 조금씩 정제.
같은 순차 생성 틀에서 진행 축만 바꾼 형태라 일반화로 해석됨.

### 핵심 개념: 비대칭적 마르코프 체인

Diffusion 모델의 두 과정은 비대칭적.
- **Forward Process**: 학습 불필요. Hand-designed 과정. 고정된 분산의 가우시안 노이즈를 점진적으로 추가.
- **Reverse Process**: 학습 가능(Learnable) 과정. 노이즈 제거 방향의 평균과 분산 예측. 주로 U-Net 구조 기반 신경망 사용.

### Forward Process

원본 데이터에 노이즈를 점진적으로 추가하는 1차 마르코프 체인.
매 단계 $t$마다 노이즈 스케줄 $\beta_t$ 적용. 가우시안 노이즈 추가.

$$q(\mathbf{x}_{1:T} \mid \mathbf{x}_0) := \prod_{t=1}^{T} q(\mathbf{x}_t \mid \mathbf{x}_{t-1}), \quad q(\mathbf{x}_t \mid \mathbf{x}_{t-1}) := \mathcal{N}(\mathbf{x}_t; \sqrt{1 - \beta_t} \, \mathbf{x}_{t-1}, \, \beta_t \mathbf{I})$$

**Closed-form 샘플링:**
노이즈를 재귀적으로 추가할 필요 없음. 임의의 시점 $t$의 상태 $\mathbf{x}_t$를 closed form으로 한 번에 샘플링 가능.

$$q(\mathbf{x}_t \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_t; \sqrt{\bar{\alpha}_t} \, \mathbf{x}_0, \, (1 - \bar{\alpha}_t) \mathbf{I})$$

**노이즈 스케줄의 형태:**
$\beta_t$ 를 어떤 곡선으로 두는지가 학습 안정성에 직접 영향. 핵심 hyperparameter.
DDPM 원논문은 linear schedule 사용 — $\beta_t$ 가 시간에 따라 선형 증가.
이후 Nichol & Dhariwal (2021)이 cosine schedule 제시. 후반부 정보 파괴가 완만해 더 안정적이라는 결과.

### Reverse Process

노이즈 추가 과정을 역으로 거슬러 올라감. 원본 이미지를 복원하는 과정.
충분히 큰 시점 $T$에서 샘플링한 순수 가우시안 노이즈에서 시작 (실제 구현에서는 $T = 1000$ 등 유한값).
신경망이 학습한 가우시안 전이 확률을 사용. 단계별 복원 수행.

$$p_\theta(\mathbf{x}_{0:T}) := p(\mathbf{x}_T) \prod_{t=1}^{T} p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t), \quad p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t) := \mathcal{N}(\mathbf{x}_{t-1}; \boldsymbol{\mu}_\theta(\mathbf{x}_t, t), \, \boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t))$$

**분산은 학습 대상이 아님:**
위 표기의 $\boldsymbol{\Sigma}_\theta(\mathbf{x}_t, t)$ 는 일반형.
DDPM 원논문은 분산을 학습하지 않고 $\beta_t$ 또는 $\tilde{\beta}_t$ 로 **고정**. 평균 $\boldsymbol{\mu}_\theta$ 만 예측.
학습 가능한 파라미터로 두는 변형은 Improved DDPM 등 후속 연구에서 등장.

**시간 정보의 주입:**
신경망은 $\mathbf{x}_t$ 와 함께 시점 $t$ 를 입력받음.
$t$ 는 sinusoidal positional embedding 형태로 변환되어 U-Net 각 블록에 주입.
하나의 신경망이 모든 단계를 처리하므로, 지금이 몇 번째 단계인지 알려주는 장치가 필요.

### Training

모델 학습 타겟은 각 단계의 진정한 Posterior $q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0)$.
이 Posterior는 $\mathbf{x}_0$ 조건화 시 closed form으로 계산 가능.
모델 확률분포 $p_\theta$가 이 분포를 근사하도록 학습.
실제 훈련은 임의의 시점 $t$와 노이즈 $\epsilon$을 샘플링(Monte Carlo). 기대값 추정.

### KL Divergence와 안정성

Reverse 학습 목표를 Forward의 Posterior와 유사하게 만듦. KL divergence로 두 분포 비교.

$$\mathbb{E}_q\!\left[\underbrace{D_{\mathrm{KL}}(q(\mathbf{x}_T \mid \mathbf{x}_0) \,\|\, p(\mathbf{x}_T))}_{L_T} + \sum_{t > 1} \underbrace{D_{\mathrm{KL}}(q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) \,\|\, p_\theta(\mathbf{x}_{t-1} \mid \mathbf{x}_t))}_{L_{t-1}} \underbrace{- \log p_\theta(\mathbf{x}_0 \mid \mathbf{x}_1)}_{L_0}\right]$$

손실 함수의 일부 항(KL divergence)을 closed form으로 직접 계산. 분산 감소 및 학습 안정성 확보(Rao-Blackwellization 맥락).

$$q(\mathbf{x}_{t-1} \mid \mathbf{x}_t, \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_{t-1}; \tilde{\boldsymbol{\mu}}_t(\mathbf{x}_t, \mathbf{x}_0), \tilde{\beta}_t \mathbf{I})$$

### 실제 학습 목표: $L_{simple}$

위 KL 형태를 그대로 최적화하지는 않음.
평균 항을 ε-prediction으로 재매개화 — 평균을 직접 맞추는 대신, 각 단계에 더해진 노이즈 $\epsilon$ 자체를 신경망이 예측하도록 바꿈.
결과적으로 손실은 예측 노이즈와 실제 노이즈의 제곱 오차. 가중치 항을 떼어낸 단순화 형태를 원논문이 실제 학습에 사용.

$$L_{simple} = \mathbb{E}_{t, \mathbf{x}_0, \boldsymbol{\epsilon}}\!\left[\left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t} \, \mathbf{x}_0 + \sqrt{1 - \bar{\alpha}_t} \, \boldsymbol{\epsilon}, \; t\right) \right\|^2\right]$$

구현을 따라갈 때 실제로 코드에 등장하는 손실은 이 형태.

### 이후 모델의 진화 (Extensions)

- **DDIM**: Deterministic 샘플링 구현. 생성 속도 대폭 단축.
- **Score-based Generative Modeling**: 노이즈 과정을 SDE(확률미분방정식)로 해석. 연속적인 시간 축 활용.
- **Latent Diffusion (Stable Diffusion)**: 픽셀이 아닌 압축된 잠재 공간(Latent Space)에서 연산. 효율성 극대화.
