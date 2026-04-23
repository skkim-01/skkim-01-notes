# termination: learning params

> **Summary** — Methodology log and retrospective for training termination and learning-parameter bookkeeping in the `pii-identification` series (follows `03-model-training`'s retrospective on LR and batch-size issues). Covers term definitions (`world_size`, `mini batch size`, `total batch size`, `gradient_accumulation_steps`, `step`, `epoch`, `total step`) with a Python helper that prints the derived step counts, plus an Advanced section on forward/backward propagation, AdamW, bias-variance, and (cross-)entropy. Notable for pairing concrete worked numbers (`train_size=2,560,000`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=4`, `world_size=4` → `total_batch_size=128`, `steps_per_epoch=20,000`, `total_step=40,000`) with short theoretical cross-references. Typos and incomplete sentences found in later review were corrected inline and logged at the bottom; an Errata section records separate issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 6월

## 개요 및 목적

학습 진행 시 데이터를 학습시키는 방법과 전체 용량의 예측을 위해 좀 더 명확한 용어 정리 필요

## Terms

world_size

- total_gpu
- 학습에 사용하는 전체 GPU의 수

mini batch size

- batch_per_gpu
- 하나의 gpu에서 한 번 학습에 사용하는 dataset row 수

total batch size

- 한 번 학습하는데 필요한 dataset row 수 * 학습에 사용하는 GPU의 갯수

gradient_accumulation_steps

- 미니배치를 통해 구해진 n-step만큼의 그라디언트(벡터 기울기)를 global gradient로 누적시킨다
- 누적한 gradient(편미분 벡터, 가중치)를 한번에 계산하여 배치사이즈를 키운것과 유사한 효과를 볼 수 있다.

1 step

- 학습의 최소 단위로, 가중치를 업데이트하는 행위를 하는 최소 단위이다.
- global gradient에서 가중치를 전부 계산함
- 계산을 완료하면 연산에 필요한 메모리를 비우는 것으로 보임
- 1 step = total batch size = mini batch size * gradient accumulation steps * world size

epoch

- 준비한 데이터셋(train, eval)을 한 바퀴 돌려 학습한 것
- 2 epoch는 데이터셋 학습을 2회 하는것으로 *n과 동일하다고 이해함

training_step per epoch

- 한 epoch에서 동작하는 training step
- train data // total batch size
  - 10000개의 트레인 데이터셋을 250개의 토탈배치사이즈가 있다면 1 에포크는 40스텝
  - 10000 / 250 = 40

total step

- 트레이닝이 끝나는 전체 스텝 수
- 한 에포크에서 사용하는 스텝 * 에포크

## 목표

이 내용을 가지고 연산에 필요한 메모리를 계산하는 것이 목표

## 소스코드

```python
def print_training_steps(
    train_size,
    epoch_size,
    per_device_train_batch_size,
    gradient_accumulation_steps,
    world_size,
    eval_count_per_epoch
):
    total_batch_size = per_device_train_batch_size * gradient_accumulation_steps * world_size
    steps_per_epoch = train_size // total_batch_size
    eval_per_epoch = steps_per_epoch // eval_count_per_epoch

    print(f'-------------------------------------------------')
    print("### dataset")
    # 데이터셋의 row 갯수
    print(f'dataset_size (1 epoch): {train_size}')
    # 에포크 수
    print(f'epoch count: {epoch_size}')
    # 전체 데이터 = row*epoch
    print(f'total dataset size: {train_size * epoch_size}')
    print(f'-------------------------------------------------')
    print("### training param")
    # gpu 1개당 배치사이즈 = 데이터 row 수
    print(f'per_device_train_batch_size: {per_device_train_batch_size}')
    # 하강학습할 스텝의 갯수
    print(f'gradient_accumulation_steps: {gradient_accumulation_steps}')
    # gpu 갯수
    print(f'world size (GPU): {world_size}')
    print(f'-------------------------------------------------')
    print("### batch size")
    # 전체 배치 사이즈 = per_device_train_batch_size * gradient_accumulation_steps * world_size
    print(f'토탈 배치 사이즈: 하강 학습 시 가중치 업데이트: {total_batch_size}')
    # 하나의 gpu의 배치 사이즈 = per_device_train_batch_size * gradient_accumulation_steps
    print(f'미니 배치 사이즈: 하나의 GPU에서 학습: 가중치 업데이트는 GPU 갯수를 모아서: {per_device_train_batch_size * gradient_accumulation_steps}')
    print(f'-------------------------------------------------')
    print("### learning step")
    print(f'에포크당 스텝(토탈 배치 사이즈): {steps_per_epoch}')
    print(f'전체 스텝(에포크당스탭 * 에포크): {steps_per_epoch * epoch_size}')
    print(f'에포크당 evaluation 스텝 간격: 1에포크에 10번: {eval_per_epoch}')  # 20 eval per epoch
    print(f'-------------------------------------------------')
```

## 실행 결과 예제

```text
-------------------------------------------------
### dataset
dataset_size (1 epoch): 2560000
epoch count: 2
total dataset size: 5120000
-------------------------------------------------
### training param
per_device_train_batch_size: 8
gradient_accumulation_steps: 4
world size (GPU): 4
-------------------------------------------------
### batch size
토탈 배치 사이즈: 하강 학습 시 가중치 업데이트: 128
미니 배치 사이즈: 하나의 GPU에서 학습: 가중치 업데이트는 GPU 갯수를 모아서: 32
-------------------------------------------------
### learning step
에포크당 스텝(토탈 배치 사이즈): 20000
전체 스텝(에포크당스탭 * 에포크): 40000
에포크당 evaluation 스텝 간격: 1에포크에 10번: 2000
-------------------------------------------------
```

## Advanced

### 참고자료

<https://ko.d2l.ai/chapter_deep-learning-basics/backprop.html>

forward propagation

- 순전파는 뉴럴 네트워크 모델의 입력층부터 출력층까지 순서대로 변수들을 계산하고 저장하는 것을 의미
- 그라디언트는 역전파에서 계산되기 때문에 역전파 계산에 필요한 **loss rate 을 계산**
- 입력층의 가중치(w1)과 히든레이어를 거친 출력층의 가중치(w2)를 L2 norm하여 손실함수(L)와 벡터합

backward propagation

- 역전파는 뉴럴 네트워크의 파라미터들에 대한 그래디언트(미분 벡터)를 계산하는 방법을 의미
- 데이터를 연산한 결과물을 토대로 forward propagation을 편미분하여 데이터 텐서의 **각 컴포넌트의 weight, bias를 계산 가능**
- 역전파는 순전파의 역순으로, 아웃풋부터 히든 레이어를 지나 인풋레이어까지 계산
- 결과적으로 미니배치 단위로 학습할때마다 backward propagation으로 변화되는 가중치를 전부 계산 가능하다

Optimizer - 경사 하강법 (SGD, stochastic gradient descent, Adam, AdamW 등)

- Optimizer는 학습을 진행하며 학습하는 그라디언트를 어떤 방법으로 내릴 지 결정하는 것이다.
- 경사 계산에 필요한 것이 learning_rate이다.

AdamW

- 현재 가장 많이 사용하는 Optimizer 알고리즘
- <https://arxiv.org/abs/1711.05101>
- Adam(<https://arxiv.org/abs/1412.6980>)의 단점을 개선한 알고리즘
- weight decay를 L2정규화와 별도로 계산하여 업데이트(녹색)
  - t=스텝, a=학습률, b1=1차 모멘트 계수, b2= 2차 모멘트 계수
  - SelectBatch로 corresponding gradient 계산
  - gt -> 이전 스텝의 1차 모멘트 벡터에 기울기 보정
  - mt -> b1을 이용한 이전 스텝의 1차 모멘트 벡터에 element-wise(행렬곱)
  - vt -> b2를 이용한 이전 스텝의 2차 모멘트 벡터에 element-wise
  - mt, vt의 편향 보정
  - nt -> t 시간에 따른 학습률 조정
  - schedule multiplier를 이전 스텝의 파라미터 벡터와 곱하는 연산을 통하여 weight decay를 학습률과 무관하게 업데이트하도록 계산
  - 그 결과 학습률과 무관하게 optimizer 동작

![](./assets/media/image3.png)

Bias - Variance

- 머신러닝에서도 편향과 분산이라는 뜻으로 사용된다.
- 두 개념은 트레이드오프가 되어 각각 underfitting, overfitting을 측정하는 데 사용한다.
  - 예를 들어, '공은 둥근 물체이다.' 라는 학습을 했을 때
  - bias는 달과 같은 동그란 사물을 공이라고 predict할 확률이다.
  - bias가 높으면 underfitting이라고 할 수 있다.
  - 이 결과를 확인하고 '공은 축구공, 야구공을 의미한다. 축구공의 정의와 야구공의 정의는 다음과 같다.' 라고 추가 학습을 진행한다.
  - variance는 탁구공과 골프공에 대하여 공이 아니라고 predict하는 확률이다.
  - variance가 높으면 overfitting이라 할 수 있다.

Entropy

- 정보에 대한 불확실성을 이야기하는 것으로, 엔트로피가 높을수록 불확실성이 크다는 것을 의미
- 엔트로피는 특정 값을 가질 확률(pi)과 그 확률에 대한 정보량(log(pi))을 계산하는 것이다.
- <https://archive.org/details/bstj27-3-379/page/n13/mode/2up>

![](./assets/media/image2.png)

Cross Entropy

- 모델의 불확실성을 정량적으로 평가하기 위한 방법. 손실 함수로 사용 가능
- 특정 값을 가질 확률과, 모델이 예측한 확률의 정보량을 계산
- 실제 정답과 모델이 예측한 값을 비교하여 정답에 가까울수록 크로스 엔트로피는 낮아진다
- entropy와 cross entropy는 비가역적이다.
- <https://arxiv.org/pdf/2304.07288>

![](./assets/media/image1.png)

---

## 본문 수정 내역

- 오탈자: `gradiant` → `gradient` (Terms / gradient_accumulation_steps 항목 1곳, 1 step 항목 1곳의 `global gradiant`)
- 오탈자: `traing_step per epoch` → `training_step per epoch` (Terms 섹션 하위 항목 제목)

## Errata (보완 사항, 본문 미반영)

- forward propagation 설명의 "입력층의 가중치(w1)과 히든레이어를 거친 출력층의 가중치(w2)를 L2 norm하여 손실함수(L)와 벡터합" — 수식/연산의 의도가 불명확. 일반적인 순전파는 가중치에 L2 norm을 취해 손실과 벡터합하는 구조가 아니라, 가중치 텐서에 대한 L2 정규화 항을 손실에 더하는 구조(weight decay 계열). 본문은 보존.
- Cross Entropy 섹션 "entropy와 cross entropy는 비가역적이다." — "비가역적"의 의미가 불분명. 일반적으로는 cross entropy가 두 분포에 대해 비대칭(asymmetric)이라는 점(H(p,q) ≠ H(q,p))을 말한 것으로 추정되나, 본문 표현은 보존.
- Terms의 "1 step = total batch size = mini batch size * gradient accumulation steps * world size" — 1 step은 "가중치 업데이트 1회"라는 단위 개념이고, total batch size는 그 1 step이 소비하는 샘플 수. 두 값을 등식(`=`)으로 연결한 표기는 저자의 단축 기재이나 단위가 다름. 본문은 보존.
