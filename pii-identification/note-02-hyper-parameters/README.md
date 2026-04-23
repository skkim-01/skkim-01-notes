# Hyper-Parameters

> **Summary** — Methodology log and retrospective for hyperparameter tuning in the PII identification model training stack. Covers TRL `SFTTrainer` configuration (per-device batch size 8, gradient accumulation 4, learning rate 3e-5, 1 epoch, 300 warmup steps, `adamw_8bit`, seed 3407 on `outputs_24_0516_1000`), core concepts (overfitting, precision as the target metric for PII masking), Transformers `TrainingArguments` fields (`learning_rate`, `per_device_train_batch_size`, `steps`, `gradient_accumulation`, `epoch`, `warmup_steps`), SFT dataset format, and LoRA internals (rank/alpha scaling, Q/K/V/O projection targets). Related to Note `03-model-training/` which embeds the same `TrainingArguments` + DeepSpeed config inline. Typos and incomplete sentences found in later review were corrected inline and logged at the bottom; an Errata section records separate issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 5월 22일

## 정의

ML에서 이야기하는 파라미터는 파라미터, 하이퍼파라미터 두 가지로 분류하고 있다.

**파라미터**는 모델에서 정의한 neural network에서 필요로하는 파라미터로, 이는 사람이 정할 수 없는 영역이다.

모델 내부에서 input_data로부터 추론한 값(tensor)이 사용된다

**하이퍼파라미터**는 학습을 위하여 신경망 구조를 사람이 정의하는 값이다. learning_rate, epoch, gradient accumulation, batch_size와 같은 학습률, 모멘텀, 배치 사이즈등을 결정한다.

일반적으로 모델 개발 및 파인 튜닝을 위한 파라미터 조정이라고 한다면, 이것은 엄밀히 말하면 하이퍼파라미터를 조정한다는 의미이다.

좋은 모델을 만들기 위하여 잘 만들어진 데이터셋이 가장 중요하지만, 하이퍼파라미터에 따른 모델 학습 결과가 달라지므로 같은 데이터셋을 학습시키는 방법을 잘 아는 것이 중요하다고 판단하였다.

## 과적합

동일한 데이터를 여러 번 반복 학습하는 것이 무조건 좋은 학습 방법인가?

아래 예시는 MNIST 데이터셋을 50회 반복 학습한 내용(epoch=50)과 그 결과를 그래프로 출력한 것이다.

![](./assets/media/image7.png)

![](./assets/media/image6.png)

그래프에서 빨간색은 손실률을 의미하고, 녹색은 검증 데이터에 대한 손실률을 의미하는데, 검증 데이터의 손실률은 5~7회 반복학습 이후에 증가하는 것을 확인 할 수 있다.

학습 횟수를 많이 반복할수록 검증 데이터의 손실률이 증가한다는 것은, 검증되지 않은(예측되지 않은) 데이터를 입력하였을 때 정확한 답변을 추론하기 힘들다는 것을 의미한다.

ML에서는 이런 현상을 **과적합**이라고 이야기한다.

## 모델의 특성

개발하고자 하는 PII 모델은 **정밀도**가 가장 중요하다고 볼 수 있다. 민감 정보를 마스킹하는 과정에서 개인 정보를 정확히 식별하는 행위가 가장 중요하다.

마스킹을 하면 안되는 텍스트에 대하여 마스킹을 하는 행위가 발생하는 경우를 가정하면, 서비스가 정상 동작하지 않을 확률은 있으나, 개인정보가 유출되는 경우는 없기 때문이다.

이에 대한 자세한 내용은 지표 항목에서 따로 다룰 예정이지만, 간단하게 표현하면 다음과 같다.

정밀도(PPV: Positive Predictive Value)

모델이 True라고 분류한 것 중에 실제 True인 것의 비율

![](./assets/media/image3.png)

![](./assets/media/image1.png)

## 목표

높은 정밀도의 민감 정보 마스킹 모델 개발을 목표로 하이퍼파라미터 튜닝 기법을 정리하는 것이 목표이다.

현재 ML의 모델 개발 영역은 transformers(<https://arxiv.org/abs/1706.03762>) 이후로 패러다임이 변경되고 있지 않는 상황이며, 대부분의 모델이 transformers의 multihead attention을 사용하여 개발되고 있다고 볼 수 있다.

현재 PII 모델 개발에 사용하는 trainer 또한 transformer의 hyperparameter argument를 사용하기 때문에, 이에 대한 분석을 토대로 하이퍼파라미터 튜닝 및 결과를 확인한다.

## Current Status (2024. 05. 22)

학습 초기 단계에서는 작은 데이터셋으로 학습을 반복하고 결과를 확인하는 과정을 거치며 개인정보 식별 패턴을 데이터셋에 추가하는 것이 주된 목표이다.

현재 사용하는 파라미터의 코드는 다음과 같다.

```python
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    tokenizer = tokenizer,
    args = TrainingArguments(
        per_device_train_batch_size = 8,
        gradient_accumulation_steps = 4,
        num_train_epochs = 1,
        warmup_steps = 300,
        #max_steps = 300,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        output_dir = "outputs_24_0516_1000",
        optim = "adamw_8bit",
        weight_decay = 0.01,
        learning_rate = 3e-5,
        lr_scheduler_type = "linear",
        seed = 3407,
    ),
)
```

주의사항은 다음과 같다.

- 하이퍼파라미터의 값에 대한 내용을 알지 못하는 상황
- 몇 가지 알려진 항목에 대한 하이퍼파라미터 수정
- 다음 학습 데이터 100건에 대한 inference를 진행
- 결과값이 가장 좋은 100건의 데이터에 대한 value 선정

## Training Arguments

- <https://github.com/huggingface/trl>
- <https://huggingface.co/docs/trl/sft_trainer>
- <https://github.com/huggingface/transformers/blob/main/src/transformers/training_args.py>
- <https://huggingface.co/docs/transformers/main_classes/trainer>

trl에서 제공하는 SFTTrainer에 대한 설명이다.

trl은 transformers.Trainer 클래스를 wrapping한 클래스로, transformers의 트레이너가 제공하는 모든 기능을 사용 할 수 있다고 설명한다.

그리고, trl이 제공하는 peft 설정을 상속받는다고 되어 있어 transformers 이외에도 알아야 할 것이 많다.

![](./assets/media/image4.png)

본문에서는 전체 내용이 아닌 중요한 arguments만 정리하여 기록할 예정이다.

### Transformers.TrainingArguments

transformers가 제공하는 학습 파라미터.

학습률, 배치 크기, 학습 경사 누적과 같은 학습 수준을 결정하는 가장 중요한 파라미터의 구성이다.

예)

total_batch_size = batch_size_per_device * gradient_accumulation_steps

total_steps = num_dataset / total_batch_size

#### learning_rate

학습률

손실 함수를 최소화하기 위해 경사 하강법 알고리즘을 사용하여 가중치를 업데이트

![](./assets/media/image5.png)

> 새로운 가중치는 현재 가중치에서 학습률과 현재 가중치의 손실 함수의 경사를 곱한 값을 뺀 값

예) 현재 가중치 0.5, 학습률이 5e-5(0.00005), 손실 함수의 경사가 0.1이라고 가정하는 경우

새로운 가중치 = 0.5 - (0.00005 * 0.1) = 0.499995

학습이 진행될수록 가중치가 조정됨

학습률이 너무 클 경우 가중치가 큰 폭으로 조정되므로 손실이 증가할수 있고, 학습이 수렴하지 않을 수 있음.

학습률이 너무 작을 경우 학습이 느리게 진행되며 충분한 시간 내에 손실 함수 최적점에 도달하지 못할 수 있음.

#### per_device_train_batch_size

모델 훈련 시 사용되는 배치 크기를 디바이스 단위로 설정하는 파라미터.

지정된 배치 사이즈는 한 번에 처리할 데이터 샘플의 수.

예) per_device_train_batch_size = 8인 경우 한 GPU가 한 번에 처리하는 데이터의 수는 8이 된다.

만약 2개의 GPU를 사용한다면 total_batch_size = 8*2= 16이다.

#### steps

데이터 샘플을 학습하고 가중치를 업데이트하는 최소 단위이다.

데이터셋과 하이퍼파라미터의 설정에 따라 전체 스텝 수가 결정된다.

예) GPU 1개 사용 시 다음 공식을 따른다.

total_batch_size = batch_size_per_device * gradient_accumulation_steps

total_steps = num_dataset * epoch / total_batch_size

![](./assets/media/image2.png)

#### gradient_accumulation

경사 누적 스텝 수.

경사 누적 스텝 수 이후 가중치를 업데이트하여 큰 배치 사이즈의 효과를 얻을 수 있음.

결과적으로 가중치가 업데이트되는 시점은 total_batch_size * gradient_accumulation_step이 되며, 학습 과정에서 이 값을 1step으로 정의 할 수 있음.

#### epoch

데이터셋 전체를 한 번 학습하는 과정.

예) 데이터셋의 갯수가 8192일때

1 epoch = 8192 * 1 = 8192

2 epoch = 8192 * 2 = 16384

...

10 epoch = 8192 * 10 = 81920

같은 데이터를 반복하여 학습하기 때문에 리스크가 있지 않나.

#### warmup_steps

초기 학습 단계에서 학습률을 서서히 증가시키는 step 설정

학습 초기에 로스율을 떨어트리지 않고 안정적으로 학습하여 가중치 학습률을 천천히 증가시킴

따라서 모델의 가중치를 안정적으로 수렴하도록 학습을 유도함

초기 학습 단계에서 데이터 노이즈에 과도하게 적응하지 않도록 하여 모델의 과적합을 방지

### SFT (Supervised Fine-Tuning Trainer)

SFT는 사전에 훈련된 모델을 사용하여 새로운 데이터를 ***지도 학습***(Supervised Learning) 방식으로 학습하는 방법을 의미

SFT 학습에 필요한 데이터셋의 포맷은 source_text, target_text이다.

```json
{
    "source_text": "A",
    "target_text": "B"
},
...
```

모델은 다음과 같은 데이터셋을 학습하여 A에 대한 답변은 B라는 것을 학습한다.

#### 제약사항

질문에 대한 정답만 학습하므로, 오답에 대한 학습이 되어 있지 않기 때문에 미세한 차이에 대한 학습이 쉽지 않은 단점이 있다.

### TODO) DPO

향후 작성

```json
{
    "source_text": "A",
    "pos": [
        "B", "C", ...
    ],
    "neg": [
        "B'", "C'", ...
    ]
},
...
```

### TODO) PEFT

```python
_default_params = {
    "r": 16, # Rank
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    "lora_alpha": 16,
    "lora_dropout": 0, # Supports any, but = 0 is optimized
    "bias": "none", # Supports any, but = "none" is optimized
    "use_gradient_checkpointing": True,
    "random_state": 3407,
    "max_seq_length": 2048,
    "use_rslora": False, # Rank stabilized LoRA
    "loftq_config": None # LoftQ
}
```

---

LoRA의 연산 방법, (rank와 alpha 파라미터에 대해)

Lora_A, Lora_B 라는 두개의 행렬을 생성

q_proj을 파인튜닝한다고 가정하면, q_proj의 가중치 shape를 가져옴

ex) 원래 가중치 행렬이 1000 X 1000 형태라면, 1000 X Rank, Rank X 1000 형태의 두개의 가중치를 만들고, 생성할 때 랜덤한 가중치 값을 할당

이 후 두개의 가중치를 학습에 사용하고, 학습하면서 loss를 계산하면서 역전파를 통해 두개의 행렬에 대해 가중치를 완성해 나감

Scale은 rank, alpha 의 설정 값이고 계산 공식은 alpha/rank

훈련이 끝나면 두개의 가중치의 내적을 구하여 1000 X 1000 의 형태를 만든다음 Scale을 적용(곱셈)하고, 원본 가중치에 이를 더해줌(진짜 그냥 덧셈). 따라서 여기서 scale의 값이 커질수록 원본 가중치의 변동 내역이 커짐

scale의 계산에 영향을 주는것이 alpha 값임, alpha 가 rank보다 커질수록 값이 커짐

따라서 rank와 alpha의 값이 원본 가중치에 미치는 영향이 커지는걸 생각하면서 파인튜닝 해야함

---

QLoRA - 2021 Microsoft,

Q, K, V, O.

가중치 전체에 대한 연산이 아니라, Q, K, V, O 변화율에 대한 가중치를 조정해도 학습률이 떨어지지 않는다.

변화율= Q, K, V, O, Gate, Up, Down 계수에 대한 선형 편미분

편미분= factor가 너무 많아 연산이 쉽지 않아 자기 자신을 제외한 나머지 factor를 고정한 상태에서 변화율을 측정하기 위한 방법

---

## Errata (보완 사항, 본문 미반영)

- **epoch 섹션의 미완결 수사 의문**: "같은 데이터를 반복하여 학습하기 때문에 리스크가 있지 않나."는 대답이 붙지 않은 수사 의문 형태다. 앞선 "과적합" 단락에서 제기한 overfitting 리스크를 암시하는 것으로 보이나 본문에서 그 연결을 명시적으로 맺지 않았다.
