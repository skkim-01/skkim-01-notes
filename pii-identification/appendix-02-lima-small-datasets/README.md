# LiMA: Effective fine tuning with small datasets

> **Summary** — Methodology log and retrospective for applying the LiMA (Less Is More for Alignment) paper to PII fine-tuning with a small, hand-curated dataset. Covers rationale (only ~2,000 cleaned rows from ~120,000 raw; LLM-generated data blocked by GPT-4 / Llama3 licenses), LiMA hyperparameters (1,000 samples, 15 epochs, AdamW β1=0.9 / β2=0.95, weight decay 0.1, LR 1e-5→1e-6 linear decay, batch size 32, 2048 token context, residual dropout 0.0→0.3), and the planned departure from unsloth-based SFT toward full fine-tuning with pseudo-labeling / BIO and multi-GPU via llama-recipes. Includes a draft `TrainingArguments` and custom `TrainerCallback` implementation for epoch-gated checkpointing and linear dropout warm-up. Typos found in later review were corrected inline and logged at the bottom.
>
> **Language**: Korean · **작성일**: _unknown_

## 개요

현재 사용하고 있는 SFT 학습은 질문과 답변만을 학습하는 방식으로, 이 학습이 효과적인 결과를 보이려면 많은 데이터셋이 필요하다. 연구 결과에 따르면 약 100만건정도의 데이터를 SFT로 학습할 때 원하는 결과를 얻을 수 있다고 한다.

현재 모델 개발을 위해 보유한 raw dataset은 약 12만건이다.

그 중 정제를 마쳐 학습에 사용 할 수 있는 데이터셋은 약 2천건이며, 수기로 제작하여 라이센스 문제에서 자유롭다.

많은 데이터셋을 확보하기 쉽지 않은 이유는 다음과 같다.

- LLM License

- 생성 데이터가 과연 학습 가능한 수준의 데이터인가?

먼저, GPT와 같은 모든 LLM은 라이센스로 자신의 모델로 생성한 데이터셋을 이용하여 다른 모델 개선에 사용 할 수 없도록 제한한다. ***별도의 비용을 지불하거나, 라이센스를 구입하면 가능하다.***

*GPT-4 license*

![](./assets/media/image3.png)

*llama3 license*

![](./assets/media/image1.png)

그리고 LLM을 통해 데이터를 생성한다고 하여 그 데이터가 잘 정제된 데이터라는 보장이 없다.

약 20개의 데이터를 GPT4를 통해 생성하였을 때 문장의 길이가 길어질수록 원하는 포맷의 데이터를 얻기 힘든 경험이 있었다.

Meta는 2023년 데이터셋이 작아도 고품질의 데이터셋으로 모델을 조정할 수 있다는 논문을 발표하였다.

LiMA: Less Is More for Alignment(<https://arxiv.org/pdf/2305.11206>)

여기서는 말하는 내용은 pretrained-model을 잘 선정한다면, 모델 조정을 위하여 더 적은 데이터셋만 있어도 괜찮다는 내용이다.

논문에서 사용한 트레이닝 방법은 다음과 같다.

- 1000개의 트레이닝셋

- 15 epoch

- 옵티마이저: AdamW, 𝛽1=0.9 / 𝛽2=0.95 / 가중치 감쇠 0.1

- 학습률: 초기 학습률은 1e-5, 1e-6까지 선형 감쇠

- 배치사이즈: 32, 작은 모델은 64

- 텍스트 길이: 2048 토큰, 긴 것은 잘라냄

- 드롭아웃: residual dropout, 시작은 0.0에서 시작하여 0.3까지 선형 증가

모델의 Perplexity가 생성 퀄리티와 관계가 없는 것을 확인하였기 때문에, 50개의 셋으로 구분하여 5번째 에포크와 10번째 에포크 사이의 체크포인트 수동 선택

![](./assets/media/image2.png)

**충분한 데이터셋을 확보하는 데 필요한 시간이 많다보니, 적은 데이터로 더 효율적인 학습을 위하여 LiMA 논문을 참조하여 학습을 진행해보고자 한다.**

## 계획

### 모델

llama3와 같이 한글 토크나이저를 지원하고 인식률이 좋은 pretrained 모델을 선정한다.

### 데이터셋

기존의 SFT를 위한 source, target 데이터셋을 사용하지 않고 pseudo labeling이 된 데이터셋을 사용한다.

### 양자화 어댑터

기존에 사용하던 양자화 어댑터를 사용하지 않고, Full Finetuning을 진행한다.

### 학습

SFT트레이닝이 아닌 pseudo labeling, BIO 학습 방법을 리서치하여 적용한다.

### 하이퍼파라미터

LiMA에서 사용한 하이퍼파라미터를 적용하여 학습을 진행한다.

학습 진행 상황과 결과에 따라 학습률과 배치사이즈 등을 미세 조정한다.

### GPU 리소스

Transformers 패키지는 multi-gpu를 지원하며, llama3 recipes에서도 이를 지원하므로 가용 가능한 gpu를 효율적으로 쓸 수 있도록 구현한다.

<https://github.com/meta-llama/llama-recipes/blob/main/recipes/quickstart/finetuning/multigpu_finetuning.md>

### 코드 개선

기존 패키지는 transformers를 한번 더 wrapping한 unsloth 패키지를 사용하고 있는데, multi-gpu도 지원하지 않고 수정 자유도가 떨어져 이를 개선한다.

## 구현

### 하이퍼파라미터

```python
# TrainingArguments 설정
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=15,
    per_device_train_batch_size=32,
    learning_rate=1e-5,
    weight_decay=0.1,
    lr_scheduler_type='linear',
    warmup_steps=0,
    logging_dir='./logs',
    logging_steps=10,
    save_steps=50,
    evaluation_strategy="epoch",
    adam_beta1=0.9,
    adam_beta2=0.95,
    max_steps=-1,
)

# 체크포인트 저장 콜백 함수
class CheckpointCallback(TrainerCallback):
    def on_epoch_end(self, args, state, control, **kwargs):
        current_epoch = state.epoch
        if 5 <= current_epoch <= 10:
            control.should_save = True
        else:
            control.should_save = False

class DropoutCallback(TrainerCallback):
    def on_epoch_end(self, args, state, control, **kwargs):
        current_epoch = state.epoch
        total_epochs = args.num_train_epochs
        new_dropout_prob = 0.3 * (current_epoch / total_epochs)
        model.config.hidden_dropout_prob = new_dropout_prob
        model.config.attention_probs_dropout_prob = new_dropout_prob

# Trainer 초기화
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['test'],
    callbacks=[CheckpointCallback]
)
trainer.add_callback(DropoutCallback)
```

---

## 본문 수정 내역

- **오타**: `llama3 receipes` → `llama3 recipes` (GPU 리소스 절).

## Errata (보완 사항, 본문 미반영)

- **하이퍼파라미터 코드의 불완전성**: 본문 구현 코드는 LiMA 논문의 residual dropout 0.0→0.3 선형 증가를 재현하려 `DropoutCallback`을 정의하고 있으나, `model`을 콜백 밖의 전역 참조로 사용하며, 또한 `TrainingArguments`에 `lr_scheduler_type='linear'`만 지정하고 `warmup_steps=0`, `max_steps=-1`로 두었을 때 논문의 1e-5→1e-6 선형 감쇠가 그대로 구현되는지 검증이 필요하다. 실제 학습 코드에서는 별도 스케줄러 지정 또는 `min_lr` 설정이 필요할 가능성이 있다.
- **체크포인트 저장 로직**: `CheckpointCallback`은 에포크 5~10 사이에 `should_save=True`를 설정하지만, `save_steps=50`과의 상호작용이 명시되어 있지 않다. 논문은 "50개 셋으로 구분하여 5~10 에포크 사이 체크포인트 수동 선택"이라고 기술하므로, 실제 구현에서는 저장 전략이 step 기반인지 epoch 기반인지 일관되게 정할 필요가 있다.
- **`evaluation_strategy` 키 이름**: transformers 최근 버전에서는 `evaluation_strategy`가 `eval_strategy`로 변경되었다(4.41+). 실제 학습 시 transformers 버전에 따라 인자명 확인이 필요하다.
- **데이터셋 규모**: 본문은 "raw 약 12만건, 정제 후 약 2천건"이라 기술하지만, LiMA 논문은 1,000개를 사용했다. 2천건 중 몇 건을 실제 학습에 사용할지(1,000 vs 전체)에 대한 결정 기록이 없다.
