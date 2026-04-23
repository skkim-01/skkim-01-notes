# DeepSpeed

> **Summary** — Methodology log and retrospective for adopting DeepSpeed to accelerate LoRA fine-tuning of `Llama-3.1-8B` for the Korean PII identification task. Covers the motivation (single-GPU training over ~1M records took 70+ hours, dropped to ~6 hours with DeepSpeed), ZeRO-2 + fp16 config with CPU optimizer offload, `train_batch_size` composition rule, `deepspeed` launcher invocation, end-to-end code walk-through (base model load, LoRA adapter, dataset tokenization, `TrainingArguments`, training, LoRA merge), and a TODO list surfacing OOM at total batch 256 on 4×GPU. An Errata section at the bottom records factual concerns found in later review; the body above is preserved as originally written.
>
> **Language**: Korean · **작성일**: 2024년 7월

<https://arxiv.org/abs/1910.02054>

<https://www.deepspeed.ai/docs/config-json/>

<https://github.com/microsoft/DeepSpeed>

<https://github.com/microsoft/DeepSpeedExamples>

<https://huggingface.co/docs/transformers/main_classes/deepspeed>

## 개요

기존 약 100만건의 데이터셋을 single gpu를 이용하여 학습하는 과정에서 70시간 이상의 시간이 소요되는 문제를 확인하였고, 학습 속도 개선을 위해 DeepSpeed를 사용하여 개선함. 실제로 학습에 소요된 시간이 약 6시간으로 감소.

싱글 gpu에서는 전체 스텝 10만 건에서 validation 텀이 너무 짧았으며(20스텝) 한 번 수행 시 약 15분이 소요되었음.

아래는 deepspeed를 이용하여 학습을 수행중인 스크린샷으로, 6시간 13분 학습을 수행하였으며 8분정도 남았다고 볼 수 있음.

![](./assets/media/image3.png)

멀티 GPU를 이용한 학습을 위해 deepspeed가 정답은 아니지만, 모델 코드를 변경하는 것은 논외이고, deepspeed를 이용한 다른 오픈소스에 대한 리서치 후 deepspeed를 사용하는 것으로 결정함.

Axolotl의 경우 사용하기 편한 장점이 있으나, dataset의 경우 trainer 포맷이 강제되는 문제가 있었음.

물론 찾아보면 customized dataset을 설정하는 yaml이 있을수도 있었겠지만, ms가 개발하고 ZeRO 논문을 그대로 구현한 deepspeed 자체를 사용하여 학습을 진행하는 행위가 의미있다고 생각하여 사용하지 않음.

DeepSpeed를 적용하는 과정에서 학습 방법을 좀 더 심도있게 이해함.

리서치 초기에 사용하였던 unsloth는 유료 버전으로 파이썬 패키지자체를 사용하기 쉽도록 만들어 두었기 때문에 실제 불편함을 느끼기 전까지는 이런 부분을 구현하고자 하는 마음이 없었음.

그러나 멀티 gpu 학습을 진행하면서 데이터셋과 학습에 대한 이해도가 높아짐.

베이스모델에 직접 학습을 하거나, LoRA, QLoRA를 직접 적용하며 논문과 매뉴얼, 눈으로만 이해하던 것을 실제로 체득하였다고 생각함.

여러 학습 스테이지에 대한 가중치만 따로 보관하는 것도 가능하며, 모델을 불러올 때 여러 LoRA 어댑터의 가중치를 불러와 그것을 동시에 붙일 수 있고, 심지어 두 개 이상의 어댑터에 가중치 지정이 가능함.

## DeepSpeed + Transformers

![](./assets/media/image1.png)

train_batch_size = train_micro_batch_size_per_gpu * gradient_accumulation_step * world_size

> **Note**: TrainingArguments와 동일하게 맞춰주어야 함!

local_rank : 로컬 gpu의 번호

Transformers.TrainingArguments에 deepspeed 설정을 argument로 입력 가능하며, json 파일 또는 dict 타입으로 입력 가능

아래는 예시이며, 변경 가능

![](./assets/media/image2.png)

## Running cmd

```bash
WANDB_DISABLED=true \
deepspeed --include=localhost:0,1,2,3 --port=29501 train_peft.py
```

## 상세 코드

### 베이스 모델 불러오기: llama-3.1-8b

```python
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = 'meta-llama/Meta-Llama-3.1-8B'

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

tokenizer.pad_token = tokenizer.eos_token
```

### transformers에서 사용할 deepspeed 설정

```python
# deepspeed 설정
dsconfig = {
    "train_batch_size": 128,
    "train_micro_batch_size_per_gpu": 8,
    "gradient_accumulation_steps": 4,
    "fp16": {
        "enabled": True,
        "loss_scale": 0,
        "loss_scale_window": 1000,
        "hysteresis": 2,
        "min_loss_scale": 1
    },
    "zero_optimization": {
        "stage": 2,
        "allgather_partitions": True,
        "reduce_scatter": True,
        "allgather_bucket_size": 2e8,
        "overlap_comm": True,
        "contiguous_gradients": True,
        "reduce_bucket_size": 2e8,
        "offload_optimizer": {
            "device": "cpu",
            "pin_memory": True
        }
    },
    "steps_per_print": 100,
    "wall_clock_breakdown": False
}
```

### 모델에 LoRA 어댑터 추가

```python
from peft import LoraConfig

peft_config = LoraConfig(
    r=32,
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=['q', 'k', 'v', 'o', 'gate_proj', 'up_proj', 'down_proj'],
    bias="none",
    use_rslora=True,
    task_type="CAUSAL_LM",
)

model.add_adapter(peft_config)
```

### 학습 데이터셋 불러오기

```python
from datasets import load_dataset

jsonl_file_path = "/.datasets/named_entity/ner_v2.jsonl"

# jsonl 파일을 데이터셋으로 로드
dataset = load_dataset('json', data_files={'train': jsonl_file_path})

# 데이터셋 크기 확인
print(f"Dataset size: {len(dataset['train'])}")

# 전처리 함수 정의
def preprocess_function(examples):
    # 토크나이저를 사용하여 텍스트를 토큰화하고 필요한 전처리 수행
    source_encodings = tokenizer(examples['source_text'], truncation=True, padding='max_length', max_length=128)
    target_encodings = tokenizer(examples['target_text'], truncation=True, padding='max_length', max_length=128)

    encodings = {
        'input_ids': source_encodings['input_ids'],
        'attention_mask': source_encodings['attention_mask'],
        'labels': target_encodings['input_ids']
    }
    return encodings

# 데이터셋에 전처리 함수 적용
tokenized_datasets = dataset['train'].map(preprocess_function, batched=True)
```

### data collator 등록

mlm은 학습 데이터에 마스킹을 적용하여 학습률을 올리는 것을 의미하나, 현재 사용하지 않음.

```python
from transformers import DataCollatorForLanguageModeling

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=False
)
```

### TrainingArgument 설정

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=32,
    gradient_accumulation_steps=8,  # Gradient accumulation 사용
    num_train_epochs=5,
    learning_rate=1e-5,
    weight_decay=0.1,
    lr_scheduler_type='linear',
    logging_dir="./logs",
    logging_steps=10,
    eval_steps=10000,
    save_steps=10000,
    save_total_limit=2,
    warmup_steps=0,
    adam_beta1=0.9,
    adam_beta2=0.95,
    max_steps=24,
    local_rank=-1,
    gradient_checkpointing=True,  # Gradient checkpointing 사용
    fp16=True,  # 16-bit float precision 사용
    deepspeed=dsconfig,
    report_to='none',
    remove_unused_columns=False,
)
```

학습 수행

```python
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=tokenized_datasets,
)

train_result = trainer.train()
```

### 학습 완료 모델 저장

LoRA 학습 시 가중치만 따로 저장된다.

```python
target_path = './model_saved'

model.save_pretrained(
    target_path,
    from_pt=True
)
```

### LoRA 모델 머지: 가중치 합산

모델 사용 시 가중치를 따로 붙이는 방법도 있고, 베이스모델에 가중치를 합산하는 방법도 있는데, 여기서는 모델을 머지하여 하나의 모델로 쓸 수 있도록 구현하였다.

모델을 머지하는 과정에서 토크나이저는 별도로 저장하지 않기 때문에 토크나이저도 같이 저장한다.

```python
adapter_id = './model_saved'

peft_model = AutoPeftModelForCausalLM.from_pretrained(adapter_id)
merged_model = peft_model.merge_and_unload()

merged_path = 'model_save_merged'
merged_model.save_pretrained(merged_path)

tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.save_pretrained(merged_path)
```

## TODO

deepspeed config 리서치. 위 링크 참조

QLoRA 적용. bitsandbytes, awq등 여러 모드를 구현 가능한것으로 보임

모델 사이즈를 예측하여 메모리 이슈를 해결해야 할 것 같음

llama3-8b로 4gpu 환경에서 total batch가 256일때 oom 발생

양자화 테스트는 안해봤는데, 돌아갈수도?

싱글 gpu에서 llama3-8b가 돌아가니까.

---

## 본문 수정 내역

- 문장 종결 보완: "사용하지 않음" → "사용하지 않음." (종결 마침표 추가, 본문 `## 개요` 섹션 내 Axolotl 관련 단락 마지막 문장).
- 문장 종결 보완: "현재 사용하지 않음" → "현재 사용하지 않음." (`### data collator 등록` 도입 문장).

## Errata (보완 사항, 본문 미반영)

- `### data collator 등록` 도입 문장에서 "mlm은 학습 데이터에 마스킹을 적용하여 학습률을 올리는 것을 의미"라고 서술되어 있으나, MLM(Masked Language Modeling)은 마스킹된 토큰을 예측하도록 하는 사전학습 목적(objective)이며 "학습률(learning rate)을 올리는 것"과는 관계가 없음. 문맥상 "학습 효율/성능을 높이는 것" 정도의 의도로 보이나 원문을 보존하고 이 노트에만 기록함.
- `### 모델에 LoRA 어댑터 추가`의 `target_modules=['q', 'k', 'v', 'o', 'gate_proj', 'up_proj', 'down_proj']`에서 LLaMA 계열 모델의 어텐션 투영 모듈 이름은 실제로 `q_proj`, `k_proj`, `v_proj`, `o_proj`임. 현재 값으로는 어텐션 모듈에 LoRA가 적용되지 않을 가능성이 높으며, 실제 실행된 설정을 확인할 필요가 있음.
- `dsconfig`에서는 `train_batch_size=128`, `train_micro_batch_size_per_gpu=8`, `gradient_accumulation_steps=4`로 설정되어 있어 world_size=4 기준 식 `128 = 8*4*4`가 성립하지만, 이어지는 `TrainingArguments`에서는 `per_device_train_batch_size=32`, `gradient_accumulation_steps=8`로 서로 다른 값을 사용. Note의 "TrainingArguments와 동일하게 맞춰주어야 함" 주의와 실제 예시 값이 일치하지 않으므로 어느 쪽이 실제 사용된 설정인지 확인 필요.