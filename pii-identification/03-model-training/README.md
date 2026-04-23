# 개인 정보 식별 모델 학습

> **Summary** — Methodology log and retrospective for training the
> Korean-language PII identification model. Covers the full pipeline:
> DeepSpeed ZeRO-2 + fp16 parallel training config, LoRA adapter setup
> (r=16, alpha=32, all attention and MLP modules), `TrainingArguments`
> hyperparameters and step calculation, training logs over 1,200 steps,
> checkpoint saving, LoRA merge workflow against `Llama-3-8B` and
> `Llama-3.1-8B` bases, and TensorBoard metric inspection. Closes with a
> retrospective on which hyperparameters actually matter (total batch
> size, learning rate) and why evaluation during training is
> non-negotiable. Typos found in later review were corrected inline and
> logged at the bottom.
>
> **Language**: Korean · **작성일**: 2024년 8월

## 개요

개인 정보 식별 모델 제작 방법을 기록

## 모델 현황

모델의 학습 데이터는 이전 문서인 데이터셋에 상세히 기록하였다.

모델마다 갯수는 동일하나, 동일한 데이터를 사용하였다고 할 수는 없다.

train/eval 데이터셋을 0.9, 0.1 비중으로 분할하는 과정에서 데이터셋을 shuffle하기 때문이다. 다만 이것으로 모델의 성능이 결정적으로 차이난다고 할 수 있을지는 의문이다.

또한 LIMA 논문 테스트를 위한 풀파인튜닝 진행 시, 전체 데이터셋을 사용하지 않고 일부 데이터셋만 사용한 모델도 있다.

아래는 최종 버전으로 학습을 완료한 모델 목록이다.

> **Note**: exaone에 추가 학습을 진행할 모델을 준비중이다. (8/26까지 준비 목표)

![](./assets/media/image7.png)

모든 모델을 평가할 예정은 아니고, postfix가 sft인 모델을 추려 최종 평가를 진행 할 예정이다.

또한 범위를 좁혀 비교 할 수 있도록 일부 모델을 별도로 준비하였다.

7월까지 스터디를 진행하며 테스트 버전 모델 또한 보관중이며, 이들 중 몇 개를 선정하여 평가를 진행할 예정이다.

다만 이 모델들은 현재 분류한 테스트 셋을 학습하였을 확률이 있어, 이를 감안해야 한다.

![](./assets/media/image1.png)

실제 모델 파일의 상세한 내용은 문서 하단 "모델 저장" 및 "모델 머지" 항목 참조

## 학습 방법

### DeepSpeed

DeepSpeed를 이용하여 Parallel training

fp16 부동소수점에 ZeRO 2 Optimizer 사용

total batch는 mini_batch * grad_step * world_size로 계산하여 적용하도록 구현

```python
_default_dsconfig_zero2_fp16 = {
    "train_batch_size": 8,
    "train_micro_batch_size_per_gpu": 8,
    "gradient_accumulation_steps": 4,
    "fp16": {
        "enabled": True,
        "loss_scale": 0,
        "loss_scale_window": 1000,
        "hysteresis": 2,
        "min_loss_scale": 1,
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
            "pin_memory": True,
        },
    },
    "steps_per_print": 1,
    "wall_clock_breakdown": False,
}


def get_zero2_fp16(
    train_micro_batch_size_per_gpu: int,
    gradient_accumulation_steps: int,
    world_size: int,
) -> dict:
    dsconfig = _default_dsconfig_zero2_fp16
    dsconfig["train_batch_size"] = train_micro_batch_size_per_gpu * world_size * gradient_accumulation_steps
    dsconfig["train_micro_batch_size_per_gpu"] = train_micro_batch_size_per_gpu
    dsconfig["gradient_accumulation_steps"] = gradient_accumulation_steps
    return dsconfig
```

### LoRA

모델 경량화를 위하여 LoRA 어댑터 사용

rank 16, alpha 32, dropout 0.1, 모든 모듈에 LoRA 적용

```python
from peft import LoraConfig

peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=['q', 'k', 'v', 'o', 'gate_proj', 'up_proj', 'down_proj'],
    bias="none",
    use_rslora=True,
    task_type="CAUSAL_LM",
)
model.add_adapter(peft_config)
```

### TrainingArgument

거의 모든 모델은 4개의 GPU, GPU당 배치사이즈 8, 학습 하강 스텝 4, 8 * 4 * 4 = 128 total batch로 학습을 진행하였다.

배치사이즈가 더 늘어나면 간헐적으로 out of memory 에러가 발생하였다.

epoch는 데이터셋을 한 번 돌리는 것으로, 데이터셋의 크기에 따라 1~10 사이로 조절하였다.

학습률은 1e-5, warmup은 없으며, optimizer는 AdamW, beta1은 0.9, beta2는 0.95, weight_decay는 0.1로 설정하였다.

evaluation은 epoch당 10번 동작하도록 계산하였다.

체크포인트는 epoch가 끝나면 저장하고 가장 마지막 3 개의 체크포인트를 유지하도록 설정하였다.

deepspeed 설정은 위에서 설정한 json dict로 입력 가능하다.

```python
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=mini_batch_size,
    gradient_accumulation_steps=grad_step,
    num_train_epochs=epoch_size,
    learning_rate=1e-5,
    weight_decay=0.1,
    lr_scheduler_type='linear',
    logging_dir="./logs",
    logging_steps=1,
    eval_strategy='steps',
    eval_steps=eval_steps,
    save_strategy='epoch',
    save_total_limit=3,
    warmup_steps=0,
    adam_beta1=0.9,
    adam_beta2=0.95,
    max_steps=-1,
    local_rank=-1,
    gradient_checkpointing=True,  # Gradient checkpointing 사용
    # bf16=True,
    fp16=True,
    deepspeed=dsconfig,
    remove_unused_columns=True,
)
```

### Step Calculator

GPU당 배치사이즈와 하강 스텝, GPU의 갯수, epoch 수를 기반으로 전체 학습 스텝을 계산 가능하며, 이를 통해 epoch당 evaluation 횟수도 계산이 가능하다.

이를 구현하여 TrainingArgument에 반영 가능하다.

```python
from pkg.utils.calcutils import print_training_steps

train_size = len(train_data)
mini_batch_size = 8
grad_step = 4
world_size = 4
full_batch_size = mini_batch_size * grad_step * world_size
total_steps_per_epoch = train_size // full_batch_size
num_evaluations_per_epoch = 10
epoch_size = 4
eval_steps = total_steps_per_epoch // num_evaluations_per_epoch

print_training_steps(
    train_size,
    epoch_size,
    mini_batch_size,
    grad_step,
    world_size,
    num_evaluations_per_epoch,
)
```

리소스를 계산하여 출력하는 함수

```python
def print_training_steps(
    train_size,
    epoch_size,
    per_device_train_batch_size,
    gradient_accumulation_steps,
    world_size,
    eval_count_per_epoch,
):
    total_batch_size = per_device_train_batch_size * gradient_accumulation_steps * world_size
    steps_per_epoch = train_size // total_batch_size
    eval_per_epoch = steps_per_epoch // eval_count_per_epoch

    print(f'-------------------------------------------------------')
    print("### dataset")
    # 데이터셋의 row 갯수
    print(f'dataset_size (1 epoch): {train_size}')
    # 에포크 수
    print(f'epoch count: {epoch_size}')
    # 전체 데이터 = row*epoch
    print(f'total dataset size: {train_size * epoch_size}')

    print(f'-------------------------------------------------------')
    print("### training param")
    # gpu 1개당 배치사이즈 = 데이터 row 수
    print(f'per_device_train_batch_size: {per_device_train_batch_size}')
    # 하강학습할 스텝의 갯수
    print(f'gradient_accumulation_steps: {gradient_accumulation_steps}')
    # gpu 갯수
    print(f'world size (GPU): {world_size}')

    print(f'-------------------------------------------------------')
    print("### batch size")
    # 전체 배치 사이즈 = per_device_train_batch_size * gradient_accumulation_steps * world_size
    print(f'토탈 배치 사이즈: 하강 학습 시 가중치 업데이트: {total_batch_size}')
    # 하나의 gpu의 배치 사이즈 = per_device_train_batch_size * gradient_accumulation_steps
    print(f'미니 배치 사이즈: 하나의 GPU에서 학습: 가중치 업데이트는 GPU 갯수를 모아서: {per_device_train_batch_size * gradient_accumulation_steps}')

    print(f'-------------------------------------------------------')
    print("### learning step")
    print(f'에포크당 스텝(토탈 배치 사이즈): {steps_per_epoch}')
    print(f'전체 스텝(에포크당스탭 * 에포크): {steps_per_epoch * epoch_size}')
    print(f'에포크당 evaluation 스텝 간격: 1에포크에 10번: {eval_per_epoch}')  # 20 eval per epoch
    print(f'-------------------------------------------------------')
```

Calculator 로그

![](./assets/media/image6.png)

### Training Log

스텝 별 손실율(loss), 기울기(grad_norm), 학습률(lr)이 순차적으로 출력

학습이 진행됨에 따라 수치가 감소됨

아래는 처음 다섯 스텝과 마지막 다섯 스텝의 로그를 발췌하여 첨부

```text
0%| | 0/1200 [00:00<?, ?it/s]
0%| | 1/1200 [00:31<10:29:46, 31.51s/it]
{'loss': 2.7401, 'grad_norm': 4.209286212921143, 'learning_rate': 9.991666666666668e-06, 'epoch': 0.0}
0%| | 1/1200 [00:33<10:29:46, 31.51s/it]
0%| | 2/1200 [01:05<10:58:24, 32.98s/it]
{'loss': 2.699, 'grad_norm': 4.209286212921143, 'learning_rate': 9.991666666666668e-06, 'epoch': 0.01}
0%| | 2/1200 [01:05<10:58:24, 32.98s/it]
0%| | 3/1200 [01:35<10:30:59, 31.63s/it]
{'loss': 2.563, 'grad_norm': 4.333034515380859, 'learning_rate': 9.983333333333333e-06, 'epoch': 0.01}
0%| | 3/1200 [01:35<10:30:59, 31.63s/it]
0%| | 4/1200 [02:05<10:18:39, 31.04s/it]
{'loss': 2.5557, 'grad_norm': 3.8955798149108887, 'learning_rate': 9.975000000000002e-06, 'epoch': 0.01}
0%| | 4/1200 [02:05<10:18:39, 31.04s/it]
0%| | 5/1200 [02:35<10:10:19, 30.64s/it]
{'loss': 2.5813, 'grad_norm': 3.8955798149108887, 'learning_rate': 9.975000000000002e-06, 'epoch': 0.01}
{'loss': 1.2624, 'grad_norm': 1.266222596168518, 'learning_rate': 6.666666666666668e-08, 'epoch': 2.99}
100%|█████████▉| 1195/1200 [13:01:07<02:33, 30.69s/it]
100%|█████████▉| 1196/1200 [13:01:38<02:02, 30.66s/it]
{'loss': 1.2295, 'grad_norm': 1.2857093811035156, 'learning_rate': 5.833333333333334e-08, 'epoch': 2.99}
100%|█████████▉| 1196/1200 [13:01:38<02:02, 30.66s/it]
100%|█████████▉| 1197/1200 [13:02:08<01:31, 30.63s/it]
{'loss': 1.2758, 'grad_norm': 1.2192953824996948, 'learning_rate': 5.0000000000000004e-08, 'epoch': 2.99}
100%|█████████▉| 1197/1200 [13:02:08<01:31, 30.63s/it]
100%|█████████▉| 1198/1200 [13:02:39<01:01, 30.65s/it]
{'loss': 1.2589, 'grad_norm': 1.3519368171691895, 'learning_rate': 4.166666666666667e-08, 'epoch': 3.0}
100%|█████████▉| 1198/1200 [13:02:39<01:01, 30.65s/it]
100%|█████████▉| 1199/1200 [13:03:10<00:30, 30.65s/it]
{'loss': 1.3853, 'grad_norm': 1.5470572710037231, 'learning_rate': 3.333333333333334e-08, 'epoch': 3.0}
100%|█████████▉| 1199/1200 [13:03:10<00:30, 30.65s/it]
100%|██████████| 1200/1200 [13:03:40<00:00, 30.64s/it]
{'loss': 1.2857, 'grad_norm': 1.1702288389205933, 'learning_rate': 2.5000000000000002e-08, 'epoch': 3.0}
```

## 체크포인트 저장

학습 과정에서 체크포인트를 저장하는데, 어댑터의 weight만 저장하는 것이 아니라, local rank(개별 gpu 장비, LoRA의 Rank와 다름 주의)의 상태 정보를 같이 저장한다.

저장된 상태 정보를 토대로 체크포인트 스텝부터 학습을 재개하거나 학습을 마칠 수 있다.

![](./assets/media/image4.png)

## 모델 저장

학습을 마친 모델을 저장하는 경우, 가중치를 저장하게 된다.

위 체크포인트 저장에서 불필요한 상태 정보 파일을 모두 지우고, 모델 정보만 저장한다.

현재 코드 구현 상 어댑터 저장 시 config, tokenizer는 저장하지 않는 것으로 구현했다.

![](./assets/media/image9.png)

save_pretrained() 를 실행하면 LoRA 어댑터의 가중치를 저장한 safetensor 확장자 파일이 생성된다.

```python
import traceback

target_path = './model_saved'

try:
    trainer = Trainer(
        model=model,
        args=train_args,
        data_collator=data_collator,
        train_dataset=td,
        eval_dataset=ed,
    )
    train_result = trainer.train()
    print(train_result)
except Exception as e:
    print(f"error \t train \t {e}")
    traceback.print_exc()
    exit(0)

model.save_pretrained(
    target_path,
    from_pt=True,
)
```

이를 hexedit으로 열어보면 모델 레이어에 대한 가중치값이 저장되어 있음을 확인 할 수 있다.

![](./assets/media/image14.png)

Decoded Text는 다음과 같다. 레이어, 모듈, 부동소수점 타입, 텐서 쉐이프, 오프셋과 같은 값이 저장되어 있으며, 아래쪽에는 실제 가중치 텐서가 저장되어 있음을 확인 할 수 있다.

![](./assets/media/image13.png)

이를 하나로 합치는 작업도 가능한데, 기본 모델에 가중치를 더해주는 방식으로 모델을 합칠 수 있다.

## 모델 머지

현재 모델 평가 및 서비스를 위하여 merge를 마친 모델을 사용하고 있다.

기본 모델이 삭제되는 경우 adapter만으로 사용이 불가능하기 때문에 학습을 마친 모든 모델을 머지하여 사용중이다.

위에서 저장한 어댑터 가중치를 베이스모델에 합쳐주는 작업을 진행한다.

아래 model_saved 폴더는 어댑터만 저장한 폴더이고, lora 어댑터를 풀어서 기본 모델에 합친 것을 model_save_merged 폴더에 저장하였다.

![](./assets/media/image5.png)

베이스모델의 config와 토크나이저, 어댑터의 merge_and_unload() 로 베이스 모델과 동일한 레이어의 모델을 얻을 수 있다.

```python
from transformers import AutoTokenizer, AutoConfig
from peft import AutoPeftModelForCausalLM

pathset = [
    {  # 00
        'base_model_path': 'meta-llama/Meta-Llama-3-8B',
        'adapter_path': './llama3-8b-base/model_saved',
        'target_path': './llama3-8b-base/model_save_merged',
    },
    {  # 01
        'base_model_path': 'meta-llama/Meta-Llama-3.1-8B',
        'adapter_path': './llama3.1-8b-base/model_saved',
        'target_path': './llama3.1-8b-base/model_save_merged',
    },
    {  # 02
        'base_model_path': 'meta-llama/Meta-Llama-3-8B',
        'adapter_path': './llama3-8b-v3-sft/model_saved',
        'target_path': './llama3-8b-v3-sft/model_save_merged',
    },
    {  # 03
        'base_model_path': 'meta-llama/Meta-Llama-3.1-8B',
        'adapter_path': './llama3.1-8b-v3-sft/model_saved',
        'target_path': './llama3.1-8b-v3-sft/model_save_merged',
    },
    {  # 04
        'base_model_path': 'meta-llama/Meta-Llama-3-8B',
        'adapter_path': './llama3-8b-v3-deepmind-math/model_saved',
        'target_path': './llama3-8b-v3-deepmind-math/model_save_merged',
    },
    {  # 05
        'base_model_path': 'meta-llama/Meta-Llama-3.1-8B',
        'adapter_path': './llama3.1-8b-v3-deepmind-math/model_saved',
        'target_path': './llama3.1-8b-v3-deepmind-math/model_save_merged',
    },
    {  # 06
        'base_model_path': './llama3-8b-v3-deepmind-math/model_save_merged',
        'adapter_path': './llama3-8b-v3-dm-kr-math/model_saved',
        'target_path': './llama3-8b-v3-dm-kr-math/model_save_merged',
    },
    {  # 07
        'base_model_path': './llama3.1-8b-v3-deepmind-math/model_save_merged',
        'adapter_path': './llama3.1-8b-v3-dm-kr-math/model_saved',
        'target_path': './llama3.1-8b-v3-dm-kr-math/model_save_merged',
    },
    {  # 08 : llama3 8b / deepmind + sft
        'base_model_path': './llama3-8b-v3-deepmind-math/model_save_merged',
        'adapter_path': './llama3-8b-v3-dm-sft/model_saved',
        'target_path': './llama3-8b-v3-dm-sft/model_save_merged',
    },
    {  # 09 : llama3 8b / deepmind + krmath + sft
        'base_model_path': './llama3-8b-v3-dm-kr-math/model_save_merged',
        'adapter_path': './llama3-8b-v3-dm-kr-sft/model_saved',
        'target_path': './llama3-8b-v3-dm-kr-sft/model_save_merged',
    },
]


def idx_to_path(idx: int):
    return (
        pathset[idx]['base_model_path'],
        pathset[idx]['adapter_path'],
        pathset[idx]['target_path'],
    )


from con import idx_to_path

model_id = 9
base_model_path, adapter_path, target_path = idx_to_path(model_id)
print(f"base_model: {base_model_path}")
print(f"adapter: {adapter_path}")
print(f"merged target: {target_path}")

peft_model = AutoPeftModelForCausalLM.from_pretrained(adapter_path)
print(type(peft_model))

# lora adapter merge
merged_model = peft_model.merge_and_unload()
print(type(merged_model))

# save merged model
merged_model.save_pretrained(target_path)

# load config from base model
config = AutoConfig.from_pretrained(base_model_path)
config.save_pretrained(target_path)

# load tokenizer from base model
tokenizer = AutoTokenizer.from_pretrained(base_model_path)
tokenizer.save_pretrained(target_path)
```

## 지표 확인: tensorboard

텐서보드를 이용하여 학습 결과 로그를 그래프로 확인 할 수 있다.

다음과 같이 로그 폴더를 지정하여 실행하면 localhost:6006으로 텐서보드가 동작한다

![](./assets/media/image2.png)

학습 지표를 그래프로 확인 할 수 있다.

![](./assets/media/image12.png)

학습 중간 평가 지표도 확인 가능하다.

![](./assets/media/image10.png)

## 결론

### 학습을 위한 파라미터를 전부 다 알 필요는 없다.

DeepSpeed, LoRA, Argument에 대한 내용 전체를 이해하는 것은 쉽지 않다.

핵심이 되는 내용만 알고 사용하면 시간을 절약 할 수 있다.

트레이닝 수행 시간이 짧은 경우에는 4~5시간, 긴 경우에는 며칠 이상이 걸리는데, 중간에 자투리 시간에 필요한 것을 하나씩 찾아가는 것도 방법으로 생각된다.

작성한 내용은 모두 오픈소스로 예제가 제공되며, 작성된 예제만 따라서 해도 나쁘지 않은 결과를 얻을 수 있고, 사실 조정한다고 해서 뭐가 더 나아지는지 알기 쉽지 않다.

> **Note**: 위 학습 방법에 대한 자세한 내용은 Note 문서에 기록해 두었습니다.

### 하지만 일부 파라미터는 매우 중요하다.

일부 파라미터의 수치를 잘못 설정하면 모델이 이상해지거나, 학습 도중에 oom으로 터지는 경우가 발생한다.

#### total batch size

oom의 경우에는 모델 학습 시작 시점에 발생하는 경우도 있으나, 학습 중간에 발생하는 경우도 있기 때문에 조심해야 한다.

아래 스크린샷은 학습 초기에 oom으로 종료되었는데, 실제 데이터 불러오는 시간만 한시간 이상 소요되었다.

화가 나서 스크린샷을 찍지 못하였는데, 3일 학습한 내용이 oom으로 저장되지 않았던 경우도 있었다.

![](./assets/media/image3.png)

oom 방지를 위하여 전체 step을 계산하여 메모리 사용량을 계산기로 때려서 예측하고 있다.

#### learning rate

또한 학습률을 잘못 설정하면, 비정상적으로 학습률이 떨어져 학습을 더이상 진행하지 않는 경우도 발생한다.

학습 지표를 통해 이를 확인 할 수 있으며, 이런 경우엔 학습이 조기종료됨을 알 수 있다.

![](./assets/media/image8.png)

![](./assets/media/image11.png)

사람들이 많이 사용하는 값은 이유 있지 않을까 생각한다.

### Evaluation은 중요하다

학습 중간에 Evaluation으로 모델의 성능을 평가 할 수 있다.

모델은 학습한 내용에 대한 예측은 비교적 정확하게 할 수 있으나, 학습하지 않은 내용을 학습한 것과 동일한 수준으로 예측하는 것이 쉽지 않다.

이 지표를 통하여 overfit, underfit을 확인 할 수 있기 때문에, evaluation을 항상 체크하는 것이 중요하다.

## Appendix

### 실제 학습 / 머지 스크립트

> 이 서브섹션은 원본 문서 작성 이후 보강된 것으로, 본문이 구조로 기술한 학습·머지 과정의 실제 소스를 대표 파일 2개로 함께 두는 목적이다.

- [`./code/train.sft.py`](./code/train.sft.py) — SFT 학습 스크립트. 본문의 DeepSpeed 실행 명령(`deepspeed ... train.sft.py`)이 호출하는 파일이다. 모델/토크나이저 로드 → LoRA config → Dataset load → `TrainingArguments` → `Trainer.train()`의 흐름을 담고 있다. 데이터셋 경로의 `bespin-` prefix만 `pii-`로 마스킹.
- [`./code/save_peft_lora.py`](./code/save_peft_lora.py) — LoRA 어댑터 → base model 머지 함수. 본문 "모델 머지" 섹션의 `pathset` 반복이 각 `(adapter_path, target_path)` 쌍에 대해 이 함수를 호출하는 구조다.

---

## 본문 수정 내역

원본에서 발견된 명백한 오탈자는 본문에 직접 반영했습니다.

### 오탈자

- `학습 하강 스템` → `학습 하강 스텝` (TrainingArgument 섹션 도입부)
- `학습지 진행됨` → `학습이 진행됨` (Training Log 섹션 도입부)
- `tonkenizer` → `tokenizer` (모델 저장 섹션 도입부)

## 사후 관찰 (post-hoc observations)

아래 항목은 원본 본문의 **오류**가 아니라, 이후 리뷰 과정에서 떠오른 **기술적 판단에 대한 관찰**입니다. 당시 해당 선택의 배경(호환성, 학습 결과 검증 상태 등)을 확정할 수 없고, 코드가 의도대로 동작했던 것으로 보이므로 본문은 그대로 보존하고 별도로만 기록합니다.

### `target_modules=['q', 'k', 'v', 'o', ...]`의 모듈명 표기

Llama 계열의 실제 모듈명은 `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`다. PEFT의 `LoraConfig`는 `target_modules`를 **substring matching**으로 처리하므로 `'q'`는 `q_proj`에, `'k'`는 `k_proj`에 각각 정상 매칭된다 — 즉 코드는 의도대로 동작한다.

다만 접두사가 짧으면 다른 아키텍처에서는 의도하지 않은 모듈에도 매칭될 수 있다(예: `'o'`가 `o_proj`뿐 아니라 `output_projection`, `rotary_emb_o` 같은 이름과도 매칭될 여지). 이식성 관점에서는 풀네임 사용이 일반적으로 권장된다.

### H100에서 `fp16=True` / `bf16=True` 주석 처리

Hopper 아키텍처(H100)는 bf16을 native로 지원하므로, 동일한 처리량에서 bf16이 fp16 대비 수치 안정성(더 넓은 지수 표현)에서 유리하다는 점이 Hopper 공개 이후 학습 실무에서 자주 언급된다.

본 학습에서는 fp16으로 학습이 완주되었고, DeepSpeed ZeRO-2 설정에 `loss_scale`, `hysteresis`, `min_loss_scale` 등 fp16 안정화 파라미터가 같이 맞춰져 있어 수치적으로 성립한 상태였다. bf16 전환이 당시 trivial했을지(파이프라인 호환성 이슈 등) 판단 근거는 기록되어 있지 않다. 동일 하드웨어에서 재학습을 고려할 경우 우선 검토할 항목.
