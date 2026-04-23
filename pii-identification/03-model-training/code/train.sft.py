import json
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, DataCollatorForLanguageModeling
import torch
torch.cuda.empty_cache()


# 모델과 토크나이저 로드
# model_path = 'meta-llama/Meta-Llama-3.1-8B'
model_path = 'meta-llama/Meta-Llama-3.1-8B'
# model_path = '/mnt/raid10/msp/skkim-01/.models/1.ner_full_ft/model_save_merged'
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path)

# 패딩 토큰 설정
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

from peft import LoraConfig
peft_config = LoraConfig(
    r= 16,
    lora_alpha= 32,
    lora_dropout= 0.1,
    target_modules=['q', 'k', 'v', 'o', 'gate_proj', 'up_proj', 'down_proj'],
    bias= "none",
    use_rslora= True,
    task_type= "CAUSAL_LM",
)
model.add_adapter(peft_config)

from pkg.ops.dataset_loader import DatasetLoader
dataset_path = '/mnt/raid10/msp/skkim-01/.datasets/pii-qa/train'
# dataset_path = '/mnt/raid10/msp/skkim-01/3rd/hf/python_code_instructions_18k_alpaca'
prompt = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n### Instruction:\nmask \"privasy identifiable information\"\n\n### Input:\n{}\n\n### Response:\n{}\n"
train_ratio = 0.9
print("### start... loading dataset")
ds = DatasetLoader(
    path= dataset_path,
    eos_token= tokenizer.eos_token,
    prompt= prompt,
    train_ratio= train_ratio,
)
print("### done... loading dataset")
ds.load()
print(f"[train data] {len(ds.train_dataset)}")
print(f"[valid data] {len(ds.valid_dataset)}")

train_size = len(ds.train_dataset)
mini_batch_size = 8
grad_step = 4
world_size = 4
full_batch_size = mini_batch_size * grad_step * world_size
total_steps_per_epoch = train_size // full_batch_size

num_evaluations_per_epoch = 10
epoch_size = 5
eval_steps = total_steps_per_epoch // num_evaluations_per_epoch

from pkg.utils.calcutils import print_training_steps
print(f'model: {model_path}')
print_training_steps(
   train_size,
   epoch_size,
   mini_batch_size,
   grad_step,
   world_size,
   num_evaluations_per_epoch,
)

from pkg.train_params.ds_config import get_zero2_fp16
dsconfig = get_zero2_fp16(mini_batch_size, grad_step, world_size)


training_args = {
    "output_dir": "./results",
    "per_device_train_batch_size": mini_batch_size,
    "gradient_accumulation_steps": grad_step,
    "num_train_epochs": epoch_size,
    "learning_rate": 1e-5,
    "weight_decay": 0.1,
    "lr_scheduler_type": 'linear',
    "logging_dir": "./logs",
    "logging_steps": 1,
    "eval_strategy": 'steps',
    "eval_steps": eval_steps,
    "save_strategy": 'epoch',
    "save_total_limit": 3,
    "warmup_steps": 0,
    "adam_beta1": 0.9,
    "adam_beta2": 0.95,
    "max_steps":-1,
    "local_rank":-1,
    "gradient_checkpointing":True,  # Gradient checkpointing 사용
    # bf16=True,
    "fp16":True,
    "deepspeed": dsconfig,
    "remove_unused_columns": True,
}

# train_args = TrainingArguments(
#     output_dir="./results",
#     per_device_train_batch_size=mini_batch_size,
#     gradient_accumulation_steps=grad_step,
#     num_train_epochs=epoch_size,
#     learning_rate=1e-5,
#     weight_decay=0.1,
#     lr_scheduler_type='linear',
#     logging_dir="./logs",
#     logging_steps=1,
#     eval_strategy='steps',
#     eval_steps= eval_steps,
#     save_strategy= 'epoch',
#     save_total_limit= 3,
#     warmup_steps= 0,
#     adam_beta1= 0.9,
#     adam_beta2= 0.95,
#     max_steps=-1,
#     local_rank=-1,
#     gradient_checkpointing=True,  # Gradient checkpointing 사용
#     # bf16=True,
#     fp16=True,
#     deepspeed= dsconfig,
#     remove_unused_columns=True,
# )

target_path = './model_saved'
from pkg.ops.sft_trainer import SFT, TrainingOpts, SFTOpts
trainer = SFT(sft_opt=SFTOpts(), train_opt=TrainingOpts())
trainer.train_opt.update_path(target_path)
trainer.train_opt.update_params(training_args)

train_result = trainer.train(
    model= model,
    tokenizer= tokenizer,
    target_path= target_path,
    train_data= ds.train_dataset,
    valid_data= ds.valid_dataset,
    test_data= ds.test_dataset,
)
print(train_result)

model.save_pretrained(
    target_path,
    from_pt= True    
)

# model.base_model.save_pretrained(target_path)
# WANDB_DISABLED=true TORCH_CUDA_ARCH_LIST=1,2,3,4 CUDA_VISIBLE_DEVICES=1,2,3,4 deepspeed --num_gpus 4 train_sample.py
# WANDB_DISABLED=true TORCH_CUDA_ARCH_LIST=0,1,2,3 CUDA_VISIBLE_DEVICES=0,1,2,3 deepspeed train_peft.py 
# WANDB_DISABLED=true PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 TORCH_CUDA_ARCH_LIST=0,1,2,3 CUDA_VISIBLE_DEVICES=0,1,2,3 nohup deepspeed train_peft.py > train.log 2>&1 &


"""
WANDB_DISABLED=true \
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 \
    CUDA_VISIBLE_DEVICES=0,1,2,3 \
    nohup deepspeed train.sft.py > output.log 2>&1 &
"""
