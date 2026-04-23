"""
# llama3 양자화 코드
https://llama.meta.com/docs/how-to-guides/quantization/
https://docs.vllm.ai/en/latest/quantization/auto_awq.html
https://github.com/casper-hansen/AutoAWQ
https://github.com/casper-hansen/AutoAWQ/blob/main/examples/quantize.py

여기서는 autoawq를 이용한 양자화를 진행해본다
```bash
pip install autoawq
```

INT4 GEMM vs INT4 GEMV vs FP16
There are two versions of AWQ: GEMM and GEMV. Both names relate to how matrix multiplication runs under the hood. We suggest the following:

GEMV (quantized): 20% faster than GEMM, only batch size 1 (not good for large context).
GEMM (quantized): Much faster than FP16 at batch sizes below 8 (good with large contexts).
FP16 (non-quantized): Recommended for highest throughput: vLLM.

large context를 지원하기 위하여 GEMM으로
"""

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_path = 'meta-llama/Meta-Llama-3-8B'
target_path = "./llama-3-8b-awq"

from awq import AutoAWQForCausalLM
"""
# waiting bugfix: 
- https://github.com/huggingface/transformers/issues/32420
- transformers version issue
"""
model = AutoAWQForCausalLM.from_pretrained(
    model_path, **{"low_cpu_mem_usage": True, "use_cache": False}
)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model.to(device)  # 모델을 GPU로 이동

# 패딩 토큰 설정
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

quant_config = { "zero_point": True, "q_group_size": 4096, "w_bit": 4, "version": "GEMM" }

print(model)
# Quantize
model.quantize(tokenizer, quant_config=quant_config)

# Save quantized model
model.save_quantized(target_path)
tokenizer.save_pretrained(target_path)
from transformers import AutoConfig
config = AutoConfig.from_pretrained(model_path)
config.save_pretrained(target_path)

# tokenizer = AutoTokenizer.from_pretrained(model_path)
# tokenizer.save_pretrained(target_path)


# model.base_model.save_pretrained(target_path)

# WANDB_DISABLED=true TORCH_CUDA_ARCH_LIST=1,2,3,4 CUDA_VISIBLE_DEVICES=1,2,3,4 deepspeed --num_gpus 4 train_sample.py

# WANDB_DISABLED=true TORCH_CUDA_ARCH_LIST=0,1,2,3 CUDA_VISIBLE_DEVICES=0,1,2,3 deepspeed --num_gpus 4 train_peft.py 

# CUDA_VISIBLE_DEVICES=6 python conv_awq.py