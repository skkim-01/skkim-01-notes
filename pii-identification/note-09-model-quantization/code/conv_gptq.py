"""
# gptq 양자화 코드
https://llama.meta.com/docs/how-to-guides/quantization/
https://github.com/AutoGPTQ/AutoGPTQ
https://colab.research.google.com/drive/1_TIrmuKOFhuRRiTWN94iLKUFu6ZX4ceb?usp=sharing#scrollTo=RkU58PaRjMXC

gptq quantization
```bash
pip install auto-gptq --no-build-isolation
```
"""

model_path = 'meta-llama/Meta-Llama-3-8B'
target_path = "./llama-3-8b-gptq"


from transformers import AutoTokenizer, AutoModelForCausalLM
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
import torch

# 장치 설정 (cuda가 가능하면 cuda로, 그렇지 않으면 cpu로 설정)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

quantize_config = BaseQuantizeConfig(
    bits=8,
    group_size=4096,
    desc_act=False,  # set to False can significantly speed up inference but the perplexity may slightly bad
)

# load un-quantized model, by default, the model will always be loaded into CPU memory
model = AutoGPTQForCausalLM.from_pretrained(model_path, quantize_config, torch_dtype=torch.float16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

# print(model)
model.to(device)  # 모델을 GPU로 이동

quantize_examples = [
    tokenizer(
        "skkim-01. generated. gptq. quantization"
    )
]

model.quantize(quantize_examples)

# save quantized model using safetensors
print("save quantized info")
model.save_quantized(target_path, use_safetensors=True)
# print("save model")
# model.save_pretrained(target_path, from_pt= True)

print(model)