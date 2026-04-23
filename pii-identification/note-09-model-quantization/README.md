# Model Quantization

> **Summary** — Methodology log and retrospective for model quantization techniques explored during the Korean PII identification project. Surveys `bitsandbytes`, GPTQ, and AWQ as the commonly used libraries, notes open questions about LoRA-adapter compatibility and combining quantization with TP/PP/ZeRO-3, and attaches a working AutoGPTQ quantization script targeting `meta-llama/Meta-Llama-3-8B` (bits=8, group_size=4096). AWQ is flagged as broken after a transformers upgrade; GPTQ saves but does not reload. The body is preserved as originally written; an Errata section records issues surfaced in later review.
>
> **Language**: Korean · **작성일**: 2024년 7월

transformers에 잘 정리된 것이 있음

![](./assets/media/image1.png)

bitsandbytes, gptq, awq를 많이 쓰는거로 보이는데.

자세한 이해가 필요함

양자화는 보통 base-model을 pretrain 한 후 양자화하여 저장하는데.

lora 어댑터 없이 양자화 되는게 맞는 지 모르겠고.

tp + pp + quantization, zero3+quantization같이 다른 방법으로도 많이 쓰는 것 같은데.

이건 방법론이긴 한데 모델을 만들지 않는 이상 크게 필요하지는 않은 듯

모델 불러와서 학습하고 저장하는 방법만 알고 시작해도 됨

## AWQ

transformers 버전 업데이트 이후 패키지 문제 있는것 확인

버그수정중

## GPTQ

양자화 저장은 했으나 이걸 다시 불러오는게 안되는 이유를 모름

찾아봐야함. 집중력 저하

"""

# gptq 양자화 코드

<https://llama.meta.com/docs/how-to-guides/quantization/>

<https://github.com/AutoGPTQ/AutoGPTQ>

<https://colab.research.google.com/drive/1_TIrmuKOFhuRRiTWN94iLKUFu6ZX4ceb?usp=sharing#scrollTo=RkU58PaRjMXC>

gptq quantization

```bash
pip install auto-gptq --no-build-isolation
```

"""

```python
model_path = 'meta-llama/Meta-Llama-3-8B'
target_path = "./llama-3-8b-gptq"

from transformers import AutoTokenizer, AutoModelForCausalLM
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
import torch

# 장치 설정 (cuda가 가능하면 cuda로, 그렇지 않으면 cpu로 설정)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

quantize_config = BaseQuantizeConfig(
    bits=8,
    group_size=128,
    desc_act=False, # set to False can significantly speed up inference but the perplexity may slightly bad
)

# load un-quantized model, by default, the model will always be loaded into CPU memory
model = AutoGPTQForCausalLM.from_pretrained(model_path, quantize_config, torch_dtype=torch.float16, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

# print(model)
model.to(device) # 모델을 GPU로 이동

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
```

## Appendix

### 실제 변환 스크립트

> 본문에서 설명한 AWQ / GPTQ 변환을 실제로 수행한 스크립트를 함께 둔다. 본문 코드 발췌와 달리 CLI 인자 파싱과 경로 처리 등 실행 가능한 형태로 정리되어 있다.

- [`./code/conv_awq.py`](./code/conv_awq.py) — `autoawq`를 이용해 base 모델을 AWQ 4-bit로 변환하고 저장.
- [`./code/conv_gptq.py`](./code/conv_gptq.py) — `auto-gptq`를 이용한 GPTQ 변환 스크립트.

본문 Errata에 남긴 "AWQ 미해결 / GPTQ 재로딩 실패" 항목은 이 스크립트로 해결되지 않았다 — 당시의 시도를 그대로 보존하는 목적.

---

## Errata (보완 사항, 본문 미반영)

- **AWQ 상태가 미해결**: "transformers 버전 업데이트 이후 패키지 문제" 이후 후속 조치가 본문에 없음. 실제로 수정/해결했는지, 어떤 버전 조합에서 동작했는지 추후 기록 필요.
- **GPTQ 재로딩 실패 원인 미조사**: `save_quantized` 이후 재로딩이 되지 않는다는 관찰만 있고 원인 분석이 없음. `AutoGPTQForCausalLM.from_quantized` 사용 여부, device_map/safetensors 경로 문제 여부를 확인 필요.
- **LoRA 어댑터와 양자화 결합 여부 미확인**: 본문에 "lora 어댑터 없이 양자화 되는게 맞는 지 모르겠고" 라는 의문만 남김. 실제 워크플로(어댑터 머지 후 양자화 vs 양자화된 base에 어댑터 attach)에 대한 결정이 이후 문서에 반영되었는지 연결 필요.
