# Inference (추론)

> **Summary** — Service design document for an early FastAPI-based PII inference server. Covers the inference rationale (no-gradient forward pass for serving), the June 2024 status (split-batch inference that splits inputs longer than 512 tokens at the first newline after the boundary, accurate but slow at ~23s for a 3kb payload), the improvement milestones (tuning the split threshold, adopting vLLM for PagedAttention), and source excerpts for an `InferenceExecutor` class plus a minimal FastAPI app exposing `/ping` and `/invocations`. This is the predecessor to the vLLM-based serving stack described in `05-service-deployment/`. Typos and incomplete sentences found in later review were corrected inline and logged at the bottom; an Errata section records separate issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 6월

## Inference (추론)

학습한 모델을 이용하여 실제 서비스를 제공하기 위한 방법이다.

빠른 결과를 얻기 위하여 모델 학습에서 사용하던 경사 하강을 사용하지 않고 결과를 얻는 것을 추론이라고 한다.

현재 개발중인 PII 모델은 사용자의 이름, 이메일, 전화번호 등 민감 정보를 식별하여 마스킹 처리하는 것이 목적이다.

이를 OpenAPI 형태로 제공하여 Tibanna 서비스에서 필터를 사용 할 수 있도록 서빙하는 것이 목적이다.

## Current Status (2024. 06)

현재, 긴 문장(max_sequence_length)의 경우 모델 자체에서 컨텍스트 유지 문제로 추정되어 필터 모듈이 정상 동작하지 않을 확률이 높음을 확인하였다.

개인정보 유출 문제 발생 시 심각한 문제가 되기 때문에, 정확도 위주로 추론 서비스를 개발하였고, 일단은 꽤나 정확하게 필터된 텍스트를 제공하는 것을 확인하였다.

현재의 추론 로직은 512토큰 이상의 문장일 경우 512 토큰 다음에 제일 먼저 발생하는 개행 문자까지 문장을 분할하여 분할 배치 방식으로 추론을 진행하고 있다.

다만, 텍스트가 길어지는 경우 추론 속도가 매우 느려 현재 상태로는 서비스를 제공 할 수 없다고 판단하였다.

## Milestones

1.  추론 로직 개선

추론 로직에 대하여 토큰 갯수를 늘려가며 테스트를 진행하고자 한다. 한 번에 추론하는 문장이 길수록 추론 속도가 빠르기 때문에, 최대 분할 지점을 찾는다면 추론 속도가 개선될 것으로 보인다.

2.  vLLM 적용

- <https://github.com/vllm-project/vllm>

Paged-Attention을 적용한 vllm의 경우 일반 추론보다 적은 리소스로 더 빠른 추론이 가능하다고 하여 이를 적용하는 것이 목표이다.

## Service Details

현재 서비스를 제공하고 있는 상황은 아니다.

테스트 시점에만 python 프로세스를 생성하여 테스트하고 종료하는 방식으로 사용하고 있다.

#### HTTP Request

약 3kb 텍스트에 대한 필터를 위하여 HTTP Request를 전송하였다.

> *(이미지 보안상 제거됨 — 원본에는 `/invocations` HTTP Request 스크린샷이 있었음)*

#### HTTP Response

3kb 필터에 대한 응답을 받는 데 약 23초의 시간이 걸렸다.

> *(이미지 보안상 제거됨 — 원본에는 `/invocations` HTTP Response 스크린샷이 있었음. 아래 "필터 텍스트" 항목 참조.)*

#### 원문 텍스트

원문은 개인정보로 인하여 별도 기재하지 않음.

#### 필터 텍스트

긴 문장에 대하여 학습한 결과대로 메시지가 필터되는 것을 확인.

> **Note**: 원본 문서의 필터 텍스트 샘플(및 위 HTTP Response 스크린샷)에는 개인 PII(`[NAME]`, `[EMAIL]`, `[TEL]`, `[ADDRESS]` 등)는 모델이 정상적으로 마스킹했으나, **모델이 학습하지 않은 조직 레벨 식별자**(자사명·팀명·고객사명·GCP 프로젝트 ID·내부 운영 인시던트 세부 등)가 그대로 노출되어 있었다. 본 공개본에서는 해당 내용을 전부 제거했다 — 모델 한계에 대한 retrospective는 유지하되 실제 식별 가능 정보는 제거하기 위함.

## Appendix

#### source code) Inference Class

추론에 필요한 과정을 묶어 클래스로 제공

```python
class InferenceExecutor:
    model: any
    tokenizer: any
    prompts: str

    def __init__(self, *, model, tokenizer, prompts):
        self.model = model
        self.tokenizer = tokenizer
        self.prompts = prompts

    def _extract_response(self, text):
        split_text = text.split('### Response:\n', 1)
        if len(split_text) > 1:
            return split_text[1].strip()
        else:
            return None

    def _split_text(self, text: str, max_tokens: int = 512) -> [str]:
        parts = []
        inputs = self.tokenizer(text, return_tensors="pt", truncation=False)
        input_ids = inputs["input_ids"][0]
        if len(input_ids) <= max_tokens:
            return [text]  # No need to split

        current_position = 0
        while current_position < len(input_ids):
            split_position = current_position + max_tokens
            if split_position < len(input_ids):
                while split_position < len(text) and text[split_position] != '\n':
                    split_position += 1
                part = text[current_position:split_position].strip()
            else:
                part = text[current_position:].strip()
            parts.append(part)
            current_position = split_position
        return parts

    def inference(self, text: str):
        split_texts = self._split_text(text)
        responses = []
        for part in split_texts:
            prompt_text = self.prompts.format(part, "")
            inputs = self.tokenizer([prompt_text], return_tensors="pt")
            generated_ids = self.model.generate(**inputs, max_new_tokens=2048)
            #print(f'#dbg \t /invocations \t generated_ids')
            generated_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            #print(f'#dbg \t /invocations \t generated_text: {generated_text}')
            response = self._extract_response(generated_text)
            if response:
                responses.append(response)
        return "\n".join(responses)
```

#### source code) FastAPI

input_text의 내용을 추론하여 필터된 텍스트를 response

```python
# CUDA_VISIBLE_DEVICES=GPU-7bd0daf0-0060-5859-5bb2-e5d1949c4927
from model_loader import ModelLoader
from inference import InferenceExecutor

base_model = '/data/msp/models/20240605_113953/0/0/lora'
p = "Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.\n### Instruction:\nmask \"privasy identifiable information\"\n\n### Input:\n{}\n\n### Response:\n{}\n"

m, t = ModelLoader.load_inference(model_path = base_model)
inf = InferenceExecutor(model = m, tokenizer= t, prompts= p)

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import time

app = FastAPI()

@app.get("/ping")
def ping():
    return "pong"

@app.post("/invocations")
async def inference(request: Request):
    start_time = time.time()
    try:
        data = await request.json()
        raw_text = data['input_text']
        #print(f'#dbg \t /invocations \t input text: {raw_text}')
        ext = inf.inference(raw_text)
        end_time = time.time()
        processing_time = end_time - start_time
        print(f'#dbg \t [POST] /invocations \t elapsed: {processing_time:.2f}/n{ext}')
        return JSONResponse(content={"generated_text": ext})
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))

# serve fastapi server
import uvicorn
if __name__ == '__main__':
    uvicorn.run(app, host='0.0.0.0', port=8080)
```

---

## 본문 수정 내역

- `max_sequnece_length` → `max_sequence_length` (오타 수정, Current Status 섹션).

**보안상 제거된 이미지 및 필터 텍스트 샘플**

다음은 조직 레벨 식별자(자사·고객사·내부 프로젝트 식별자 등) 노출 우려로 제거했습니다. 본문 해당 위치에는 placeholder만 남기고, "Service Details > 필터 텍스트" 말미에 모델 한계를 설명하는 Note 블록을 추가했습니다.

- `image1` — `/invocations` HTTP Request 스크린샷
- `image2` — `/invocations` HTTP Response 스크린샷 (응답 본문의 필터 텍스트에 개인 PII는 마스킹되었으나 자사명·팀명·고객사명·GCP 프로젝트 ID 등이 원문 그대로 포함되어 있었음)
- 본문 내 필터 텍스트 샘플 일부 — 동일 사유로 삭제

## Errata (보완 사항, 본문 미반영)

- FastAPI 코드의 프롬프트 문자열에 `"privasy identifiable information"` 오타가 존재 (`privacy`가 맞음). 학습/추론 프롬프트 양쪽에 동일 표기가 일관되게 쓰였다면 모델 동작에 영향이 없으나, 학습 데이터 프롬프트와 불일치하면 품질 저하 가능. 코드 원문 보존을 위해 본문 수정 없이 기록.
- FastAPI 코드의 로그 포맷 문자열 `f'... elapsed: {processing_time:.2f}/n{ext}'`에서 `/n`은 개행 `\n`의 오타로 보임. 로그 가독성에만 영향.
- Milestones 섹션의 "추론 로직 개선" / "vLLM 적용" 번호 매김 두 항목이 각각 독립 제목처럼 쓰였으나, 본문에서는 하위 설명 문단과 분리되어 있다. 원문 구조 보존을 위해 손대지 않음.
