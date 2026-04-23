# vLLM 테스트

> **Summary** — Evaluation report for vLLM-based serving of the PII identification model, comparing vLLM throughput against a plain `transformers`-based inference loop over 100 sensitive-text samples (50–2000 characters) on a single GPU. Covers install/compat notes (vLLM + TRL collision fix on torch/CUDA 12.1), LoRA-merged vs GGUF model loading, PagedAttention rationale, and 10-iteration elapsed-time measurements showing vLLM finishing all iterations in roughly 22 s each while the plain loop takes over 10 minutes per iteration. Notable for framing the choice of vLLM over SGLang on stability grounds as of mid-2024 and for documenting a concrete package-collision workaround. Typos and incomplete sentences found in later review were corrected inline and logged at the bottom; an Errata section records separate issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 6월

## Purpose

일반 추론 방법으로 서비스를 제공하는 테스트를 진행하였을 때 추론에 대한 성능이 좋지 않았음

- 100건의 데이터셋을 추론하는데 평균 약 10분의 시간 소요

  - 신규 학습 모델에서 100건의 신규 데이터셋을 학습하는 파이프라인 20회 이상 구동

- Inference 구현하는 방법의 문제였을 수 있음

  - 기술 역량 및 구현 시간의 부족

- 단일 GPU만 사용

  - 여러 GPU를 병렬로 사용하는 방법의 난이도가 높음

vLLM 오픈 소스 프로젝트를 이용하여 추론 성능과 병렬 처리를 사용할 수 있음

- Paged Attention 기법

  - OS의 Paging 기법과 유사한 방법으로 GPU의 데이터를 CPU에 적재하여 추론 성능 향상

또한 2024년 6월 현재, 모델의 추론 서비스의 성능과 안정성이 가장 보장되는 것으로 보임

- 현재, Radix Attention을 이용한 SGL은 성능은 뛰어나지만 안정성이 부족하다는 내용 확인

따라서 안정적인 서빙을 위한 vLLM 환경 구축 및 성능 테스트를 진행

## Reference

- <https://github.com/vllm-project/vllm>
- <https://arxiv.org/pdf/2309.06180>

## 테스트 조건

### 테스트 데이터

100 건의 민감 정보를 포함한 데이터를 준비. 문장의 길이는 약 50자에서 2000자 내외

### 모델

동일한 모델 정의. 현재 가장 안정적인 추론 결과를 보여주는 모델 설정

### 추론 방법

100 건의 데이터를 순회하며 추론 진행

- 모델을 불러오는 시간과 프롬프트 인스트럭션을 추가하는 시간은 계산하지 않음

한 프로세스에서 추론을 반복하여 10회 진행하며 각 회차의 시간을 기록

- 반복 추론 시 gpu cache와 성능 차이를 확인하기 위함

단일 GPU 사용

- 병렬 처리에 대한 케이스는 무시

## 테스트 예외

### 추론 정확도 무시

성능을 확인하는 목적의 테스트이므로, 텍스트의 정확도 무시

## 테스트 수행

동시에 테스트 코드를 실행

![](./assets/media/image1.png)

### 테스트 결과

프로세스를 동시에 실행

![](./assets/media/image8.png)

일반 추론 1회가 끝나기 전에 vLLM 추론이 끝남.

![](./assets/media/image6.png)

vllm 추론의 경우 각 회차당 약 22초 소요

![](./assets/media/image3.png)

일반 추론의 경우 1회 약 10분 이상의 시간 소요

![](./assets/media/image4.png)

![](./assets/media/image2.png)

## 테스트 결과: vllm을 사용해야 하는 이유

### 빠른 추론 속도

- transformers package에서 제공하는 추론과는 속도의 차이가 매우 큼
- vllm이 제공하는 여러 기법으로 추론 속도 개선 가능성의 여지가 있음

### 병렬 처리

- ray cluster를 이용한 병렬 추론 가능

  - 병렬 처리에 대한 구현 난이도가 낮아져 추론 성능 향상 기대

### 프롬프트 인스트럭션 캐싱

- vllm은 사용하는 인스트럭션에 대한 캐싱 가능

  - PII모델은 반복적인 인스트럭션을 사용하므로 성능 향상 기대

## Appendix

### Install

가이드 문서에 따르면, cuda 12.1의 경우 pip install로 쉽게 설치가 가능하다고 함

```bash
pip install vllm
```

### Avoid package collision: TRL

vllm 패키지 설치 후, trl 패키지에서 다음 에러 발생

```text
cannot import name 'top_k_top_p_filtering' from 'transformers'
```

trl 버전을 업데이트한 후 동작을 확인

```bash
### before
# 'trl': '0.7.10'

### update trl version
pip install git+https://github.com/huggingface/trl.git@7630f877f91c556d9e5a3baa4b6e2894d90ff84c

### after
# 'trl': '0.7.12.dev0'
```

### Serving(Inference)

#### 기존 추론

양자화 학습을 마친 모델을 저장하여 lora 어댑터와 merge 후 저장하여 추론 서비스 구현

문장이 길어질수록 추론 시간이 길어지고, 정확도가 떨어짐.

vLLM을 사용한다고 가정해도 정확도가 오른다는 보장은 없음.

모델 저장 코드

```python
@staticmethod
def save_lora(*, model, tokenizer, path):
    try:
        target_path = f"{path}/lora"
        os.makedirs(target_path, exist_ok=True)
        model.save_pretrained_merged(
            target_path,
            tokenizer,
            save_method='lora',
            safe_serialization=None,
        )
    except Exception as e:
        print(f"#error \t model.save_lora() \t {e}")
        raise
```

파일 구조

![](./assets/media/image5.png)

추론 소스코드: 핵심 코드만 발췌

```python
def inference_oneshot(self, text: str):
    prompt_text = self.prompts.format(text, "")
    inputs = self.tokenizer([prompt_text], return_tensors="pt")
    generated_ids = self.model.generate(**inputs, max_new_tokens=2048)
    generated_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    response = self._extract_response(generated_text)
    return response


base_model = '<REDACTED>/lora'
m, t = ModelLoader.load_inference(model_path=base_model)
inf = InferenceExecutor(model=m, tokenizer=t, prompts=alpaca_prompts)

start_time = time.time()
outputs = []
for v in raw_text:
    res = inf.inference_oneshot(v)
    outputs.append(res)
end_time = time.time()
tm_elapsed = end_time - start_time
print(f"elapsed-time: {tm_elapsed}")
```

#### vLLM 추론

기존 모델을 사용하여 추론되지 않음 확인

gguf 모델으로 변경하여 추론을 진행하니 정상 동작 확인

모델 저장 코드: 파일 저장 시 safetensor로 저장하도록 구현해둔 상태

```python
@staticmethod
def save_gguf(*, model, tokenizer, path):
    try:
        target_path = f"{path}/gguf"
        os.makedirs(target_path, exist_ok=True)
        model.save_pretrained_merged(
            target_path,
            tokenizer,
            save_method="merged_16bit",
            safe_serialization=None,
        )
    except Exception as e:
        print(f"#error \t model.save_gguf() \t {e}")
        raise
```

파일 구조

![](./assets/media/image7.png)

추론 코드: 핵심 코드만 발췌

```python
base_model = '<REDACTED>/gguf'
sampling_params = SamplingParams(temperature=0, top_p=0.9, max_tokens=2048)
llm = LLM(model=base_model)

start_time = time.time()
outputs = llm.generate(prompts, sampling_params)
end_time = time.time()
tm_elapsed = end_time - start_time
print(f"elapsed-time: {tm_elapsed}")
```

---

## 본문 수정 내역

- **띄어쓰기 교정**: `사용 할 수 있음` → `사용할 수 있음` (Purpose 섹션, 보조용언 붙여쓰기).
- **오타 교정 (문맥상 명백)**: `문장이 떨어질수록` → `문장이 길어질수록` (Appendix › Serving › 기존 추론). "문장이 떨어지다"는 한국어에서 통용되는 표현이 아니며, 뒤 문장의 "추론 시간이 길어지고" 맥락상 문장 길이 증가를 의미함이 명백.
- **공백 교정**: `merge후 저장하여` → `merge 후 저장하여` (Appendix › Serving › 기존 추론, 의존명사 `후` 띄어쓰기).

## Errata (보완 사항, 본문 미반영)

- **생산 경로 마스킹**: 추론 코드 내 모델 경로(`/data/msp/models/<timestamp>/0/0/lora`, `.../gguf`)는 내부 경로 패턴으로 판단되어 `<REDACTED>`로 치환. 재현을 원할 경우 원본 경로 구조 참고 필요.
- **이미지 내 내부 경로/콘솔 출력**: 스크린샷(image1–image8)에 파일 시스템 경로·터미널 출력이 포함되어 있을 수 있음. 이미지는 편집하지 않았으므로 공개 전 개별 검토 권장.
