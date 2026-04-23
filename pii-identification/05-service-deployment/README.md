# 개인 정보 식별 모델 서비스 제공

> **Summary** — Service design document for serving the Korean-language PII identification model. Covers the current serving stack (vLLM engine wrapped in a Python `VLLMInferencer` class, FastAPI/uvicorn API server with SageMaker-compatible `/invocations` endpoint and a live model-swap `/models/set` endpoint, plus a server-rendered HTML playground) and source snippets for both layers. Closes with a retrospective on sampling-parameter complexity (temperature-0 token loops on a masking-oriented model) and an agenda for follow-up work: sampling-parameter optimization, an OpenAI-compatible API, multi-GPU concurrency, and Gradio for the UI. Typos and incomplete sentences found in later review were corrected inline and logged at the bottom; an Errata section records separate issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 8월

## 개요

개인 정보 식별 및 마스킹 모델을 제공하기 위한 방안 기록

향후 리서치 진행 방향에 대한 기록

## 제공 현황

### vllm

vllm을 이용하여 모델을 서비스한다.

vllm은 현재 가장 많이 활용되는 오픈소스중 하나로 병렬 처리, GPU 페이징을 이용한 처리 용량 및 속도 면에서 강점이 있다.

- <https://github.com/vllm-project/vllm>

### API Server

현재 모델을 선택하여 fastapi를 통해 사용 할 수 있도록 서비스를 개발하였다.

단순한 테스트용 API이며, sagemaker에서 사용 할 수 있도록 API를 구현하였다.

향후 OpenAI Compatible API를 구현하는 것이 목표이다.

### PlayGround

playground 화면을 구현하여 간단한 테스트를 제공한다.

frontend 서비스를 별도로 구현한 것이 아니라, 서버에서 html을 제공하는 방식이다.

아래와 같이 테스트를 할 수 있는 간단한 웹 화면을 제공하여 손쉽게 테스트 할 수 있다.

![](./assets/media/image2.png)

### source-code

#### vllm

vllm을 wrapping한 python class를 구현하여 사용중이다.

class 초기화 시점에 vllm 구동에 필요한 정보를 세팅하고 inference() 함수로 답변을 생성하는 간단한 코드이다.

```python
class VLLMInferencer:
    model_path: str
    llm: LLM
    sampling_params: SamplingParams

    # 클래스 초기화 함수
    def __init__(self, *, model_path, seed=3407, tensor_parallel_size=1):
        self.model_path = model_path
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.sampling_params = SamplingParams(temperature=0, max_tokens=4096, min_tokens=1)
        self.sampling_params.top_p = 0.95
        self.llm = LLM(model=model_path,
                       enable_prefix_caching=True,
                       seed=seed,
                       tensor_parallel_size=tensor_parallel_size,
                       gpu_memory_utilization=0.90,
                       max_model_len=4096,
                       trust_remote_code=True,
                       max_num_seqs=16,
                       rope_scaling={
                           "type": "yarn",
                           "factor": 8.0,
                           "original_max_position_embeddings": 8192
                       },
                       )
        self.llm.generate(prompts=warmups,
                          sampling_params=self.sampling_params)

    # AI 텍스트 생성 함수
    def inference(self, input_text: str):
        p = []
        output = []
        generated_text = ""
        p.append(prefix.format(input_text))
        output = self.llm.generate(prompts=p,
                                   sampling_params=self.sampling_params,
                                   )
        generated_text = output[0].outputs[0].text
        logform = {
            "source_text": input_text,
            "target_text": generated_text
        }
        print(json.dumps(logform, ensure_ascii=False, indent=4))
        return generated_text
```

#### FastAPI

uvicorn으로 fastapi를 실행하여 playground 화면을 제공하고 답변을 생성하고 모델을 교체하는 API를 구현하였다.

```python
# Playground 화면 제공
@app.get("/playgrounds")
async def playgrounds():
    file_path = os.path.join(os.path.dirname(__file__), "playgrounds.html")
    return FileResponse(file_path)

@app.post("/invocations")
# 답변 생성 API
async def inference(request: Request, apiKey: str = Header(None)):
    start_time = time.time()
    try:
        data = await request.json()
        raw_text = data['input_text']
        if(raw_text == ''):
            return JSONResponse(content={"generated_text": ""})
        ext = vllm.inference(raw_text)
        end_time = time.time()
        processing_time = end_time - start_time
        print(f'#dbg \t [POST] /invocations \t elapsed: {processing_time:.2f}')
        return JSONResponse(content={"generated_text": ext})
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))

# 실시간 모델 변경
@app.post("/models/set")
async def set_model(request: Request, apiKey: str = Header(None)):
    start_time = time.time()
    try:
        data = await request.json()
        new_dev_path = data['model_path']
        if(new_dev_path == ''):
            raise HTTPException(status_code=400, detail=str("INVALID PATH"))
        global vllm, base_model
        vllm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        vllm = VLLMInferencer(model_path=new_dev_path)
        base_model = new_dev_path
        end_time = time.time()
        processing_time = end_time - start_time
        print(f'#dbg \t [POST] /models/set \t elapsed: {processing_time:.2f}')
        return JSONResponse(content={})
    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=str(e))

# serve fastapi server
import uvicorn
if __name__ == '__main__':
    vllm = VLLMInferencer(model_path=base_model, tensor_parallel_size=1)
    uvicorn.run(app, host='0.0.0.0', port=8080)
```

## 결론

### 간단하면서도 어렵다

답변을 생성하기 위한 파라미터도 상당히 복잡한 편이다.

샘플링 파라미터를 조금만 바꿔도 답변의 퀄리티가 상당히 달라지는 상황이 발생하였다.

답변 생성 과정에서 동일한 토큰을 반복적으로 무한정 사용하는 경우가 발생하였는데, 리서치 결과 샘플링 파라미터를 수정하는 방법으로 해결이 가능하다고 하였다.

PII 모델의 특성 상 새로운 문장을 생성하는 것이 아니라 기존 문장의 변형 없이 일부 텍스트만 마스킹하는 것으로, 이는 창의적인 답변보다 주어진 텍스트를 잘 분류하는 것이 중요한 모델이기 때문에 temperature를 0으로 설정하여 발생하는 문제였다.

문장을 반복하거나 자주 사용하는 토큰에 페널티를 주는 방법으로 문제를 해결하려 하면 기존의 취지와는 다른 새로운 문장을 생성하는 문제가 발생한다.

아직 이 부분에 대한 정확한 해결책을 찾지 못한 상황이고 이 부분에 대한 자세한 리서치도 필요한 것으로 보인다.

### 상대적으로 시간 투자를 못하여 아쉽다

데이터셋을 만들고 모델을 학습시키는 데 집중하다보니 상대적으로 추론 서비스에 대한 리서치에 시간을 투자하지 못하였다.

일반적으로 많이 사용하는 temperature, top p, top k등의 샘플링 방식이 아닌 beam search 방식에 대한 부분도 파라미터를 보다가 처음 알게 되었다.

앞으로 여유가 있을 때마다 부족한 부분을 채워나갈 예정이다.

## Agenda

### Sampling Parameter Optimization

위의 결론에서 언급한 파라미터 수정을 상황에 맞게 수정하거나, 사용자에게 어느정도 설정이 가능하도록 API를 구현할 필요가 있어 보인다.

다음은 vllm이 제공하는 sampling parameter의 설명 일부를 발췌한 것으로 약 20개의 파라미터 설정이 필요하다. 모든 설정을 알 필요는 없으나, 모델의 목적에 맞는 설정을 찾아서 정답을 찾는 과정이 필요하다.

![](./assets/media/image3.png)

![](./assets/media/image1.png)

### OpenAI Compatible API

현재 구현한 API는 단순하게 텍스트를 입력하고 답변을 받는 방식으로 구현하였다. 이는 OpenAI에서 제공하는 방식과 상이하여 향후 사용성 문제가 발생할 수 있다.

OpenAI가 제공하는 방식인 컴플리션과 챗 기능을 구현하는 것이 필요하며, python package을 이용하여 동일하게 사용 할 수 있도록 구현하는 것이 향후 목표이다.

- <https://platform.openai.com/docs/api-reference/making-requests>

### Concurrency

답변을 생성 할 때, 리소스를 병렬로 사용하는 것과 동시에 처리하는 것은 다른 개념이다.

답변을 생성하는 것은 학습을 하는 것과 유사한 수준의 GPU 리소스를 사용한다. 학습 과정에서 사용하는 gradient accumulation을 사용하지 않고 동일한 연산을 수행한다.

- 학습을 하지 않기 때문에 경사 하강법을 사용하지 않는 것이며, 학습과 동일한 텐서에 대한 연산 발생
- 경사 하강을 위한 배치의 가중치를 저장하지 않기 때문에 GPU 리소스 사용은 감소

여러 사용자가 동시에 답변을 생성하는 경우, 하나의 리소스에서 임계점이 오는 시점이 발생하므로, 향후 여러 GPU를 사용한 동시 추론 서비스 개발이 필요할 것으로 보인다.

이 문제를 해결하기 위한 리서치를 진행하여, 문제 발생 시 대응 할 수 있도록 준비할 예정이다.

### Gradio for python simple UI

playground와 같은 간단한 화면을 구현하는데 필요한 것으로, 오픈소스에서 많이 사용하는 것으로 보인다.

시간이 없어서 이 부분은 아예 생략하였으나 나중에 시간과 기회가 된다면 사용해 볼 의향은 있다.

우선순위는 가장 낮다.

## Appendix

### 실제 FastAPI 서버 (`inf.py`)

> 이 서브섹션은 원본 문서 작성 이후 보강된 것으로, 본문에서 구조로 기술한 FastAPI 서버의 실제 소스를 대표 파일로 함께 두는 목적으로 추가했다. 원본 파일은 [`./code/inf.py`](./code/inf.py)에 복사했다.
>
> **민감 정보 처리**: 공개 리포 정책상 `hardcoded_api_key` 실제 값과 `hardcoded_public_ip`는 `<REDACTED>`로 마스킹했다. 그 외 코드(후보 모델 경로 주석, `/invocations`·`/models/set`의 주석 처리된 인증 블록, 디버그 로그 등)는 원본 그대로 보존한다 — Errata에서 지적한 이슈(apiKey 검증이 주석 처리됨 / 모델 swap 비원자성 등)는 코드 상태를 기록으로 남기기 위함.

### 내부 GPU 서버 프록시 로드밸런서 (`multi_inference/main.go`)

> 본문 "Agenda > Concurrency" 섹션에서 제기한 "여러 사용자가 동시에 답변을 생성하는 경우... 하나의 리소스에서 임계점이 오는 시점이 발생"하는 문제에 대응한 구현이다. 여러 GPU 각각에 올라간 독립 추론 서버(vLLM 등) 앞단에 HTTP 프록시 LB를 두어 요청을 분산한다. 원본 파일은 [`./code/multi_inference/main.go`](./code/multi_inference/main.go)에 복사했다.

**구성 요약**
- **백엔드 풀**: 기본값으로 `127.0.0.1:58581`~`58586` 6개 포트 — 각 포트가 독립 GPU에서 실행되는 추론 서버를 가리킨다고 가정한 설계. JSON config로 재설정 가능.
- **선택 전략**: `getNextBackend`의 round-robin + `getLeastConnBackend`의 least-connection. 활성 연결 수(`ActiveConns`)는 `atomic` 카운터로 추적.
- **Circuit Breaker**: 백엔드당 연속 실패 카운터. `circuitBreakerThreshold=3` 회 연속 실패 시 `CircuitOpenUntil = now + 30s`로 차단, 해당 시간 동안은 라우팅 제외. 성공 시 카운터 리셋.
- **Queue + backpressure**: 가용 백엔드가 없으면 `requestQueue` (기본 용량 200)에 대기. 큐마저 가득 차면 즉시 `503 Service overloaded` 반환.
- **Retry**: 첫 시도 실패 시 최대 2회 다른 백엔드로 재시도.
- **Health check**: 5초 간격 `/health` 핑으로 백엔드 상태 갱신 (goroutine per backend).
- **Graceful shutdown**: SIGINT/SIGTERM 핸들러, 30초 timeout의 `server.Shutdown`.
- **`/lb/stats` 엔드포인트**: 요청 카운터, 큐 상태, 각 백엔드의 circuit breaker 상태를 JSON으로 노출.

Frontend의 FastAPI(`inf.py`)가 클라이언트 API를 담당한다면, 이 Go LB는 그 뒤쪽에서 GPU 리소스를 관리하는 내부 프록시 역할이다. 두 레이어의 역할 분리가 본문 Concurrency 논의의 "하나의 리소스 임계점" 문제를 다중 백엔드로 수평 확장해 해소하는 구조.

**참고 사항**
- Auth/TLS 없음 — 내부망 전제. 외부 노출 시 별도 인증 레이어 필요.
- 민감 정보 없어 원본 그대로 복사.

---

## 본문 수정 내역

- **Concurrency 섹션의 리스트 마커 정규화**: 원문에서 `.`(마침표)로 시작하던 두 줄(`. 학습을 하지 않기 때문에...`, `. 경사 하강을 위한 배치의...`)을 마크다운 불릿(`-`)으로 변환. 원문 의도가 불릿 목록임이 명확하나 Google Docs → pandoc 과정에서 리터럴 마침표로 출력된 것으로 보여 구조를 복원.
- **결론 본문의 줄바꿈 복원**: `...문제를 해결하려 하면 기존의` / `취지와는 다른 새로운 문장을 생성하는 문제가 발생한다.` 두 단락을 한 문장으로 이어 붙임. 원문 docx에서 한 문장이 단락 경계에서 강제로 분리되어 문법적으로 이어지지 않는 상태였음.

## Errata (보완 사항, 본문 미반영)

- **`apiKey` 헤더 미사용**: `/invocations`, `/models/set` 두 엔드포인트 모두 `apiKey: str = Header(None)`을 시그니처에 받지만 본문에서 검증하지 않음. 테스트용 API라 해도 실제 SageMaker 연동이나 외부 공개 시점에는 인증 로직이 필요.
- **글로벌 모델 핸들 전환의 원자성 부재**: `/models/set`에서 `vllm = None` → `gc.collect()` → `torch.cuda.empty_cache()` → `vllm = VLLMInferencer(...)` 순서로 재할당하는 동안 동시 요청이 들어오면 `/invocations` 측에서 `None` 객체를 참조할 수 있음. 락/세마포어 또는 요청 큐가 필요.
- **temperature=0에서의 반복 토큰 문제 재검토**: 본문 "결론" 에서 반복 토큰 문제를 temperature=0 설정과 연결지었으나, 일반적으로 repetition penalty / no-repeat n-gram / min-p 등의 보조 파라미터로 완화하는 것이 표준적 처방임. 본문이 언급한 "페널티를 주면 취지에서 벗어난 문장이 생성"되는 관찰과 어떻게 조화시킬지에 대한 추가 리서치 메모가 필요.
- **playgrounds.html 파일의 위치/내용 미기재**: FastAPI 코드가 `os.path.dirname(__file__)` 기준으로 `playgrounds.html`을 반환하지만 해당 파일 자체의 구성은 문서에 포함되지 않음. 재현 가능한 기록을 위해 간단한 템플릿 스켈레톤이나 링크 보강 권장.
- **스크린샷 내 회사명/도메인 가능성**: image2 (playground 화면) 및 image1/image3 (vllm 샘플링 파라미터 발췌) 중 playground 스크린샷에는 브라우저 주소창·헤더 등에 사내 도메인이 노출되어 있을 수 있어 공개 전 육안 확인 필요.
