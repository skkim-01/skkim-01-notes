# 개인 정보 식별 모델 평가

> **Summary** — Evaluation report for the Korean-language PII identification
> and masking model. Covers the six candidate models evaluated (llama3-8b
> base + five fine-tuned variants across v1/v2/v3 cohorts), the 120-item
> test set split (100 Korean Freshdesk + 20 English general PII), the
> cosine-similarity-based scoring pipeline using AWS Titan Text Embeddings
> v1, per-model accuracy breakdown, cost accounting (~$0.05 for embedding
> 459,055 tokens), and the full training-parameter appendix for each
> candidate. Includes a retrospective on why the overfit v2-ft-sft model
> won despite guideline-following v3, and a RoPE-scaling appendix explaining
> why llama 3.1 was excluded. Typos and incomplete sentences found in later
> review were corrected inline and logged at the bottom; an Errata section
> records separate issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 8월

## 개요

개인 정보 식별 및 마스킹 모델을 평가하기 위한 기준과 방법 기록

평가 결과 분석 및 모델 선정

## 선정 모델

평가 기준은 정답과 생성 답변을 임베딩하여 토큰 길이와 코사인 유사도를 비교하는 방식으로 선정하였다.

평가 결과가 가장 좋았던 모델은 Full Fine Tuning을 진행한 후 LoRA 2x Scaling SFT 학습을 진행한 모델이다.

## 모델 선정

개인 정보 식별 및 마스킹 모델은 llama3 모델과 기반 학습 모델 6 개로 평가를 진행한다.

기존에 계획하였던 llama 3.1은 추론 과정에서 문제가 있어 배제하였다.

상세 내용은 문서 하단 'llama 3.1 문제'에 기술한다.

프로젝트 진행 순서에 따라 모델을 v1, v2, v3 범주로 구분하였다.

프로젝트 초기 모델을 v1, 중/후기 모델을 v2, v3로 구분한다.

v1 모델은 적은 데이터셋을 LoRA 1x 스케일링, 4bit 양자화 모델로 학습을 진행하였다.

v2 모델은 LoRA 2x 스케일링으로 과적합한 모델이다.

v3 모델은 1/2x 스케일링으로 일반적인 학습을 진행한 모델이다.

범주에 따라 파라미터 및 학습 방법을 조금씩 변경하여 학습하였다.

모델의 정보는 아래 표에 기록하며, 모델의 상세 파라미터는 문서 하단 'training parameters'에 기록한다.

| 범주 | 모델 구분(학습 방법) | 특징 | 학습 데이터셋 수 | 노트 |
|------|----------------------|------|------------------|------|
| v1 | SFT | LoRA 1x Scaling<br>Quantization model training | 약 1300건 | 양자화 모델로 학습 진행 후 머지 |
| v2 | SFT | LoRA 2x Scaling(Overfitting) | 약 100만건 | 양자화 사용하지 않음 |
| v2 | **Full fine tuning after SFT** | Full Fine Tuning<br>-<br>LoRA 2x Scaling(Overfitting) | 약 1300건<br>-<br>약 100만건 | LIMA 논문 참조 |
| v3 | SFT | LoRA 1/2x Scaling(generous) | 약 100만건 | 양자화 사용하지 않음 |
| v3 | Deepmind after SFT | LoRA 1/2x Scaling(generous) | 약 5만건<br>-<br>약 100만건 | 수학 데이터셋 학습에 엄청난 시간 소요. 약 5만건 학습에 3일 이상 |
| v3 | llama3-8b | | | 베이스 모델 테스트 |

> **Note**: LIMA : <https://docs.google.com/document/d/1jIl83qDdihzlMY2oRkZ4pUUCh3xBxjtkM2OEPmHmVwg/edit#heading=h.1zlcedgoo6qd>

## 테스트 데이터셋

테스트 데이터는 최대한 학습하지 않은 데이터셋을 선별하고자 노력하였다.

**v1, v2 모델의 경우에는 동일한 데이터를 학습하였을 확률이 있어 v3 모델보다 정답률이 높을 수 있다.**

테스트 데이터셋에는 마스킹을 할 필요가 없는 문장도 포함되어 있다.

원문을 그대로 출력하는 능력을 검증하고자 하여 포함하였다.

| 범주 | 수량 |
|------|------|
| 한글 Freshdesk 데이터 | 100 |
| 영문 일반 개인정보 데이터 | 20 |

한글 테스트 데이터

> *(이미지 보안상 제거됨 — 원본에는 한글 테스트 데이터 스크린샷이 있었음)*

영문 테스트 데이터

> *(이미지 보안상 제거됨 — 원본에는 영문 테스트 데이터 스크린샷이 있었음)*

## 검증 알고리즘

선정한 모든 모델에 대하여 동일한 테스트 데이터셋으로 답변을 생성한다.

데이터셋은 한글 Freshdesk 데이터 100개, 영문 일반 텍스트 20개, 도합 120개의 테스트데이터로 검증한다.

- vllm / gpu 1 / 동일한 sampling parameter
- temperature = 0 / top_p = 0.95 / max_token_size = 4096
- 생성한 질문과 답변을 jsonl 포맷으로 저장
- 정답 답변과 생성한 답변을 모두 임베딩하여 벡터로 변환
  - AWS titan embedding v1
- 정답 답변 벡터와 생성 답변의 코사인 유사도 계산
  - scikit learning
- 문장 토큰 길이와 코사인 유사도를 측정하여 정답/오답 판별
  - 생성 답변 토큰 길이 > 정답 답변 토큰 길이 + 10(오차, 특수문자 및 개행문자)
  - 코사인 유사도 0.96 이상
  - 코사인 유사도 0.89 이상
  - 코사인 유사도 0.80 이상
  - 코사인 유사도 0.80 미만
- 다섯 개 문항으로 구분하여 지표를 측정하며, 문항의 총합은 120개

## 비용

### AWS 타이탄 비용

- <https://aws.amazon.com/ko/bedrock/pricing/>

**검증을 위하여 사용한 총 비용은 약 0.05달러이다.**

![](./assets/media/image2.png)

검증을 위한 텍스트 임베딩 모델은 Amazone Titan Text Embeddings v1을 사용하였고 1,000 토큰 당 0.0001$이다.

| **File** | **Token** |
|----------|-----------|
| 정답 | 28,268 |
| llama3 기본 모델 | 189,786 |
| v1 sft | 24,415 |
| v2 ft - sft | 30,715 |
| v2 sft | 24,031 |
| v3 dm sft | 94,205 |
| v3 sft | 67,635 |
| 합계 | 459,055 |

## 답변 생성 및 결과 저장

vllm을 이용하여 답변을 생성한다.

1개의 GPU를 이용하며, 사용한 샘플링 파라미터는 다음과 같다.

> **Note**: SamplingParams(temperature=0, max_tokens= 4096, min_tokens=1)

> **Note**: 참고 문서: <https://docs.google.com/document/d/11A7M97w4_qvyDbcbN_Gk1sjC-vFI-LXb71hUKC0R2Oo/edit>

생성한 답변은 jsonl 파일 포맷으로 저장하며, json 포맷은 다음과 같다.

```json
{
  "source_text": "{질문 텍스트}",
  "target_text": "{생성 답변 텍스트}"
}
```

저장 파일 샘플은 다음과 같다.

> *(이미지 보안상 제거됨 — 원본에는 평가 결과 report 파일 스크린샷이 있었음)*

## 생성 답변 임베딩

AWS 타이탄 임베딩은 문장을 1,536개의 실수형 배열로 변환해주며, 토큰 사이즈를 같이 반환한다.

임베딩 결과를 답변 문장과 함께 저장하여 검증에 사용한다.

다음은 임베딩 결과를 저장한 파일을 보기 좋게 변경한 포맷이다. column의 수를 계산하면 embedding 배열의 길이가 1,536임을 알 수 있다.

![](./assets/media/image4.png)

임베딩 결과는 다음과 같은 실수 형태의 벡터로 표현된다. 두 답변의 벡터 사이의 거리를 계산하여 문장이 얼마나 유사한 의미를 지니는 지 평가한다.

![](./assets/media/image5.png)

## 모델 검증

시간 관계상 코사인 유사도 검증만 수행하였으나, 일부 모델에서는 유사도 검증 결과와 눈으로 확인하는 결과의 차이가 매우 상이하였다.

특히 llama3-8b 기본 모델로 테스트를 수행한 결과 정답이 전무한 수준으로 확인되었다.

문장 유사도 검증을 보완할 수 있는 지표인 마스킹 토큰 위치를 검증하는 아이디어를 텍스트로 기록하여 둔다.

### 코사인 유사도 검증

정답 답변과 생성 문장 답변의 코사인 유사도를 검사하여 정확도를 검증한다.

알고리즘 항목에서 검증 항목을 구분하였으며, 항목에 따라 검증된 데이터를 정리한 표를 기록한다.

| **번호** | **모델** | **잘못된 토큰 길이** | **유사도 0.96 이상** | **유사도 0.89 이상** | **유사도 0.80 이상** | **유사도 0.80 미만** |
|----------|----------|----------------------|----------------------|----------------------|----------------------|----------------------|
| 1 | v1-sft | 14 | 57 | 35 | 4 | 10 |
| **2** | **v2-sft** | **13** | **71** | **21** | **8** | **7** |
| **3** | **v2-ft-sft** | **12** | **72** | **24** | **7** | **5** |
| 4 | v3-sft | 26 | 68 | 20 | 3 | 3 |
| 5 | v3-math-sft | 33 | 52 | 24 | 7 | 4 |
| 6 | llama3-8b | 78 | 12 | 6 | 10 | 14 |

**v2 튜닝 모델이 가장 정확한 결과를 보이고 있다. 눈으로 확인하였을 때에는 v2-ft-sft가 더욱 정확한 것을 확인 할 수 있다.**

모든 모델의 평가 결과를 다음과 같은 report 파일로 보관하고 있다.

![](./assets/media/image3.png)

### 마스킹 토큰 위치 검증 (미구현)

코사인 유사도로 평가하는 모델 정확도와 눈으로 직접 확인하는 모델의 정확도의 체감이 달라 새로운 방안에 대한 아이디어를 기록한다.

- 문장의 공백을 전부 제거
- 문장의 space로 split
- 마스킹 element 비교
- 마스킹 element 갯수 확인
- 마스킹 토큰 element 위치 확인 등

## 결론

### AI는 만능이 아니다

모델이 하는 일은 주어진 문맥과 질문에 대한 "Next Token Prediction"이다. 다음 토큰에 대한 답변을 확률에 따라 예측하는 것이므로 실수 혹은 문제가 발생할 수 있다.

특히 개인 정보 식별과 같은 새로운 문장을 생성하는 것이 아닌, 기존 문장을 그대로 복제하며 개인 정보만 별도로 마스킹하는 모델은 일반적인 모델과는 다른 해결 방법으로 접근해야 하는 것으로 보인다.

### 상황에 따라 과적합이 더 나을수도 있다

결과적으로 과적합시킨 v2모델이 일반 튜닝 가이드를 따른 v3모델보다 좋은 성능을 나타내었다.

데이터셋 약 천건 정도 학습한 v1모델이 v3 모델과 유사한 성능을 보이는 부분이 신기하였다.

특히 답변의 특성 상, 대조군의 답변이 비교군보다 극적으로 길어질 수가 없는데, 이 부분에서는 지표적으로 더 좋게 나온다.

모델에 따라 필요한 데이터셋과 학습 알고리즘이 달라질 수 있는 점을 알 수 있었다.

## Appendix

### llama 3.1 문제: RoPE Scaling

vllm의 모델 엔진에서 rope_scaling 값이 제대로 제공되지 않아 문장이 제멋대로 생성되는 문제가 있다.

생성 데이터셋을 눈으로 확인 후 검증에서 제외하였다.

llama 3은 RoPE Scaling이 null이나, llama 3.1은 별도의 값을 갖는다.

![](./assets/media/image1.png)

3.1 모델은 추론 과정에서 rope_scaling을 설정하지 않으면 exception이 발생하고, 임의의 값으로 설정하면 warning 문구 확인이 가능하다.

RoPE는 Attention 계산 과정에서 가중치 부여를 위한 토큰 관계성을 파악하는 핵심 알고리즘이다.

vllm이 알고리즘을 지원하지 않아 별도로 세팅을 해야하며, 이 문제로 생성 답변의 퀄리티가 떨어진다.

![](./assets/media/image6.png)

토큰 반복 케이스 1

> *(이미지 보안상 제거됨 — 원본에는 토큰 반복 출력 예시 1 스크린샷이 있었음)*

토큰 반복 케이스 2

> *(이미지 보안상 제거됨 — 원본에는 토큰 반복 출력 예시 2 스크린샷이 있었음)*

토큰 반복 케이스 3

> *(이미지 보안상 제거됨 — 원본에는 토큰 반복 출력 예시 3 스크린샷이 있었음)*

### Training Parameters

#### v1-SFT

| | |
|---|---|
| base model | unsloth/llama-3-8b-bnb-4bit |
| dataset size | 220352 |
| rank | 16 |
| alpha | 16 |
| dropout | 0.1 |
| quantization | INT4 |
| world size | 1 |
| train batch size per gpu | 8 |
| gradient accumulation step | 4 |
| learning rate | 3e-5 |
| epoch | 15 |

#### v2-SFT

| | |
|---|---|
| base model | meta-llama/Meta-Llama-3-8B |
| dataset size | 220352 |
| rank | 32 |
| alpha | 16 |
| dropout | 0.1 |
| world size | 4 |
| train batch size per gpu | 4 |
| gradient accumulation step | 2 |
| learning rate | 1e-5 |
| epoch | 5 |

#### v2-FFT-SFT

*Full Fine Tuning*

| | |
|---|---|
| base model | meta-llama/Meta-Llama-3-8B |
| world size | 4 |
| train batch size per gpu | 16 |
| gradient accumulation step | 4 |
| learning rate | 1e-5 |
| epoch | 15 |

*SFT*

| | |
|---|---|
| dataset size | 881418 |
| rank | 128 |
| alpha | 64 |
| dropout | 0.1 |
| world size | 4 |
| train batch size per gpu | 8 |
| gradient accumulation step | 4 |
| learning rate | 1e-5 |
| epoch | 3 |

#### v3-SFT

| | |
|---|---|
| base model | meta-llama/Meta-Llama-3-8B |
| dataset size | 1102385 |
| rank | 32 |
| alpha | 16 |
| dropout | 0.1 |
| world size | 4 |
| train batch size per gpu | 8 |
| gradient accumulation step | 4 |
| learning rate | 1e-5 |
| epoch | 3 |

#### v3-math-SFT

*math*

| | |
|---|---|
| base model | meta-llama/Meta-Llama-3-8B |
| dataset size | 51200 |
| rank | 16 |
| alpha | 8 |
| dropout | 0.1 |
| world size | 4 |
| train batch size per gpu | 8 |
| gradient accumulation step | 4 |
| learning rate | 1e-5 |
| epoch | 3 |

*SFT*

| | |
|---|---|
| dataset size | 1102385 |
| rank | 32 |
| alpha | 16 |
| dropout | 0.1 |
| world size | 4 |
| train batch size per gpu | 8 |
| gradient accumulation step | 4 |
| learning rate | 1e-5 |
| epoch | 3 |

---

## 본문 수정 내역

### 오타 및 문장 표현

- 검증 알고리즘 / 마스킹 토큰 위치 검증 섹션에서 원본의 `. ` 접두어로 시작하는 항목들은 문서 작성 당시 항목 구분용 점(·/bullet)이 markdown 변환 과정에서 깨진 것으로 판단되어, 정식 markdown 순서 없는 목록(`-`)으로 변환하였다. 내용은 원문 유지.
- "비용 / AWS 타이탄 비용" 섹션: 원문 `Amazone Titan` 표기는 오타로 보이나 원 작성자의 표기를 보존하기 위해 수정하지 않았다. (Errata 참조)

### 오타 (명백한 오타로 판단되어 본문 수정)

- `gradiant accumulation step` → `gradient accumulation step` (Training Parameters 표 전반 7곳)
- `모든 모델의 평과 결과를` → `모든 모델의 평가 결과를` (코사인 유사도 검증 섹션 말미)
- `rope_scaling 값을 제대로 제공되지 않아` → `rope_scaling 값이 제대로 제공되지 않아` (llama 3.1 문제: RoPE Scaling 섹션 첫 문장, 주어-서술어 호응 보정. 원문의 두 해석 가능성 중 피동형 `값이 ... 제공되지 않아` 쪽으로 최소 보정)

### 보안상 제거된 이미지

다음 스크린샷은 내부 데이터/PII 노출 우려로 제거했습니다. 본문의 해당 위치에는 `*(이미지 보안상 제거됨 — ...)*` 인라인 표시만 남겼으며, 캡션(`한글 테스트 데이터`, `토큰 반복 케이스 1` 등)과 주변 서술은 원본 그대로 보존합니다.

- `image7` — 토큰 반복 케이스 3 (생성 답변 반복 출력 예시)
- `image8` — 토큰 반복 케이스 1 (생성 답변 반복 출력 예시)
- `image9` — 토큰 반복 케이스 2 (생성 답변 반복 출력 예시)
- `image10` — 평가 결과 report 파일 샘플 (코사인 유사도 검증 결과 저장본)
- `image11` — 영문 테스트 데이터 (테스트셋 일람)
- `image12` — 한글 테스트 데이터 (Freshdesk 기반 테스트셋 일람)

## Errata (보완 사항, 본문 미반영)

- **Amazone 표기**: "비용 / AWS 타이탄 비용" 섹션과 "생성 답변 임베딩" 섹션에서 `Amazone Titan Text Embeddings` 및 `AWS 타이탄 임베딩`이라는 표기를 사용하는데, 정확한 제품명은 `Amazon Titan Text Embeddings`이다. 본문은 작성 당시 표기를 보존.
- **모델 비교 표 구조**: "모델 선정" 섹션의 표에서 원본 grid 테이블은 v1/v2/v3 `범주` 셀이 병합되어 있으나 GFM 파이프 테이블은 셀 병합을 지원하지 않아, 해당 범주를 각 행에 반복 기재하였다. 원본의 시각적 구조는 손실.
- **검증 알고리즘 항목 들여쓰기**: 원본에서는 일부 세부 항목이 상위 항목에 대한 부가설명이었으나 (e.g. "AWS titan embedding v1", "scikit learning", 유사도 수치들), 원본 구조가 명시적이지 않아 추정에 기반한 중첩 목록으로 변환하였다. 작성자 의도와 다를 수 있음.
- **llama3-8b 평가 의미**: "코사인 유사도 검증" 결과 표에서 llama3-8b는 튜닝하지 않은 base 모델이므로 정답률이 낮은 것은 당연하다. 이 행이 대조군(baseline)임을 본문에서 명시하면 독자 이해에 도움이 될 것으로 보이나 보완사항으로만 남긴다.
