# llama 3 모델 코드 분석

> **Summary** — Design document covering a walkthrough of the Llama 3 reference model code. Covers the end-to-end inference flow: tokenizer encode, dimension reduction into embedding space `[512, 50000] -> [512, 4096]`, the Transformer / TransformerBlock loop, multi-head self-attention with RoPE and KV-cache, and the FeedForward (hidden) layer sizing rule (`embedding_dim * 4`, scaled by `2/3`, rounded to a multiple of 256). Written as a preparatory reading note to ground later fine-tuning work in the `pii-identification` series. Typos and incomplete sentences found in later review were corrected inline and logged at the bottom; an Errata section records separate issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: _unknown_

## 목적

- multi head attention 이해
- llm 동작 원리와 구현 방법 이해
- 정확하고 좋은 학습 방법을 이해하기 위한 선행 학습

## 절차

### 자연어 텍스트를 tokenizer로 encode(전처리: tokenizer)

- tictoken을 이용한 텍스트 인코드
- vocab index array 출력
- index array를 seq_length by vocab_size의 matrix로 변환(embedding)

### Dimension reduction

- seq_leng by vocab_size matrix의 vocab_size를 embedding_dim으로 차원 축소
  - one hot encoding과 같은 기법으로 차원을 축소하여 모델 신뢰도 및 성능 향상
- [512, 50000] -> [512, 4096]

### Transformer 동작

#### input embedding을 input으로 하여 output을 추론하는 과정의 개요

- input embedding 매트릭스를 embedding dimension으로 차원 축소
- transformer-block을 모듈로 정의
- transformer-block의 결과값 out을 RMSNorm으로 표준화
- 차원 축소된 결과 매트릭스를 output embedding으로 선형 변환(차원 확장)

### TransformerBlock 동작

#### 입력 x에 대한 출력 h를 구하는 과정의 개요

- 입력 데이터 x를 RMSNorm으로 표준화한 nx 연산
- Self-Attention 연산으로 가중치를 더한 o를 출력
- 입력값 x와 Self-Attention 결과 o를 합한 h를 다시 RMSNorm
- feed_forward로 Hidden-layer 연산
- h + feed_forward 결과를 출력

### Attention

#### self-attention을 수행하는 encoder

- 하나의 TransformerBlock은 전체 차원에서 n_head만큼 차원을 분할하여 각각 Self-Attention을 수행
  - 이것이 멀티헤드 어텐션

#### 절차

- 입력 x에 대하여 multi-head attention을 위한 head dimension을 구함
  - embedding_dim / n_head
  - 4096 / 8 = 512
- 여덟개의 헤드는 각각 다음 동작을 수행
- 입력값 x에 대한 q, k, v 텐서 정의
- 토큰 위치 정보를 추가로 인코딩하여 정확도 향상
  - Positional Encoding / RoPE
  - q, k -> xq, xk
- cache를 이용한 이전 시퀀스의 정보를 포함하여 정확도 향상
  - xq를 cache_k, cache_v에 추가
  - 현재 k, v에 이전 시퀀스의 캐시 정보를 더함 -> keys, values
- (optional) kv_header 크기와 n_head 크기가 다르다면 reshape
- Attention Score 계산
  - xq, keys 내적(matrix 곱연산) / head dimensions 제곱근
- 가중치 변환
  - Attention Score에 softmax function 적용
- values에 가중치 적용
  - 가중치, values 내적(matrix 곱연산)
- 모든 헤드의 가중치가 적용된 values 값 합연산을 출력

### FeedForward

#### Hidden layer를 이용한 출력 텐서 계산

- Tensorflow의 dense와 마찬가지로 활성화 함수를 통해 출력 값을 생성하는 단계
- hidden layer가 클수록 예측 값의 범위가 넓어짐, 속도가 느려지고 과적합의 가능성이 커진다

#### 절차

- Hidden layer 갯수 정의. hidden_dim
  - e = embedding_dim * 4
  - e = e*(2/3)
  - e = 가장 가까운 256의 배수(multiple_of)
- 입력값 x를 세 개의 matrix로 선형 변환
  - hidden layer 연산을 마친 후 다시 embedding layer로 차원을 변환하기 위하여 세 개의 matrix 정의
  - 입력 x를 두 개의 dim by hidden_dim 매트릭스로 선형 변환. w1, w3
  - 입력 x를 하나의 hidden_dim by dim 매트릭스로 선형 변환. w2
- sigmoid(w1), w3 element wise product(같은 mbyn 매트릭스의 곱, 단순곱)
  - 엘리먼트에 sigmoid 값을 적용하여 embedding dimension 값을 출력

## Appendix

### 참조 소스

> 본 문서가 분석 대상으로 삼은 Llama 3 reference 구현과, torchinfo로 구조를 확인하기 위해 변형한 버전을 [`./code/llama3/`](./code/llama3/)에 함께 둔다.

- [`./code/llama3/model.py`](./code/llama3/model.py) — Llama 3 공식 reference 구현 (Meta, Llama 3 Community License). 본문의 Transformer / TransformerBlock / Attention / FeedForward 설명이 실제로 참조하는 파일.
- [`./code/llama3/m_v3.py`](./code/llama3/m_v3.py) — `model.py`의 fairscale 의존성을 `torch`로 치환하여 단일 프로세스에서 `torchinfo.summary`로 구조를 출력할 수 있도록 축소한 변형본. `ModelArgs`의 차원(`dim=1024`, `n_layers=12`, `n_heads=8`, `vocab_size=50000`, `max_seq_len=512`)이 데스크톱 환경에서 실행 가능한 규모로 줄어 있다.
- [`./code/llama3/README.md`](./code/llama3/README.md) — 위 파일들의 사용법과 `torchinfo.summary` 호출 예시.
- [`./code/llama3/PROCESS.md`](./code/llama3/PROCESS.md) — 본 문서 집필 당시의 분석 과정 기록.

---

## 본문 수정 내역

- **오타 수정**: `head dimesions` → `head dimensions` (Attention Score 계산 하위 항목).
- **약어 수정**: `RoFE` → `RoPE` (Rotary Positional Embedding). Llama 3 reference 구현에서 사용하는 위치 인코딩의 정확한 약어.

## Errata (보완 사항, 본문 미반영)

- **KV cache 대입 대상 오기**: "xq를 cache_k, cache_v에 추가"는 실제 구현과 어긋남. 정확히는 `xk`를 `cache_k`에, `xv`를 `cache_v`에 저장하며, `xq`는 cache에 들어가지 않음. 원문 보존.
- **FeedForward 활성화 함수 표기**: 본문은 "sigmoid(w1), w3 element wise product" 및 "엘리먼트에 sigmoid 값을 적용"이라 기술하나, Llama 3 reference 구현의 FFN은 SwiGLU (`SiLU(w1(x)) * w3(x)` 후 `w2`로 투영)를 사용. SiLU는 `x * sigmoid(x)`이므로 sigmoid만 적용하는 것과 다름. 원문 보존.
- **n_head 예시 값**: `4096 / 8 = 512`로 예시를 들고 있으나 Llama 3 8B의 실제 설정은 `n_heads=32`, `head_dim=128`. 본문은 임의의 예시 값일 수 있으나 독자가 실제 하이퍼파라미터로 오해할 여지가 있음. 원문 보존.
- **불완전한 종결**: "hidden layer가 클수록 예측 값의 범위가 넓어짐, 속도가 느려지고 과적합의 가능성이 커진다" — 명사형 종결(`넓어짐`)과 평서형 종결(`커진다`)이 한 문장에 혼재. 의미 전달에는 지장 없으나 문체 불일치. 원문 보존.
