# RAG / 정보 검색

> **Summary** — Concept notes on the ranking algorithms used in the
> retrieval stage of a RAG pipeline. TF-IDF is covered as the baseline
> term-weighting scheme together with its two structural limits —
> term-frequency weight that grows without bound, and no correction for
> document length — which BM25 answers with the k_1 saturation term and
> the b length-normalization term respectively. A separate section marks
> the gap between the information-theoretic IDF derivation given here,
> which lands on log(N/n), and the IDF actually used by BM25, which
> descends from the Robertson–Sparck Jones probabilistic model and
> carries 0.5 smoothing plus a +1 guard against negative values. The
> vector-search section covers embeddings, dense retrieval, and HNSW/ANN
> indexes as the answer to the lexical ceiling, and RRF closes the note
> with deterministic rank fusion (k=60) and the operational decisions
> hybrid retrieval brings along — per-retriever top-k, cross-encoder
> reranking, and query-dependent weighting.
>
> **Language**: Korean · **작성일**: 2025년

RAG 파이프라인의 검색(retrieval) 단계에서 사용되는 랭킹 알고리즘을 정리한다. TF-IDF 에서 BM25 로의 진화, 어휘 일치만으로는 닿지 않는 영역을 메우는 벡터 검색, 그리고 서로 다른 검색기의 결과를 하나로 합치는 RRF.

## 목차

1. [TF-IDF](#1-tf-idf)
2. [BM25](#2-bm25)
3. [벡터 검색](#3-벡터-검색)
4. [RRF](#4-rrf)

---

## 1. TF-IDF

Term Frequency–Inverse Document Frequency. 자연어 처리에서 텍스트를 수치화한 후 통계적인 접근으로 텍스트 출현 빈도를 계산하는 방식.

활용:

- 단어의 중요도
- 문서의 핵심 단어 추출
- 검색 엔진에서의 검색 결과 순위 결정
- 문서 간 유사도 계산

TF-IDF는 TF와 IDF를 곱한 값이다. 문서를 d, 단어를 t, 문서의 총 개수를 n이라 정의하면:

`tf(d,t)`: 특정 문서 d에서 특정 단어 t의 등장 횟수

$$tf(t, d) = f_{t,d} / \sum_{t' \in d} f_{t',d}$$

`df(t)`: 특정 단어 t가 전체 문서 D에 등장한 문서의 수

`idf(t, D)`: 단어가 제공하는 정보량을 측정하는 지표로, 단어 t가 모든 문서 D에서 얼마나 자주 사용되는지 측정.

`df(t)`의 역수를 사용하면 문서 n이 커질수록 `idf`의 값이 기하급수적으로 커지므로 로그를 사용하여 편차를 줄임.

$$idf(t, D) = \log \frac{N}{n_t}$$

```
tfidf(t, d, D) = tf(t, d) * idf(t, D)
```

TF-IDF는 특정 문서 d에서 단어 t의 출현 빈도(TF)가 높고, 전체 문서 d에서 해당 단어 t가 나타나는 문서 수(DF)가 낮을 때 높은 가중치를 기록한다.

### 특징

- 모든 문서에서 자주 등장하는 단어는 중요도가 낮다고 판단
- 특정 문서에서 자주 등장하는 단어는 중요도가 높다고 판단
- TF-IDF 값이 크면 중요도가 큼
- "합니다", "입니다"와 같은 불용어(stop words)는 TF-IDF로 중요도가 낮아짐

### 한계

- 단어 등장 횟수가 늘어나는 만큼 가중치도 상한 없이 계속 커진다. 문서 길이를 보정하지 않으므로 단어가 여러 번 나타나기 쉬운 긴 문서가 그만큼 유리해진다
- 단어 간 의미의 유사성을 고려하지 않음
- 전체 문서에 대한 단어 사용 빈도와 분포를 세밀하게 반영하지 못함
- 어휘 일치를 넘어선 의미적 연관성을 잡지 못한다. 쿼리와 문서를 각각 벡터로 만들어 cosine similarity 로 연관성을 재는 것 자체는 가능하나, 동의어나 문맥까지는 닿지 않는다

이 중 상한 없는 빈도 가중치와 문서 길이 미보정, 두 가지를 파라미터로 다스린 것이 BM25 다.

---

## 2. BM25

Best Matching 25. 검색 쿼리에 대하여 전체 문서의 관련성을 추정하기 위해 사용하는 랭킹 함수.

문서 내 단어 위치와 상관없이 쿼리 단어가 각 문서에 등장하는 빈도로 전체 문서의 랭킹을 계산하는 함수.

쿼리 $Q$에 단어 $q_1, ..., q_n$이 포함되었을 때, 문서 $D$의 BM25 점수:

$$score(D, Q) = \sum_{i=1}^{n} IDF(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{avgdl}\right)}$$

- $f(q, D)$: 단어 q가 문서 D에서 등장하는 횟수
- $|D|$: 문서 D의 단어 수
- $avgdl$: 컬렉션 내 문서의 평균 길이
- $k$, $b$: 보정치 파라미터. 일반적으로 k는 1.2~2.0, b는 0.75
- $IDF(q)$: 쿼리 단어 q의 IDF 가중치. N은 전체 문서, n(q)는 단어 q가 등장하는 문서의 수

$$IDF(q_i) = \ln\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1\right)$$

### TF-IDF 에서 달라진 두 지점

TF-IDF 대비 BM25 의 차별점은 위 식의 $k_1$ 과 $b$ 두 파라미터에 들어 있다. 각각이 앞서 정리한 TF-IDF 의 한계 하나씩에 대응한다.

**빈도 포화 (TF saturation)** — 분자와 분모에 함께 놓인 $k_1$ 이 빈도 증가의 효용을 점근적으로 묶는다. $f(q, D)$ 가 아무리 커져도 해당 항은 $k_1 + 1$ 로 수렴한다. 같은 단어가 100번 나온 문서가 10번 나온 문서보다 10배 관련 있지는 않다는 판단이 식에 들어간 셈이다. TF-IDF 의 무한 증가 문제가 여기서 해소된다.

**길이 정규화 (Length normalization)** — $b$ 가 붙은 $\left(1 - b + b \cdot \frac{|D|}{avgdl}\right)$ 항이 문서 길이를 평균 대비로 보정한다. $b = 0$ 이면 길이를 무시하고 $b = 1$ 이면 평균 길이 대비 비율을 그대로 반영하며, 관례적인 $b = 0.75$ 는 그 사이에 놓인다. TF-IDF 의 긴 문서 편향이 이 항으로 상쇄된다.

### IDF 유도

단어 q가 n(q)개의 문서에 등장한다고 가정하고, 임의의 문서 D가 단어 q를 포함할 확률은:

$$\frac{n(q)}{N}$$

문서 D가 단어 q를 포함한다는 메시지의 정보량은:

$$-\log \frac{n(q)}{N} = \log \frac{N}{n(q)}$$

두 단어 $q_1, q_2$가 독립적으로 등장한다고 가정하고, 두 단어가 모두 등장할 확률은:

$$\frac{n(q_1)}{N} \cdot \frac{n(q_2)}{N}$$

이 사건의 정보량은:

$$\sum_{i=1}^{2} \log \frac{N}{n(q_i)}$$

결과적으로 문서 q가 포함된다는 식은 위와 같이 유도되며, $idf(q)$의 식 또한 보정을 위한 상수를 제거하여 다시 계산하면 문서 D가 q를 포함할 확률과 같다.

$$IDF(q) \approx \log \frac{N}{n(q)}$$

### 유도한 IDF 와 BM25 IDF의 차이

위 유도가 도달하는 곳은 표준 IDF $\log(N / n(q))$ 이며, 앞서 적은 BM25 의 IDF 와는 형태가 다르다. 두 식은 같은 계보에서 나오지 않았다.

BM25 의 IDF 는 정보량 유도가 아니라 Robertson–Sparck Jones 의 확률 검색 모델(Binary Independence Model)에서 왔다. 분자와 분모의 $0.5$ 는 $n(q)$ 가 0 이거나 $N$ 에 근접할 때 값이 발산하지 않도록 넣은 스무딩이고, 로그 안의 $+1$ 은 단어가 전체 문서의 절반 이상에 등장할 때 IDF 가 음수로 떨어지는 것을 막는 장치다(Lucene 구현).

$N$ 이 크고 $n(q)$ 가 작은 구간에서는 두 식이 비슷하게 움직인다. 다만 비슷하게 움직이는 것이지 같은 식은 아니므로, 위 유도를 BM25 IDF 의 도출로 읽으면 안 된다.

---

## 3. 벡터 검색

TF-IDF 도 BM25 도 결국 쿼리와 문서에 같은 단어가 나타나는지를 센다. "노트북 배터리 수명"으로 검색했을 때 "랩탑 충전 지속시간"만 적힌 문서는 겹치는 단어가 하나도 없어 점수가 0 에 가깝다. 뜻이 같아도 표기가 다르면 잡히지 않는다는 것이 어휘 기반 검색의 한계다.

임베딩 모델은 텍스트를 고정 길이의 실수 벡터로 옮긴다. 의미가 가까운 문장이 벡터 공간에서도 가깝게 놓이도록 학습되므로, 표기가 달라도 뜻이 통하면 거리가 가깝다. 쿼리도 같은 방식으로 벡터화한 뒤 내적이나 cosine similarity 로 가까운 문서를 찾는다. 이 방식을 dense retrieval 이라 부른다.

문제는 비용이다. 문서 전부와 하나씩 비교하면 검색 한 번에 문서 수만큼의 연산이 든다. 실제로는 근사 최근접 이웃(ANN, Approximate Nearest Neighbor) 인덱스를 쓴다. 대표적인 HNSW 는 벡터를 계층 그래프로 엮어, 위쪽 성긴 계층에서 대략의 위치를 잡고 아래로 내려가며 후보를 좁힌다. 정확한 최근접을 보장하지 않는 대신 탐색 범위를 크게 줄인다.

다만 벡터 검색이 어휘 검색을 대체하지는 못한다. 제품 코드나 사람 이름처럼 정확한 문자열이 중요한 질의는 BM25 쪽이 강하다. 어느 한쪽으로 정리되지 않기 때문에 둘을 같이 돌리고 결과를 합치는 구성이 나온다.

---

## 4. RRF

Reciprocal Rank Fusion. 여러 정보 검색 시스템에서 생성된 문서의 순위를 결합하는 알고리즘.

> 참조: <https://cormack.uwaterloo.ca/cormacksigir09-rrf>

- 학습 예제가 필요 없는 결정론적 결합 함수. 입력으로 받은 여러 순위 리스트를 점수식으로 합칠 뿐이며, 학습(training) 과정 자체가 없다
- Cormack et al. 의 SIGIR 2009 실험에서 Condorcet Fuse 를 비롯한 기존 결합 방식보다 좋은 결과를 보였다. 해당 논문의 실험 설정 안에서의 결과이며, 모든 도메인과 데이터셋으로 일반화되는 주장은 아니다

RRF는 단순하게 문서를 직관적인 점수 계산식에 따라 정렬한다.

문서 집합 D와 순위 집합 R이 주어졌을 때 다음과 같이 계산한다.

$$RRFscore(d \in D) = \sum_{r \in R} \frac{1}{k + r(d)}$$

### k 파라미터

- 일반적으로 `k=60`으로 고정 사용. 문서 집합·순위 집합에 따라 조정 필요한 경우 최적 k 탐색 필요.
- `k=60`으로 설정한 이유: 낮은 순위 문서의 중요성이 완전히 사라지지 않도록 하기 위함.
- k는 아웃라이어 시스템으로 인한 높은 순위의 영향력을 완화한다.

### 장점

- 순위 집합의 각 점수와 무관하게 순위를 결합 가능
- 순위 합산을 위해 특별한 투표 알고리즘이나 전역 정보를 필요로 하지 않음
- 순위는 시스템별로 하나씩 계산하고 합산할 수 있어, 모든 순위를 메모리에 유지할 필요 없음
- 특정 문서를 높게 평가하는 한두 시스템만으로도 그 문서의 순위가 다른 인기 있는 문서들에 비해 크게 향상될 수 있음

점수가 아니라 순위만 쓴다는 점이 결합기로서의 성질을 결정한다. BM25 점수와 cosine similarity 는 척도도 분포도 다르지만, 각각을 순위로 바꾸고 나면 같은 자리에 놓고 더할 수 있다.

### 실무에 필요한 결정

BM25(어휘 기반)와 벡터 검색(의미 기반)을 RRF 로 묶는 hybrid retrieval 이 현대 RAG 파이프라인의 표준 구성이다. 다만 식 하나를 얹는 것으로 끝나지 않고 몇 가지 선택이 뒤따른다.

- **각 검색기의 top-k** — 작게 자르면 한쪽 검색기에만 잡힌 정답이 결합 전에 사라지고, 크게 잡으면 뒤따르는 단계가 무거워진다
- **reranker 단계** — RRF 결과 상위 수십 건을 cross-encoder 로 다시 매긴다. 쿼리와 문서를 함께 인코딩해 정확도가 높은 대신 느리므로, 전체가 아니라 상위 일부에만 건다
- **쿼리에 따른 비중 조정** — 고유명사나 코드가 섞인 질의는 어휘 검색이, 서술형 질문은 의미 검색이 유리하다. 쿼리를 먼저 분류해 양쪽 가중을 다르게 주는 방식
