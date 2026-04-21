# 개인 정보 식별 모델 제작을 위한 데이터셋 수집

> **Summary** — Collection log and retrospective for the Korean-language
> PII identification model's training data. Catalogs three in-house
> datasets (`bespin-pii-ner`, `bespin-pii-qa/train`, `bespin-pii-qa/test`)
> alongside comparison pre-training corpora (DeepMind mathematics,
> Microsoft Orca, Korean Wikipedia, pycode), and walks through each
> collection method attempted — open-source research, manual authoring,
> GPT-4 generation, and conversion of ~120K Freshdesk tickets. Closes with
> a retrospective on the scale of training data actually required, the
> psychological toll of hand-reviewing generated PII text, and the
> difficulty of unifying heterogeneous dataset formats (txt / jsonl / csv /
> parquet). Typos and incomplete sentences found in later review were
> corrected inline and logged at the bottom; an `Errata` section records
> separate fact-checks that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 8월 17일

## 개요

개인 정보 식별 데이터셋 수집 방법과 현황 작성

## 데이터 현황

아래 표는 현재 수집한 데이터 현황이다.

상단 세 항목(`pii-ner`, `pii-qa/train`, `pii-qa/test`)은 PII를 위한 데이터셋이며, 나머지 항목은 성능 비교를 위한 pre-train 데이터셋이다.

모든 데이터셋은 현재 H100 서버에만 보유중이며, 별도로 저장하고 있지 않다.

| Name | Usage | Numeric | 비교 |
|------|-------|---------|------|
| **pii-ner** | Named entity recognize | 5272<br>· 한글 1318<br>· 영어 3954 | 인코더 모델용 NER 데이터셋을 만들었으나, 디코더 SFT로 학습하여 데이터셋 생성 시 값을 변형하여 활용 |
| **pii-qa/train** | Supervised training train data | 1102385<br>· 자동 생성 1100088<br>· Freshdesk 2297 | |
| **pii-qa/test** | Supervised training test data | 120<br>· Freshdesk 100<br>· 영어 20 | 모델 평가용 데이터셋<br>학습에 사용하지 않음 |
| mathematics | Test for pre-training | 1억개 이상<br>· deepmind<br>· ms orca<br>· 한국어 수학 셋 | 학습 시간이 매우 오래 걸림<br>학습 시 오히려 성능 저하 발생 |
| korean wiki data | Test for pre-training | 14만개 이상<br>· 한글 오픈소스 | 학습 활용 x |
| pycode | Test for pre-training | 18612<br>· 영문 오픈소스 | 학습 시 성능 개선 효과 없음 |

## 데이터 수집 방법

### 기초 데이터 수집

데이터셋 포맷을 참조하기 위하여 오픈소스 데이터, AI Hub, 모두의말뭉치 사이트 참조

### 수기 데이터 생성

프로젝트 초창기에 이용했던 방법

메일과 채팅을 참조하여 자주 사용하는 문구를 데이터셋으로 제작

### AI를 이용한 데이터 생성

GPT4를 이용하여 데이터셋을 생성을 시도하였으나, 문구가 길어질수록 데이터의 품질이 떨어짐을 확인

베이스데이터 학습 후 PII 모델 답변 결과를 선별하여 다시 학습 데이터로 사용하는 루프를 이용

### Freshdesk 데이터 수집

약 12만건 정도의 Freshdesk 티켓의 본문 내용과 코멘트를 데이터셋으로 변환

수기로 변환하거나, 추론 결과를 다시 데이터셋으로 활용하는 방안으로 데이터셋을 제작

추론 결과를 다시 데이터셋으로 활용하는 것도 결국 사람의 확인이 필요하여 매우 힘든 작업

### 기타 데이터 수집

성능 비교 테스트를 위한 수학, 코딩, 한글에 대한 테스트 데이터셋을 수집하였다.

데이터셋의 포맷과 학습 방법이 전부 다르며, 이를 학습하는 시간도 오래 걸려 전부 활용하기는 힘든 상황

## 결론

### 학습을 위한 데이터셋은 상상 이상으로 많이 필요하다

학습으로 가시적인 성과를 내기 위한 데이터셋은 2~3백만개도 부족하다고 느꼈다.

Chinchilla scaling law(https://arxiv.org/abs/2203.15556)는 학습을 위해 모델 파라미터수 x 약 20배의 토큰이 필요하다는 법칙을 제시했다.

본 작업에서는 SFT로 학습하였기 때문에 이 법칙이 적용되지는 않겠지만, 디코더 모델로 마스킹 패턴을 학습시키는 것은 인코더 모델과 근본적으로 다르다는걸 깨달았다.

특히 학습되지 않은 패턴에서의 마스킹 문제와, 연속된 마스킹 출력으로 인한 모델 반복 출력 문제의 원인이 학습 데이터로부터 비롯된 것이 아닌가 추측하였다.

다음은 2024년 7월 25일 deepmind는 수학 올림피아드에서 은메달(28점)을 획득하였다는 기사이다.

- <https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/>

그리고, deepmind가 학습한 수학 데이터셋을 일부 오픈하였는데, 데이터셋의 수가 1억개 이상이다.

- 오픈하지 않은 데이터셋의 갯수는 상상하기 힘들다.

1억개 중 128만개의 데이터셋을 H100 장비에서 `[8 mini_batch * 4 gradient_step * 8 world_size]` 로 학습하는데 소요되는 시간은 1000시간 이상이다.

- 수학 학습에 적합하지 않은 베이스 모델이 문제일 수 있다.
- 적합하지 않은 학습 방법의 문제일 수 있다.

그럼에도 불구하고 많은 시간이 필요하다.

작성일인 2024년 8월 17일 현재 리더보드 상위권에 랭킹되어있는 gpt, sonnet, Grok과 같은 모델에 투입된 gpu 리소스와 시간이 어마어마하다.

위 내용을 토대로 generative한 모델을 만들기 위한 데이터셋과 리소스가 상상 이상으로 많이 필요하다는 것을 알 수 있다.

특정 분야의 데이터셋(개인 정보 식별)은 당연히 그보다 적은 수의 데이터가 필요하겠지만, 학습하지 않은 내용에 대한 정답을 맞추기 위하여 어느정도의 데이터를 제공해야하는지 알 수 없다.

### 데이터셋을 준비하는 과정은 정말 힘들다

2024년 5월 말부터 7월 말까지 다양한 방법으로 데이터셋을 준비하려고 노력했다.

좋은 데이터셋을 만들기 위해 오픈 소스를 찾고, AI나 매크로를 통해 생성도 해보고, 수기로 작성하는 등 최대한의 노력을 하였다.

가장 품질이 좋은 데이터셋은 수기로 작성한 데이터셋이라 생각한다.

그 이유는 가장 사람답게 문장을 만들기 때문이다.

AI로 생성한 모든 문장을 검증하지는 않았지만 약 1000건 중 적지 않은 생성 문장에서 어색한 느낌이 들었다.

- 영문으로 최적화된 모델의 문제로, 번역의 문제일 수 있다

영문은 자연스러울 수 있으나, 프로젝트의 목적이 영문이 아니므로 논외이다.

데이터를 수기로 제작하거나, 생성된 데이터셋을 검토하면서 좋지 않은 많은 생각을 하게 된다.

생성 데이터 검토 및 수정하는 것은 어마어마한 집중력이 필요하다. 인간의 존엄성에 대한 생각을 하게 된다.

데이터를 만드는 것은 표현의 다양성이 전제되어야 하는데, 이것은 위 데이터 검토와는 대척점에 있는 작업이다.

이러한 행위를 반복하는 것은 인간의 정신 건강에 해롭다는 생각을 하게 된다.

### 데이터셋의 포맷을 통합 관리하는것도 쉽지 않다.

데이터셋을 준비하는 과정에서 다양한 포맷의 데이터셋을 접하였다.

txt, jsonl, csv, parquet과 같은 익숙한 파일 확장자를 많이 접하였는데, 이를 통합하여 저장하는 것도 보통 일은 아니다.

실제 데이터셋을 불러오는 과정에서 파일의 내용물의 column field가 일치하지 않으면 오류가 발생한다.

파일 포맷에 따라 장단점이 명확하다.

## Appendix

### H100의 데이터셋 위치

2024년 8월 17일 현재 `/mnt/raid10/msp/.datasets` 경로에 데이터셋을 보관하고 있다.

prefix로 `pii-`를 사용하는 경로에 데이터셋을 분류하여 보관하고 있다.

![](./assets/media/image3.png)

데이터 파일 포맷은 jsonl이며, 이름에 따라 따로 분류하고 있다.

![](./assets/media/image2.png)

### deepmind 수학 데이터셋

데이터셋의 포맷은 txt이며, 문제와 답변을 제공한다. 풀이과정은 따로 제공하지 않는다.

![](./assets/media/image5.png)

이러한 데이터셋을 수학의 사칙연산, 대수학, 기하학과 같은 분야의 디테일한 구분으로 제공하며, 그 양이 2.5기가이다.

![](./assets/media/image4.png)

문제의 난이도에 따라 초, 중, 고급으로 분류하여 비슷한 규모로 제공한다.

![](./assets/media/image1.png)

### microsoft 수학 데이터셋

약 20만개의 수학 데이터셋을 parquet 포맷으로 제공한다.

deepmind와 다르게 답변에 풀이 과정을 텍스트로 설명한다.

시간 관계상 학습에 사용하지 못하였다.

![](./assets/media/image6.png)

![](./assets/media/image7.png)

### 자동 생성 코드 (gen.py)

> 이 섹션은 원본 문서 작성 이후 공개 정리 과정에서 보강된 내용입니다.
> 원본 본문에 없던 설명을 `Appendix`에만 추가하고 본문은 건드리지 않았습니다.

위 표 `pii-qa/train`의 `자동 생성 1,100,088` 항목의 실체, **템플릿 + 슬롯 채우기(template + slot filling)** 방식의 프로그래매틱 생성이다. 생성 스크립트는 [`./code/gen.py`](./code/gen.py)에 함께 두었다.

#### 왜 GPT가 아닌 템플릿 방식인가

- **스케일**: 100만 건 규모를 GPT로 생성하면 비용·시간이 현실적이지 않다.
- **통제성**: PII NER 학습은 "원문 ↔ PII 위치가 `[MASK]`로 치환된 타겟"의 정확한 페어가 필요하다. 템플릿은 어떤 슬롯이 PII인지 사전에 확정되므로 라벨 일관성이 보장된다.
- **역할 분담**: GPT 생성은 소규모 고품질 문구 확보에, 템플릿 방식은 대량의 라벨 정합 데이터 확보에 각각 쓰였다.

#### 구조

- **슬롯 생성기**
  - `_generate_name()` — `korean_name_generator`로 한국인 이름 생성
  - `generate_phone_number()` — 지역번호 18종 × 구분자 5종(`-`, `.`, 공백, 없음, `)`) × 10% 확률의 국가번호(`+82)`, `+82.`) 조합
  - `generate_random_email()` — 5~20자 랜덤 로컬파트 + 도메인 목록에서 랜덤 선택
- **템플릿 패밀리 5종**
  - `single_name_text_forms` (10종) — 이름 1개 포함 문장
  - `double_name_text_forms` (19종) — 이름 2개 포함 문장
  - `single_name_with_phone_forms` (20종) — 이름 + 전화번호
  - `name_with_aws_forms` (18종) × `aws_resources` (100여종) — 이름 + AWS 서비스명 (실제 고객 지원 티켓 도메인을 반영)
  - `name_withe_mail_form` (3종) — 이름 + 이메일
- **출력 포맷**: `{"source_text": <원문>, "target_text": <PII가 [MASK]로 치환된 문장>}` jsonl 한 줄씩.

#### 예시 (source / target 페어)

| Family | source_text | target_text |
|--------|-------------|-------------|
| single_name | `안녕하세요 김민준님, 오늘 회의는 3시입니다.` | `안녕하세요 [MASK]님, 오늘 회의는 3시입니다.` |
| name_with_phone | `담당자: 이서연\n전화번호: 010-1234-5678` | `담당자: [MASK]\n전화번호: [MASK]` |
| name_with_aws | `박지후님, AWS EC2 인스턴스를 확인해 주시겠어요?` | `[MASK]님, AWS [MASK] 인스턴스를 확인해 주시겠어요?` |
| name_with_email | `보낸 사람: 최유진 <yjc_7@naver.com>` | `보낸 사람: [MASK] <[MASK]>` |

#### 한계

- 템플릿 패밀리당 문장 뼈대가 3~20개 수준이라 대량 생성 시 동일 형틀이 수천 번 반복된다. 모델이 문장 구조 자체를 외워 overfit할 위험이 있어, 실전에서는 Freshdesk 실데이터(2,297건)와 혼합하여 학습했다.
- AWS 리소스 문구는 특정 도메인(클라우드 고객 지원)에 편향되어 있다. 해당 도메인 외의 문장에서는 이 패밀리가 큰 도움이 되지 않는다.
- 자동 생성 포맷(`[MASK]` 치환 페어)은 디코더 SFT를 전제로 설계된 것이며, 인코더 NER(토큰 단위 BIO 태깅)로는 그대로 활용하기 어려운 구조다. `pii-ner`(5,272건)가 상대적으로 소량에 그친 것도 라벨 포맷 정합성 문제 때문이다 — 결론 섹션의 "인코더/디코더 마스킹 학습의 근본 차이" 논의와 같은 갈래.

---

## 본문 수정 내역

원본에서 발견된 명백한 오탈자와 미완결 문장은 본문에 직접 반영했습니다.

### 오탈자

- `gradiant_step` → `gradient_step` (H100 학습 파라미터 설명 부분)
- `generous한 모델` → `generative한 모델` (문맥상 생성형 모델 의미)
- `grox` → `Grok` (xAI의 모델명)

### 미완결 문장

- 「기타 데이터 수집」 섹션
  `수집하` → `수집하였다.` (원문 어미 탈자 보정)
- 「데이터셋의 포맷을 통합 관리하는것도 쉽지 않다」 섹션 마지막 문장
  `파일 포맷에 따라 장단점이 명확하여` → `파일 포맷에 따라 장단점이 명확하다.`
  (원문이 연결어미 `~하여`로 끝나고 후속 절이 없어 종결어미로 보정. 후속 내용이 누락된 것으로 보이나 작성 당시 의도는 확정 불가하여 최소 보정만 반영.)

## Errata (보완 사항, 본문 미반영)

본문 수정 외의 확인 사항을 기록합니다.

### 사실 확인 (정확함, 참고용)

- **"2024년 7월 25일 deepmind는 수학 올림피아드에서 은메달(28점)을 획득"**
  본문 기술은 정확합니다. Google DeepMind의 AlphaProof / AlphaGeometry 2가 IMO 2024에서 42점 만점 중 28점으로 은메달 기준을 충족한 것이 맞으며, 발표 시점도 2024년 7월 25일이 맞습니다. (참고로 같은 해 금메달 cutoff는 29점이었습니다.)
