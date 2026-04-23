# 한국어 민감 정보 필터 기초 모델 제작

> **Summary** — Methodology log and retrospective for the foundational
> Korean-language PII filter model that predates the main 01–05 series.
> Covers the NER-based approach, the PII masking dataset schema
> (`source_text`, `target_text`, `privacy_mask`, `span_labels`,
> `mbert_text_tokens`, `mbert_bio_labels`), a BertTokenizerFast-based
> Korean NER data-generation script, GPT-4-based dataset synthesis with
> license/quality caveats, Hugging Face private repo + Git-LFS upload
> flow, and unsloth + trl fine-tuning on Llama-3 8B (LoRA/QLoRA) in a
> Colab Jupyter notebook. Closes with a retrospective noting that larger
> datasets help, the 8B LoRA baseline already shows improvement, and the
> same fine-tuning cycle likely generalizes to QnA and source-code data.
> Typos and incomplete sentences found in later review were corrected
> inline and logged at the bottom; an Errata section records separate
> issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 5월

## 개요

한국어 문장의 민감정보 필터 모델 기초 모델을 제작하는 방안을 기록한다.

기초 모델 제작을 위해 Named Entity Recognition 기법을 사용했으며, 마스킹 데이터 약 3만건을 제작하여 학습을 진행하였다.

## NER

Named Entity Recognition, 이름, 지명, 이메일, 전문 용어 등의 단어를 Named Entity, 즉 개체명으로 정의하여 분류하고 이를 학습하는 방법을 의미한다.

데이터셋의 용도에 따라 이를 정의하는 방법은 다양하기 때문에 정답은 없다.

### PII Masking Dataset Format

학습을 위한 민감 정보 마스킹 모델을 다음과 같이 정의하였다.

*source_text: 필터되지 않은 텍스트*

*target_text: 필터된 텍스트*

*privacy_mask: 필터 할 텍스트의 정보*

*span_labels: label 정보*

*mbert_text_token: bert text token*

*mbert_bio_label: bert bio label*

예시)

```json
{
    "source_text": "홍길동은 2024년 4월 23일에 서울에서 회의를 가집니다.",
    "target_text": "[USERNAME]은 [DATE]에 [LOCATION]에서 회의를 가집니다.",
    "privacy_mask": [
        {
            "value": "홍길동",
            "label": "USERNAME",
            "start": 0,
            "end": 3
        },
        {
            "value": "2024년 4월 23일",
            "label": "DATE",
            "start": 5,
            "end": 17
        },
        {
            "value": "서울",
            "label": "LOCATION",
            "start": 19,
            "end": 21
        }
    ],
    "span_labels": [
        [0, 3, "USERNAME"],
        [5, 17, "DATE"],
        [19, 21, "LOCATION"]
    ],
    "mbert_text_tokens": [
        "[CLS]", "홍", "##길", "##동", "##은",
        "202", "##4", "##년", "4월", "23일",
        "##에", "서울", "##에서", "회", "##의를",
        "가", "##집", "##니다", ".", "[SEP]"
    ],
    "mbert_bio_labels": [
        "B-USERNAME", "B-USERNAME", "I-USERNAME", "I-USERNAME", "O",
        "B-DATE", "I-DATE", "I-DATE", "I-DATE", "I-DATE",
        "O", "B-LOCATION", "O", "O", "O",
        "O", "O", "O", "O", "B-USERNAME"
    ],
    "id": "40767A",
    "language": "Korean",
    "set": "train"
}
```

### Korean NER

한국어 학습 데이터 생성을 위한 NER 생성 코드를 개발하였다.

인명, 주소, 전화번호 등의 필터를 학습 할 수 있도록 Source Text와 Filter 정보를 Input으로 설정하고, Filtered Text와 token, BIO를 추출하여 JSONL 형태의 파일로 변환한다.

BertTokenizer를 이용하여 source text와 filter label을 이용하여 학습 가능한 데이터셋을 만드는 코드를 개발하였다. (llama는 bert를 사용한다)

본 코드는 BertTokenizerFast만 사용하므로 별도의 GPU가 필요한 작업은 아니므로, 로컬에서도 구동 가능하다.

```python
from transformers import BertTokenizerFast
import json

def auto_fill_indices(text, masks):
    for mask in masks:
        start_index = text.find(mask['value'])
        if start_index != -1:
            end_index = start_index + len(mask['value'])
            mask['start'] = start_index
            mask['end'] = end_index
        else:
            print(f"Warning: '{mask['value']}' not found in the text.")
    return masks

# 토크나이저 초기화
tokenizer = BertTokenizerFast.from_pretrained('bert-base-multilingual-cased')

# 입력 데이터
source = {
    "text": "홍길동은 2024년 4월 23일에 서울에서 회의를 가집니다.",
    "privacy_mask": [
        {"value": "홍길동", "label": "USERNAME"},
        {"value": "2024년 4월 23일", "label": "DATE"},
        {"value": "서울", "label": "LOCATION"}
    ]
}

source['privacy_mask'] = auto_fill_indices(source['text'], source['privacy_mask'])

# 타겟 텍스트 생성
target_text = source["text"]
for mask in reversed(source["privacy_mask"]):
    target_text = target_text[:mask["start"]] + f"[{mask['label']}]" + target_text[mask["end"]:]

# 토큰화 및 BIO 태깅
encoded_input = tokenizer.encode_plus(source["text"], return_offsets_mapping=True, return_tensors="pt")
tokens = tokenizer.convert_ids_to_tokens(encoded_input["input_ids"].flatten())
offsets = encoded_input["offset_mapping"].squeeze().tolist()
bio_labels = ['O'] * len(tokens)

# [CLS]와 [SEP] 토큰 제거
tokens = tokens[1:-1]     # [CLS]와 [SEP] 토큰을 제외합니다.
offsets = offsets[1:-1]   # 이에 상응하는 오프셋을 제외합니다.
bio_labels = bio_labels[1:-1]  # [CLS]와 [SEP]에 대한 레이블 제거

# BIO 레이블 지정
for mask in source["privacy_mask"]:
    for idx, (start, end) in enumerate(offsets):
        if start >= mask["start"] and end <= mask["end"]:
            label_prefix = "B-" if start == mask["start"] else "I-"
            bio_labels[idx] = f"{label_prefix}{mask['label']}"

# 출력 JSON 객체 생성
output = {
    "source_text": source["text"],
    "target_text": target_text,
    "privacy_mask": source["privacy_mask"],
    "span_labels": [[mask["start"], mask["end"], mask["label"]] for mask in source["privacy_mask"]],
    "mbert_text_tokens": tokens,
    "mbert_bio_labels": bio_labels,
    "id": "40767A",
    "language": "Korean",
    "set": "train"
}

# JSON 출력
print(json.dumps(output, ensure_ascii=False, indent=4))
```

실행 결과

![](./assets/media/image9.png)

### 사전 학습 데이터 생성

CSV 파일을 만들어 학습 가능한 데이터를 만드는 것이 목표
일부 데이터를 수기로 작성하였다.

학습용 raw 데이터는 CSV 파일로 저장하여, NER 수행 시 사용한다.

![](./assets/media/image5.png)

### Hugging face private repository 생성

HF의 Private Dataset Repository에 생성한 데이터셋을 commit하였다.

#### Hugging face 데이터 Git-LFS 반영

생성 데이터셋을 huggingface에 반영하기 위하여 git lfs를 사용한다.

먼저 git lfs 활성화

```bash
git lfs install
```

commit 데이터 중 대용량 데이터가 있을 경우 git lfs에 등록한다

```bash
git lfs track "*.<ext>"
```

.gitattribute 변경이 있으므로 커밋

```bash
git commit -m "<comment>"
```

push

```bash
git push
```

#### model, tokenizer 불러오기

![](./assets/media/image11.png)

모델을 불러올 때, Special tokens have been added in the vocabulary, make sure the associated word embeddings are fine-tuned or trained. 라는 문구를 확인 할 수 있는데, special token이 추가되면 fine tuning 전 이것을 임베딩해야한다는 내용임.

#### special token 추가

> **Note**: 파인 튜닝 진행 과정에서 special token 추가 과정이 필요없는 것으로 확인되어 토큰 추가 방법만 기록

~~한국어 필터 데이터를 학습하기 위한 special token \["COMPANY"\]와 \["ADDRESS"\]가 기존 데이터셋에 없는 것으로 추정되어, 한국어 필터에서 사용하는 special token을 모두 추가하는 코드 작성~~

![](./assets/media/image3.png)

#### 데이터셋 불러오기

hf에 업로드한 데이터셋을 다운로드하면 모델의 정보와 데이터셋의 전체 갯수를 확인 할 수 있음.

![](./assets/media/image8.png)

#### Fine tuning model 정의

![](./assets/media/image7.png)

#### Fine tuning 실행

trl

<https://huggingface.co/docs/trl/sft_trainer>

![](./assets/media/image10.png)

#### 테스트 / alpaca

alpaca 프롬프트로 unsloth llama3 모델을 테스트 할 수 있다.

Base model

> *(이미지 보안상 제거됨 — 원본에는 base model 추론 결과 스크린샷이 있었음)*

Customized model

> *(이미지 보안상 제거됨 — 원본에는 customized model 추론 결과 스크린샷이 있었음)*

#### (optional) hf model 업로드

내용을 hf model private repository에 업로드

> *(이미지 보안상 제거됨 — 원본에는 HuggingFace private repo 업로드 화면 스크린샷이 있었음)*

## 결론

데이터셋이 많을수록 원하는 결과를 얻기 쉬움

현재 8B lora 모델을 사용한 결과로도 어느정도 개선되는 부분을 확인 할 수 있었는데, 70B 모델로도 해보고 싶음.

fine-tuning 사이클을 돌려본 결과 다른 내용 QnA라던가 source-code 데이터도 fine tuning이 가능한 것 처럼 보임.

### Appendix. fine-tuning full source code (jupyter notebook)

원본 노트북은 [`./code/kr_pii_finetune_full.ipynb`](./code/kr_pii_finetune_full.ipynb)에 보관되어 있다. Unsloth + Llama 기반 PII fine-tuning 전체 흐름(데이터 로드 → SFTTrainer 학습 → 추론 검증 → 저장)이 담겨 있다.

> **Note**: 내부 파일경로(`/data/msp/...`)는 원본 실행 환경의 흔적이므로 보안상 필요한 경우 각자 수정해서 사용하십시오.

---

## 본문 수정 내역

**Typos / incomplete sentences (Conservative 모드)**

- 결론 섹션, "70B 모델로도 해보고싶음" → "70B 모델로도 해보고 싶음" (띄어쓰기 교정)
- 결론 섹션, "fine tuning이 가능한 것 처럼 보임" 문장 끝에 마침표 추가 (문장 종결 정리)

**보안상 제거된 이미지**

다음 스크린샷은 내부 데이터/계정 노출 우려로 제거했습니다. 본문 해당 위치에는 `*(이미지 보안상 제거됨 — ...)*` 인라인 표시만 남겼으며, 주변 서술은 원본 그대로 보존합니다.

- `image1` — HuggingFace private repository 업로드 화면
- `image2` — customized model 추론 결과
- `image4` — base model 추론 결과
- `image6` — GPT-4 생성 데이터 예시

## Errata (보완 사항, 본문 미반영)

- `mbert_text_token` / `mbert_bio_label` 본문 필드 설명은 단수형으로 기재되어 있으나 실제 JSON 예시의 키는 `mbert_text_tokens` / `mbert_bio_labels` (복수형)이다. 스키마 설명과 예시 간 불일치로 남겨둠.
- JSON 예시의 `mbert_bio_labels` 마지막 항목이 `[SEP]` 토큰 위치에 `B-USERNAME`으로 기재되어 있다. `[CLS]`/`[SEP]` 특수 토큰은 보통 `O`가 타당하므로 예시 오류 가능성 있음.
- "llama는 bert를 사용한다"는 설명은 부정확하다. Llama는 BERT 계열이 아닌 decoder-only Transformer이며, 본 노트에서 BertTokenizerFast를 사용한 이유는 토크나이저 선택(다국어 지원)에 한정된다.
- Git-LFS 절차에서 `git lfs track` 이후 `git add .gitattributes` 단계가 누락되어 있다. `.gitattributes` 변경을 커밋하려면 해당 파일을 먼저 stage 해야 한다.
- "Fine tuning model 정의" 섹션은 `TODO) 공부할예정 / unsloth`로만 표기되어 있어 미완결 상태임.
