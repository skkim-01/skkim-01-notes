# GPT-2 테스트

> **Summary** — Methodology log and retrospective for a small-scale GPT-2 (OpenAI `gpt-2` repository) hands-on test covering environment setup (Ubuntu 22.04, Python 3.7 venv via deadsnakes, TensorFlow 1.15.0), sample-data download for the 124M / 355M / 774M / 1558M checkpoints, unconditional and interactive conditional sample generation, per-function logging added to `model.py` / `sample.py`, and an exploratory embedding-vector experiment with FAISS. Notable aspect: the author explicitly documents that LLM first-principles remained opaque after the run, flags the cosine-vs-Euclidean / 3D-vs-2D mismatch between GPT embeddings and FAISS as the reason the embedding test was aborted, and closes with a decision to defer further work until TensorFlow / PyTorch study is complete. Typos and incomplete sentences found in later review were corrected inline and logged at the bottom; an Errata section records separate issues that did not warrant edits.
>
> **Language**: Korean · **작성일**: 2024년 4월

## 개요

오픈소스로 제공하는 GPT-2를 분석하여 LLM 동작 원리를 분석한다.

분석한 내용을 토대로 GPT-2 소스를 수정하여 LLM 동작 원리를 확인한다.

공개된 GPT-2 코드는 모델링 된 데이터셋으로 문장을 생성하는 과정에 대한 코드가 공개되어 있다.

샘플 데이터를 다운로드하여 임의의 문장을 생성하거나, CLI 형태의 프롬프트를 사용 할 수 있는 기능을 제공한다.

GPT-2를 분석하는 목적은 LLM을 더 잘 쓰기 위한 것으로 그 과정에서 LLM Modeling, Fine-tuning, embedding의 이해도를 올리기 위함이다.

## Clone the source code

<https://github.com/openai/gpt-2>

tensorflow 1.12.0

## Environment

ubuntu 22.04

python 3.7

pip

venv

### Resolve version collision

우분투 22.04의 기본 python version은 3.10

tensorflow 1.12.0은 python 3.6에서 동작

우분투 22.04에서 deadsnakes는 venv 3.6을 지원하지 않음

따라서 venv로 python 3.7, tensorflow 1.15 버전으로 테스트 진행해봄

#### Python 3.7 venv

```bash
sudo apt update
sudo apt install software-properties-common
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.7 python3.7-venv python3.7-dev
```

#### Create virtual environments & activate

```bash
python3.7 -m venv tf-venv
source tf-venv/bin/activate
```

#### Upgrade pip

```bash
pip install --upgrade pip setuptools wheel
```

#### Install tensorflow 1.15.0

```bash
pip install tensorflow==1.15.0
```

## GPT-2 Test Flight: Prerequisite

#### Install dependency

```bash
pip install -r requirements.txt
```

#### Sample data download

각각의 사이즈가 크고, 다운로드 회선 문제로 시간이 꽤나 소요되었다.

```bash
python download_model.py 124M
python download_model.py 355M
python download_model.py 774M
python download_model.py 1558M
```

#### Sample data format

GPT-2 오픈소스에서 제공하는 네 가지 모델의 샘플 데이터는 다음과 같다.

![](./assets/media/image4.png)

hparams / 모델에 대한 default paramenter: vocab, nn-layer, hidden-layer 등의 파라미터 설정

checklist / 텐서에서 학습한 내용의 체크포인트

model / 학습 데이터에 대한 내용(index, metadata, learned data)

vocab / 사용 단어에 대한 bpe 목록(byte pair encoding)

모델의 규모에 따라 파라미터나 데이터 사이즈가 다르며, 모델이 클 수록 질문에 대한 정확한 이해 후 정교한 답변이 생성될 것으로 예상된다.

## GPT-2 Test Flight: Unconditional Sample Generation

<https://github.com/openai/gpt-2/blob/master/DEVELOPERS.md#unconditional-sample-generation>

Seed를 기반으로 tf session을 만들어 문장을 생성한다.

Seed가 같으면 항상 같은 문장을 생성한다.

#### .env

```bash
export PYTHONIOENCODING=UTF-8
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

#### load_env.sh

```bash
#!/bin/bash
set -a
source .env
set +a
```

#### Execute

sample is stored in `/tmp/samples`

```bash
source load_env.sh && python3 src/generate_unconditional_samples.py | tee /tmp/samples
```

#### Screenshots

GPT-2가 권장하는 버전인 python=3.6, tf=1.12.0을 사용하지 않아 tensorflow의 warning message를 출력하지만, 문장이 생성되는 것을 확인 할 수 있다.

![](./assets/media/image8.png)

## GPT-2 Test Flight: Interactive conditional sample

<https://github.com/openai/gpt-2/blob/master/DEVELOPERS.md#conditional-sample-generation>

위에서 기록한 "Unconditional Sample Generation", 문장 생성 방법과 동일하게 실행 가능하다.

CLI에서 입력한 텍스트를 기반으로 문장을 생성한다.

LLM의 모델과 HyperParameter에 따라 생성된 컨텐츠의 내용이 달라진다.

#### .env

```bash
export PYTHONIOENCODING=UTF-8
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

#### load_env.sh

```bash
#!/bin/bash
set -a
source .env
set +a
```

#### Execute

sample is stored in `/tmp/samples`

```bash
source load_env.sh && python3 src/generate_unconditional_samples.py | tee /tmp/samples
```

#### Screenshots

![](./assets/media/image5.png)

console input에 입력한 문장과 관계없는 내용이긴 하지만, 문장이 생성되는 것을 확인 할 수 있다.

GPT-2를 돌려보는 근본적인 이유인 LLM의 기본적인 원리는 도무지 모르는 상태 인 것은 마찬가지이다. 그저 문장이 모델을 통해 만들어지고, 모델의 크기에 따라 정교함의 차이가 있다는 것을 확인하였다.

따라서 로그 노가다를 통해 알 수 있는 것이 있는지 확인해보기로 하였다.

## GPT-2 Practice-1: Logging with model / sample

따라서 이를 좀 더 쉽게 따라가기 위하여 model.py, sample.py의 모든 함수에 로그를 출력해 보았다.

특이한 점은, interactive sample에서 답변을 생성하는 과정에서는 model, sample 파일에 접근하지 않고 메모리, CPU 리소스만 사용하여 답변을 생성하는 것을 확인하였다.

로그를 출력하여 실행해본 결과로, 텐서플로우 코드가 조금 더 보이기 시작했고, 그 뿐이다.

### model.py / log

먼저, 모델링에 대한 로그를 출력하였다. 모든 로그를 가져온 것은 아니고, 일부 내용만 발췌한 것이다.

gpt-2 프로세스를 시작하면 모델 파일을 텐서플로우에 불러오며, checkpoint 파일으로 학습한 데이터의 그래프를 불러오는 작업을 하는 것으로 보인다.

![](./assets/media/image2.png)

![](./assets/media/image7.png)

![](./assets/media/image9.png)

### sample.py / log

샘플링에 대한 로그를 출력하였다. 이 또한 프로세스 시작 시점에 모델링 파라미터와, 샘플링 파라미터인 temperature, top-k, top-p등의 파라미터를 설정하고 시작하였다.

![](./assets/media/image10.png)

### Generate sentence: Prompt

문장을 생성하는 과정에서는 model, sample에 정의된 python 함수를 실행하지 않는 것으로 보인다.

함수에 기록한 로그가 출력되지 않고, CPU, Memory만 점유하여 답변을 생성하는 것을 확인하였다.

다음은 'text' 키워드를 모델 프롬프트에 입력하였을 때의 로그이며, input bpe encoding value, output text bpe encoding value와 같은 것을 출력하도록 로그를 작성하였다.

중요한지는 모르는데 다시 한 번 말하지만, 텐서플로우 및 샘플링 과정에서 작성한 로그는 출력되지 않는다.

![](./assets/media/image3.png)

![](./assets/media/image1.png)

답변을 생성하는 과정에서 물리 서버의 성능을 모니터링 해 보면, CPU, 메모리의 사용량이 큰 것을 확인 할 수 있다.

테스트 서버의 성능이 더 좋았더라면 조금 더 원활한 테스트를 해 볼 수 있었을텐데.

![](./assets/media/image6.png)

interactive sample 코드를 보면, 모델에 대한 정의를 하는데, 그냥 생성하는 것과 같은 샘플링 함수를 사용한다.

코드에 따르면 프롬프트로부터 답변을 생성하는 과정은 프롬프트를 BPE로 인코딩 한 후 텐서플로우의 session.run을 수행하는 과정밖에 없으며, session.run의 결과는 BPE 바이트(토큰)이며, 이를 디코딩하여 화면에 출력하는 것이 전부인 것을 확인하였다.

```python
def interact_model(
    model_name='355M',
    seed=None,
    nsamples=1,
    batch_size=1,
    length=None,
    temperature=1,
    top_k=40,
    top_p=1,
    models_dir='models',
):
    """
    Interactively run the model
    :model_name=124M : String, which model to use
    :seed=None : Integer seed for random number generators, fix seed to reproduce
     results
    :nsamples=1 : Number of samples to return total
    :batch_size=1 : Number of batches (only affects speed/memory). Must divide nsamples.
    :length=None : Number of tokens in generated text, if None (default), is
     determined by model hyperparameters
    :temperature=1 : Float value controlling randomness in boltzmann
     distribution. Lower temperature results in less random completions. As the
     temperature approaches zero, the model will become deterministic and
     repetitive. Higher temperature results in more random completions.
    :top_k=0 : Integer value controlling diversity. 1 means only 1 word is
     considered for each step (token), resulting in deterministic completions,
     while 40 means 40 words are considered at each step. 0 (default) is a
     special setting meaning no restrictions. 40 generally is a good value.
    :models_dir : path to parent folder containing model subfolders
     (i.e. contains the <model_name> folder)
    """
    models_dir = os.path.expanduser(os.path.expandvars(models_dir))
    if batch_size is None:
        batch_size = 1
    assert nsamples % batch_size == 0

    enc = encoder.get_encoder(model_name, models_dir)
    hparams = model.default_hparams()
    with open(os.path.join(models_dir, model_name, 'hparams.json')) as f:
        hparams.override_from_dict(json.load(f))
    if length is None:
        length = hparams.n_ctx // 2
    elif length > hparams.n_ctx:
        raise ValueError("Can't get samples longer than window size: %s" % hparams.n_ctx)

    with tf.Session(graph=tf.Graph()) as sess:
        context = tf.placeholder(tf.int32, [batch_size, None])
        np.random.seed(seed)
        tf.set_random_seed(seed)
        output = sample.sample_sequence(
            hparams=hparams, length=length,
            context=context,
            batch_size=batch_size,
            temperature=temperature, top_k=top_k, top_p=top_p
        )

        saver = tf.train.Saver()
        ckpt = tf.train.latest_checkpoint(os.path.join(models_dir, model_name))
        saver.restore(sess, ckpt)

        while True:
            raw_text = input("Model prompt >>> ")
            while not raw_text:
                print('Prompt should not be empty!')
                raw_text = input("Model prompt >>> ")
            context_tokens = enc.encode(raw_text)
            log_info(raw_text)
            log_debug(context_tokens)
            log_debug(batch_size)
            generated = 0
            for _ in range(nsamples // batch_size):
                out = sess.run(output, feed_dict={
                    context: [context_tokens for _ in range(batch_size)]
                })[:, len(context_tokens):]
                log_error(out)
                for i in range(batch_size):
                    generated += 1
                    text = enc.decode(out[i])
                    print("=" * 40 + " SAMPLE " + str(generated) + " " + "=" * 40)
                    print(text)
            print("=" * 80)
```

### Generate sentence: Start token

문장을 생성하는 것도 거의 유사한 과정으로 동작하나, 샘플링 시퀀스를 만드는 시점에 context가 아닌 start_token을 사용하는 것을 확인하였다. 이 또한 위에서 테스트한 내용과 동일하게 문장을 생성하는 과정에서 별도의 로그가 출력되지 않는 것을 확인하였다.

```python
#!/usr/bin/env python3

import fire
import json
import os
import numpy as np
import tensorflow as tf

import model, sample, encoder
from console_log import log_info, log_debug

def sample_model(
    model_name='124M',
    seed=None,
    nsamples=1,
    batch_size=1,
    length=None,
    temperature=1,
    top_k=0,
    top_p=1,
    models_dir='models',
):
    """
    Run the sample_model
    :model_name=124M : String, which model to use
    :seed=None : Integer seed for random number generators, fix seed to
     reproduce results
    :nsamples=0 : Number of samples to return, if 0, continues to
     generate samples indefinately.
    :batch_size=1 : Number of batches (only affects speed/memory).
    :length=None : Number of tokens in generated text, if None (default), is
     determined by model hyperparameters
    :temperature=1 : Float value controlling randomness in boltzmann
     distribution. Lower temperature results in less random completions. As the
     temperature approaches zero, the model will become deterministic and
     repetitive. Higher temperature results in more random completions.
    :top_k=0 : Integer value controlling diversity. 1 means only 1 word is
     considered for each step (token), resulting in deterministic completions,
     while 40 means 40 words are considered at each step. 0 (default) is a
     special setting meaning no restrictions. 40 generally is a good value.
    :models_dir : path to parent folder containing model subfolders
     (i.e. contains the <model_name> folder)
    """
    models_dir = os.path.expanduser(os.path.expandvars(models_dir))

    enc = encoder.get_encoder(model_name, models_dir)
    hparams = model.default_hparams()
    with open(os.path.join(models_dir, model_name, 'hparams.json')) as f:
        hparams.override_from_dict(json.load(f))
    if length is None:
        length = hparams.n_ctx
    elif length > hparams.n_ctx:
        raise ValueError("Can't get samples longer than window size: %s" % hparams.n_ctx)
    log_debug(f'hparams= {hparams}')

    with tf.Session(graph=tf.Graph()) as sess:
        log_debug(f'seed= {seed}')
        np.random.seed(seed)
        tf.set_random_seed(seed)

        output = sample.sample_sequence(
            hparams=hparams, length=length,
            start_token=enc.encoder['<|endoftext|>'],
            batch_size=batch_size,
            temperature=temperature, top_k=top_k, top_p=top_p
        )[:, 1:]

        saver = tf.train.Saver()
        ckpt = tf.train.latest_checkpoint(os.path.join(models_dir, model_name))
        saver.restore(sess, ckpt)

        generated = 0
        while nsamples == 0 or generated < nsamples:
            out = sess.run(output)
            for i in range(batch_size):
                generated += batch_size
                text = enc.decode(out[i])
                print("=" * 40 + " SAMPLE " + str(generated) + " " + "=" * 40)
                print(text)

if __name__ == '__main__':
    fire.Fire(sample_model)
```

## GPT-2 Practice-2: Print embedding vector

본문의 내용은 직접 작성한 내용이 아님을 먼저 기록한다.

GPT-4를 통해 문장을 임베딩한 결과를 벡터로 출력하는 코드를 작성하였으며, 이를 벡터 DB에 넣어 결과를 비교하는 것을 시도하였으나, 상황이 좋지 않아 일단 중단하였다.

테스트를 진행한 결과를 로그로 남겨두기 위하여 일단 간단하게나마 자료를 작성한다.

구현한 내용은 다음과 같다.

문장을 BPE로 인코딩하여 텐서 그래프에 입력

임베딩 결과 변환

임베딩 결과를 faiss에 insert

> **Note**: faiss: meta에서 개발한 in-memory vector DB

faiss에 기록된 벡터(문장 리스트) 사이의 유사도 검사

문제점은 다음과 같다.

GPT에서 벡터 간 유사도는 코사인 유사도를 사용하나, faiss는 유클리디안 유사도를 사용함

임베딩 결과는 3차원 벡터로 표시되나, faiss는 2차원 벡터의 유사도를 계산함

임베딩 결과를 출력하는 과정을 하나도 이해하고 있지 않기 때문에 임베딩 결과에 대한 유사도를 확인하여 귀납적으로 증명하는 게 목적이었으나, 유사도 계산 알고리즘 또한 다르기 때문에 현재 상황에서는 의미가 없는 것 같아 테스트를 중단하였다.

### model/get_embedding

```python
def get_embeddings(hparams, X):
    with tf.variable_scope('model', reuse=tf.AUTO_REUSE):
        # 모델의 임베딩 부분
        wte = tf.get_variable('wte', [hparams.n_vocab, hparams.n_embd], initializer=tf.random_normal_initializer(stddev=0.02))
        wpe = tf.get_variable('wpe', [hparams.n_ctx, hparams.n_embd], initializer=tf.random_normal_initializer(stddev=0.01))

        # 토큰 포지션
        position_ids = tf.range(0, tf.shape(X)[1], dtype=tf.int32)[tf.newaxis, :]

        # 단어 임베딩 및 포지션 임베딩 적용
        token_embeddings = tf.gather(wte, X)
        position_embeddings = tf.gather(wpe, position_ids)

        log_debug(f'token_embeddings.shape: {token_embeddings.shape}')
        log_debug(f'position_embeddings.shape: {position_embeddings.shape}')

        # 최종 임베딩: 단어 임베딩과 포지션 임베딩의 합
        embeddings = token_embeddings + position_embeddings
        return embeddings
```

### cmd_last_embedding_layer

```python
import os
import json
import tensorflow as tf
import numpy as np

import model, encoder
from console_log import log_debug, log_info, log_error

def get_embeddings(sentence, model_name='124M', models_dir='models'):
    enc = encoder.get_encoder(model_name, models_dir)
    hparams = model.default_hparams()
    with open(os.path.join(models_dir, model_name, 'hparams.json')) as f:
        hparams.override_from_dict(json.load(f))

    # 문장을 토큰 ID 시퀀스로 인코딩
    token_ids = enc.encode(sentence)
    token_ids = np.array(token_ids, dtype=np.int32)[None, :]  # 배치 차원 추가

    # 텐서플로우 그래프와 세션 초기화
    tf.reset_default_graph()
    sess = tf.Session()

    # 모델 입력 준비
    context = tf.placeholder(tf.int32, [1, None])

    # 모델의 마지막 임베딩 레이어 출력 가져오기 (model.py 수정 필요)
    embeddings = model.get_embeddings(hparams=hparams, X=context)

    # 모델 실행 및 임베딩 가져오기
    sess.run(tf.global_variables_initializer())
    feed_dict = {context: token_ids}
    sentence_embeddings = sess.run(embeddings, feed_dict=feed_dict)

    # 세션 종료
    sess.close()

    return sentence_embeddings

#######################################################
# faiss에 임베딩 벡터 기록
import faiss

# Faiss 인덱스 초기화는 실제 임베딩을 얻은 후에 수행
index_initialized = False
sentences = [
    "sun",
    "sunday",
    "moon",
    "moonlight",
    "What day of the week is November 3, 2017?",  # friday
]

for sentence in sentences:
    log_info(f'sentence: {sentence}')
    embeddings = get_embeddings(sentence)
    average_embedding = np.mean(embeddings, axis=1)
    #average_embedding = embeddings[:, 0, :]
    log_debug(f'vector: {embeddings.shape} / {average_embedding.shape}')

    if not index_initialized:
        embedding_dim = average_embedding.shape[-1]  # 임베딩 벡터의 차원
        index = faiss.IndexFlatL2(embedding_dim)  # L2 거리를 사용하는 Flat 인덱스
        index_initialized = True

    index.add(average_embedding)  # 임베딩 추가
    log_error(f'Faiss index contains {index.ntotal} vectors.')

############################################################
# faiss에 임베딩 벡터와 가장 가까운 거리의 문자 검색
prompt_sentences = [
    'darkness',
    'friday'
]

for ps in prompt_sentences:
    log_info(f'query_sentence: {ps}')
    query_sentence_embedding = get_embeddings(ps)
    query_sentence_avg_embedding = np.mean(query_sentence_embedding, axis=1)
    D, I = index.search(query_sentence_avg_embedding, k=2)
    for i, idx in enumerate(I[0]):
        log_debug(f"{i+1}번째 가장 가까운 문장: {sentences[idx]}, 거리: {D[0][i]}")
```

### 실행 결과 스크린샷

임베딩의 이해도나 faiss의 유사도 계산에 대한 이해도가 없어 결과는 수행되나 왜 이런 결과가 나오는지 모른다.

![](./assets/media/image11.png)

## 결론

이 외에도 테스트 할 내용은 많을텐데, 현 시점(2024. 04)에서 테스트를 진행한다고 해서 모델에 대한 이해도나 Finetune 방법을 더이상 알 수 없을 것으로 판단하여 코드 분석은 여기서 중단한다. 여기서 더 진행하기 위하여 tensor에 대한 스터디가 필요한 것으로 판단하여 tensorflow와 pytorch에 대한 스터디를 진행할 예정이다.

GPT-2 파인 튜닝의 경우에는 huggingface 또는 github repository에서 여러 방법을 찾을 수 있는데, 결과적으로는 tensorflow에 레이어를 추가하는 것으로 finetune 하는 것을 확인하였다.

한국어 학습에 대한 내용도 어렵지 않게 찾을 수 있었으며, 코드를 확인 한 결과, 역시 하나도 모르겠다는 것으로 결론지었다..

tensorflow에 대한 공부를 진행 한 후 다시 이 내용을 정리하고자 한다.

---

## 본문 수정 내역

- **Typo fix (Korean)**: `접유하여` → `점유하여` (in "CPU, Memory만 점유하여 답변을 생성하는 것을 확인하였다.")
- **Typo fix (English)**: `output text bpe encoding vaule` → `output text bpe encoding value`
- **Typo fix (English)**: `텐서플로우의 sesssion.run` → `텐서플로우의 session.run` (prose only; code blocks retain original spelling where applicable — note the docstring `indefinately` in the second Python block is preserved as source-faithful code)

## Errata (보완 사항, 본문 미반영)

- **인용 코드 내 docstring 오타**: 두 번째 Python 블록 `:nsamples=0` docstring에 `indefinately` (→ `indefinitely`) 오타가 있다. 원 저작자가 붙여넣은 코드 발췌를 그대로 보존하기 위해 수정하지 않았다.
- **TensorFlow 1.x 스택이 outdated**: 절차 전체가 TensorFlow 1.15 + Python 3.7 (deadsnakes) 기반이다. TF 1.x는 더 이상 유지보수되지 않으며 Python 3.7은 2023년 6월 EOL. 이 노트를 재현하려는 독자는 `tf.compat.v1` 사용 또는 TF 2.x / PyTorch 포팅이 필요하다. 본문 결론 부분에서 저자도 이미 같은 방향을 시사.
- **임베딩 실험이 중간에 중단됨**: 본문은 GPT가 코사인 유사도를 쓰고 FAISS `IndexFlatL2`는 L2 (Euclidean) 거리를 쓴다고 정리하면서, 임베딩을 "3차원", FAISS를 "2차원"으로 서술한다. 차원 표기가 부정확하다 — `token_embeddings`의 실제 shape는 `[batch, seq_len, n_embd]`(rank-3 텐서)이며, 본문 코드는 `axis=1` 평균을 취해 `[batch, n_embd]`(rank-2)로 만든 후 FAISS에 넣는다. FAISS 자체가 "2D 벡터"로 제한되는 것은 아니다. *작성 당시 텐서 rank / 임베딩 차원 개념이 잡히지 않은 상태에서 쓴 표현이며, 본문은 그 상태를 보존.*
