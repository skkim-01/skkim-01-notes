### 개요
- llama3 모델 동작 원리를 코드 기반으로 분석

##### 자연어 텍스트를 tokenizer로 encode(전처리: tokenizer)
- tictoken을 이용한 텍스트 인코드
- vocab index array 출력
- index array를 seq_length by vocab_size의 matrix로 변환(embedding)

##### Dimension reduction
- seq_leng by vocab_size matrix의 vocab_size를 embedding_dim으로 차원 축소
  + one hot encoding과 같은 기법으로 차원을 축소하여 모델 신뢰도 및 성능 향상
- [512, 50000] -> [512, 4096]

##### Transformer 동작
###### input embedding을 input으로 하여 output을 추론하는 과정의 개요
- input embedding 매트릭스를 embedding dimension으로 차원 축소
- transformer-block을 모듈로 정의
- transformer-block의 결과값 out을 RMSNorm으로 표준화
- 차원 축소된 결과 매트릭스를 output embedding으로 선형 변환(차원 확장)

##### TransformerBlock 동작
###### 입력 x에 대한 출력 h를 구하는 과정의 개요
- 입력 데이터 x를 RMSNorm으로 표준화한 nx 연산
- Self-Attention 연산으로 가중치를 더한 o를 출력
- 입력값 x와 Self-Attention 결과 o를 합한 h를 다시 RMSNorm
- feed_forward로 Hidden-layer 연산
- h + feed_forward 결과를 출력

##### Attention
###### self-attention을 수행하는 encoder
- 하나의 TransformerBlock은 전체 차원에서 n_head만큼 차원을 분할하여 각각 Self-Attention을 수행
  + 이것이 멀티헤드 어텐션

###### 절차
- 입력 x에 대하여 multi-head attention을 위한 head dimension을 구함
  + embedding_dim / n_head
  + 4096 / 8 = 512
- 여덟개의 헤드는 각각 다음 동작을 수행
- 입력값 x에 대한 q, k, v 텐서 정의
- 토큰 위치 정보를 추가로 인코딩하여 정확도 향상
  + Positional Encoding / RoFE
  + q, k -> xq, xk
- cache를 이용한 이전 시퀀스의 정보를 포함하여 정확도 향상
  + xq를 cache_k, cache_v에 추가
  + 현재 k, v에 이전 시퀀스의 캐시 정보를 더함 -> keys, values
- (optional) kv_header 크기와 n_head 크기가 다르다면 reshape
- Attention Score 계산
  + xq, keys 내적(matrix 곱연산) / head dimesions 제곱근
- 가중치 변환
  + Attention Score에 softmax function 적용
- values에 가중치 적용
  + 가중치, values 내적(matrix 곱연산)
- 모든 헤드의 가중치가 적용된 values 값 합연산을 출력 


##### FeedForward
###### Hidden layer를 이용한 출력 텐서 계산
- Tensorflow의 dense와 마찬가지로 활성화 함수를 통해 출력 값을 생성하는 단계
- hidden layer가 클수록 예측 값의 범위가 넓어짐, 속도가 느려지고 과적합의 가능성이 커진다

###### 절차
- Hidden layer 갯수 정의. hidden_dim
  + e = embedding_dim * 4 
  + e = e*(2/3)
  + e = 가장 가까운 256의 배수(multiple_of)
- 입력값 x를 세 개의 matrix로 선형 변환
  + hidden layer 연산을 마친 후 다시 embedding layer로 차원을 변환하기 위하여 세 개의 matrix 정의
  + 입력 x를 두 개의 dim by hidden_dim 매트릭스로 선형 변환. w1, w3
  + 입력 x를 하나의 hidden_dim by dim 매트릭스로 선형 변환. w2
- sigmoid(w1), w3 element wise product(같은 mbyn 매트릭스의 곱, 단순곱)
  + 엘리먼트에 sigmoid 값을 적용하여 embedding dimension 값을 출력


### Appendix
###### Single GPU로 치환한 모델 코드
- fairscale 코드를 pytorch 코드로 변환하여 single gpu에서 작은 param size로 구동 가능하게 소스 변경
```python
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import nn
from torchinfo import summary

@dataclass
class ModelArgs:
    dim: int = 1024  # Reduced model dimension
    n_layers: int = 12  # Reduced number of layers
    n_heads: int = 8  # Reduced number of heads
    n_kv_heads: Optional[int] = None
    vocab_size: int = 50000  # Example vocab size
    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    rope_theta: float = 500000

    max_batch_size: int = 16  # Reduced batch size
    max_seq_len: int = 512  # Reduced sequence length


class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """torch.repeat_interleave(x, dim=2, repeats=n_rep)"""
    bs, slen, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, n_kv_heads, n_rep, head_dim)
        .reshape(bs, slen, n_kv_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        self.n_local_heads = args.n_heads
        self.n_local_kv_heads = self.n_kv_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(args.n_heads * self.head_dim, args.dim, bias=False)

        self.cache_k = torch.zeros(
            (
                args.max_batch_size,
                args.max_seq_len,
                self.n_local_kv_heads,
                self.head_dim,
            )
        ).cuda()
        self.cache_v = torch.zeros(
            (
                args.max_batch_size,
                args.max_seq_len,
                self.n_local_kv_heads,
                self.head_dim,
            )
        ).cuda()

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor],
    ):
        bsz, seqlen, _ = x.shape
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)

        xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis)

        self.cache_k = self.cache_k.to(xq)
        self.cache_v = self.cache_v.to(xq)

        self.cache_k[:bsz, start_pos : start_pos + seqlen] = xk
        self.cache_v[:bsz, start_pos : start_pos + seqlen] = xv

        keys = self.cache_k[:bsz, : start_pos + seqlen]
        values = self.cache_v[:bsz, : start_pos + seqlen]

        # repeat k/v heads if n_kv_heads < n_heads
        keys = repeat_kv(
            keys, self.n_rep
        )  # (bs, cache_len + seqlen, n_local_heads, head_dim)
        values = repeat_kv(
            values, self.n_rep
        )  # (bs, cache_len + seqlen, n_local_heads, head_dim)

        xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        keys = keys.transpose(1, 2)  # (bs, n_local_heads, cache_len + seqlen, head_dim)
        values = values.transpose(
            1, 2
        )  # (bs, n_local_heads, cache_len + seqlen, head_dim)
        scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores + mask  # (bs, n_local_heads, seqlen, cache_len + seqlen)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)
        output = torch.matmul(scores, values)  # (bs, n_local_heads, seqlen, head_dim)
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        return self.wo(output)


class FeedForward(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        multiple_of: int,
        ffn_dim_multiplier: Optional[float],
    ):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        # custom dim factor multiplier
        if ffn_dim_multiplier is not None:
            hidden_dim = int(ffn_dim_multiplier * hidden_dim)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads
        self.attention = Attention(args)
        self.feed_forward = FeedForward(
            dim=args.dim,
            hidden_dim=4 * args.dim,
            multiple_of=args.multiple_of,
            ffn_dim_multiplier=args.ffn_dim_multiplier,
        )
        self.layer_id = layer_id
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        start_pos: int,
        freqs_cis: torch.Tensor,
        mask: Optional[torch.Tensor],
    ):
        h = x + self.attention(self.attention_norm(x), start_pos, freqs_cis, mask)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out


class Transformer(nn.Module):
    def __init__(self, params: ModelArgs):
        super().__init__()
        self.params = params
        self.vocab_size = params.vocab_size
        self.n_layers = params.n_layers

        self.tok_embeddings = nn.Embedding(params.vocab_size, params.dim)

        self.layers = torch.nn.ModuleList()
        for layer_id in range(params.n_layers):
            self.layers.append(TransformerBlock(layer_id, params))

        self.norm = RMSNorm(params.dim, eps=params.norm_eps)
        self.output = nn.Linear(params.dim, params.vocab_size, bias=False)

        self.freqs_cis = precompute_freqs_cis(
            params.dim // params.n_heads,
            params.max_seq_len * 2,
            params.rope_theta,
        )

    @torch.inference_mode()
    def forward(self, tokens: torch.Tensor, start_pos: int = 0):
        _bsz, seqlen = tokens.shape
        tokens = tokens.long()  # Convert tokens to LongTensor
        h = self.tok_embeddings(tokens)
        self.freqs_cis = self.freqs_cis.to(h.device)
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]

        mask = None
        if seqlen > 1:
            mask = torch.full((seqlen, seqlen), float("-inf"), device=tokens.device)

            mask = torch.triu(mask, diagonal=1)

            # When performing key-value caching, we compute the attention scores
            # only for the new sequence. Thus, the matrix of scores is of size
            # (seqlen, cache_len + seqlen), and the only masked entries are (i, j) for
            # j > cache_len + i, since row i corresponds to token cache_len + i.
            mask = torch.hstack(
                [torch.zeros((seqlen, start_pos), device=tokens.device), mask]
            ).type_as(h)

        for layer in self.layers:
            h = layer(h, start_pos, freqs_cis, mask)
        h = self.norm(h)
        output = self.output(h).float()
        return output

# 모델 인스턴스 생성
params = ModelArgs()
model = Transformer(params)


# 모델 요약 출력
summary(model, input_size=(1, params.max_seq_len), col_names=["input_size", "output_size", "num_params", "trainable"])
```

##### 모델 구조 출력
- 아래 내용은 모델 크기를 임의로 줄여 출력한 것이므로, 알아서 잘 걸러야
```bash
Transformer(
  (tok_embeddings): Embedding(50000, 1024)
  (layers): ModuleList(
    (0-31): 32 x TransformerBlock(
      (attention): Attention(
        (wq): Linear(in_features=1024, out_features=1024, bias=False)
        (wk): Linear(in_features=1024, out_features=1024, bias=False)
        (wv): Linear(in_features=1024, out_features=1024, bias=False)
        (wo): Linear(in_features=1024, out_features=1024, bias=False)
      )
      (feed_forward): FeedForward(
        (w1): Linear(in_features=1024, out_features=2816, bias=False)
        (w2): Linear(in_features=2816, out_features=1024, bias=False)
        (w3): Linear(in_features=1024, out_features=2816, bias=False)
      )
      (attention_norm): RMSNorm()
      (ffn_norm): RMSNorm()
    )
  )
  (norm): RMSNorm()
  (output): Linear(in_features=1024, out_features=50000, bias=False)
)
```

```bash
============================================================================================================================================
Layer (type:depth-idx)                   Input Shape               Output Shape              Param #                   Trainable
============================================================================================================================================
Transformer                              [1, 512]                  [1, 512, 50000]           --                        True
├─Embedding: 1-1                         [1, 512]                  [1, 512, 1024]            51,200,000                True
├─ModuleList: 1-2                        --                        --                        --                        True
│    └─TransformerBlock: 2-1             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-1                 [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-2               [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-3                 [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-4             [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-2             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-5                 [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-6               [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-7                 [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-8             [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-3             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-9                 [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-10              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-11                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-12            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-4             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-13                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-14              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-15                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-16            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-5             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-17                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-18              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-19                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-20            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-6             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-21                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-22              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-23                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-24            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-7             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-25                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-26              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-27                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-28            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-8             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-29                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-30              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-31                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-32            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-9             [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-33                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-34              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-35                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-36            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-10            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-37                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-38              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-39                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-40            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-11            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-41                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-42              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-43                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-44            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-12            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-45                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-46              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-47                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-48            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-13            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-49                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-50              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-51                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-52            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-14            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-53                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-54              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-55                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-56            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-15            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-57                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-58              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-59                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-60            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-16            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-61                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-62              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-63                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-64            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-17            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-65                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-66              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-67                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-68            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-18            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-69                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-70              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-71                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-72            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-19            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-73                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-74              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-75                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-76            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-20            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-77                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-78              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-79                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-80            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-21            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-81                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-82              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-83                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-84            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-22            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-85                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-86              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-87                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-88            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-23            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-89                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-90              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-91                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-92            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-24            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-93                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-94              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-95                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-96            [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-25            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-97                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-98              [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-99                [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-100           [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-26            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-101               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-102             [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-103               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-104           [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-27            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-105               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-106             [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-107               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-108           [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-28            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-109               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-110             [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-111               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-112           [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-29            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-113               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-114             [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-115               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-116           [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-30            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-117               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-118             [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-119               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-120           [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-31            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-121               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-122             [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-123               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-124           [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
│    └─TransformerBlock: 2-32            [1, 512, 1024]            [1, 512, 1024]            --                        True
│    │    └─RMSNorm: 3-125               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─Attention: 3-126             [1, 512, 1024]            [1, 512, 1024]            4,194,304                 True
│    │    └─RMSNorm: 3-127               [1, 512, 1024]            [1, 512, 1024]            1,024                     True
│    │    └─FeedForward: 3-128           [1, 512, 1024]            [1, 512, 1024]            8,650,752                 True
├─RMSNorm: 1-3                           [1, 512, 1024]            [1, 512, 1024]            1,024                     True
├─Linear: 1-4                            [1, 512, 1024]            [1, 512, 50000]           51,200,000                True
============================================================================================================================================
Total params: 513,508,352
Trainable params: 513,508,352
Non-trainable params: 0
Total mult-adds (M): 513.51
============================================================================================================================================
Input size (MB): 0.00
Forward/backward pass size (MB): 1890.91
Params size (MB): 2054.03
Estimated Total Size (MB): 3944.95
============================================================================================================================================
```