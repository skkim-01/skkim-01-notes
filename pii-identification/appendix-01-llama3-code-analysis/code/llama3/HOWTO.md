### file info
##### m_v3.py
- fairscale을 torch로 변환하여 패러랠 설정 없이 torchinfo를 출력 할 수 있도록 코드 변경

### How to use
- 메모리와 같은 용량이 부족하면 args를 줄여가면서 코드 실행
```bash
$> python m_v3.py
```

### torchsummary
```bash
$> pip install torchinfo
```

### model summary
```python
from torchinfo import summary
print("#dbg \t m_v3 \t model.debug init")
params = ModelArgs()
print(f"#dbg \t m_v3 \t params:\n{params}")
model = Transformer(params)
print(f"#dbg \t m_v3 \t model:\n{model}")

summary(model, input_size=(1, params.max_seq_len), col_names=["input_size", "output_size", "num_params", "trainable"])
```

### base args
```python
class ModelArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None
    vocab_size: int = 100
    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    rope_theta: float = 500000

    max_batch_size: int = 32
    max_seq_len: int = 2048
```

### model 구조
```python
@dataclass
class ModelArgs:
    dim: int = 1024 
    n_layers: int = 32
    n_heads: int = 8  # Reduced number of heads
    n_kv_heads: Optional[int] = None
    vocab_size: int = 50000  # Example vocab size
    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 1e-5
    rope_theta: float = 500000

    max_batch_size: int = 16  # Reduced batch size
    max_seq_len: int = 512  # Reduced sequence length
```
- vocab size: 50000
- embedding dimension: 1024
- tranformerblock: 32
- head number: 8
- hidden-layer: 2816
  + e = embedding_dim * 4 
  + e = e*(2/3)
  + e = 가장 가까운 256의 배수(multiple_of)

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