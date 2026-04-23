# Learning Curve

> **Summary** — Methodology log for capturing PII model training metrics via a custom `TrainerCallback` and pyplot-based learning curves. Covers the on-device layout for saved models (training log + curve PNG per run), a `LearningCurveCallback` implementation that hooks `on_step_end` to record train/validation/test losses against `global_step`, sample curve screenshots including an underfitting case that plateaus around step 300, the automated next-dataset generation step that slices 100 unseen Freshdesk items through inference into an SFT-formatted JSON, and the manual dataset-addition convention. Complements the TensorBoard section of `03-model-training/`. The body is preserved as originally written; no issues surfaced in later review.
>
> **Language**: Korean · **작성일**: 2024년 5월

모델 학습의 결과를 지표로 표현하는 것은 매우 중요하다.

모든 학습 결과에 대한 증명을 다른 데이터셋으로 추론하여 확인하는 과정은 시간과 비용이 큰 작업이다.

따라서 학습 과정에서 나타나는 지표를 토대로 모델의 정확도를 예측하는 것이 시간과 비용 절약에 도움이 된다.

step이 진행되면서 loss율을 확인하는 것을 모델의 러닝커브라고 이야기하는데, 현재 학습한 모델의 로그에 학습 과정에 대한 지표를 기록하며, 그것을 pyplot을 이용한 그래프로 표현하고 있다.

## In device

학습한 모델을 저장하는 파일 구조와 트레이닝 로그 및 학습 곡선 그래프를 저장하고 있다.

![](./assets/media/image9.png)

json 설정에 따른 모델 학습을 반복적으로 수행하여 이를 각각 폴더에 저장하고 학습 로그와 곡선을 학습 모델별로 저장하는 코드를 구현하였다.

![](./assets/media/image6.png)

학습 로그는 하이퍼파라미터(Transformers.TrainingArgument) 값과 학습 과정에서의 메트릭이 기록되어 있다.

![](./assets/media/image4.png)

학습 곡선은 학습한 결과를 그래프로 표현하는 것이다.

step이 진행됨에 따라 모델의 손실율을 나타내는 그래프이다.

![](./assets/media/image3.png)

## 학습 곡선 리스트

다음은 H100 장비에서 수행한 모델의 하이퍼파라미터에 따른 학습 곡선 중 몇 개를 발췌하였다.

다음은 대표적인 underfitting 그래프이다. 약 300step부터 validation loss가 떨어지지 않는다.

![](./assets/media/image2.png)

TODO) 그래프 자체는 좋아보이나 로스율이 1.0이라 어떤 의미가 있는지 리서치 필요

![](./assets/media/image1.png)

TODO) 그래프는 좋으나 스텝이 작아서 리서치 필요

![](./assets/media/image5.png)

## 다음 학습 데이터 자동 생성

모델 학습을 마치면 별도의 프로세스로 Freshdesk의 학습되지 않은 데이터를 100개로 잘라 분할하여 추론한 결과를 SFT Trainer 포맷에 맞게 json파일로 기록한다.

학습 곡선과 함께 데이터를 눈으로 확인하여 잘 만들어진 모델인지 확인하여 다음 학습 시 좋은 모델의 하이퍼 파라미터를 사용하도록 한다.

> *(이미지 보안상 제거됨 — 원본에는 추론 결과 JSON 샘플 스크린샷이 있었음)*

## 신규 학습 모델 추가

데이터셋을 확인하고 오류를 수정한, 가공 처리를 마친 데이터셋이 된 경우에는 데이터셋 폴더에 다음과 같은 형식으로 저장한다.

해당 부분은 현재 별도로 개발된 코드가 없으며 수기로 작성중이다.

> *(이미지 보안상 제거됨 — 원본에는 데이터셋 폴더 구조/파일 포맷 스크린샷이 있었음)*

## Appendix

본 코드는 AWS CodeCommit의 ***tibanna-ai-h100-codes*** 레포지토리에 commit되어 있는 상태

#### source code) learning curve

```python
from transformers import TrainerCallback, TrainerState, TrainerControl
import matplotlib.pyplot as plt

class LearningCurveCallback(TrainerCallback):
    def __init__(self, trainer):
        super().__init__()
        self.trainer = trainer
        self.train_loss = []
        self.valid_loss = []
        self.test_loss = []
        self.train_steps = []
        self.valid_steps = []
        self.test_steps = []

    def on_step_end(self, args, state: TrainerState, control: TrainerControl, **kwargs):
        try:
            # log_history가 비어 있지 않은지 확인
            if state.log_history:
                logs = state.log_history[-1]
                if 'loss' in logs:
                    self.train_loss.append(logs['loss'])
                    self.train_steps.append(state.global_step)

                # Evaluate the model periodically
                if state.global_step % args.eval_steps == 0:
                    metrics = self.trainer.evaluate()
                    self.valid_loss.append(metrics['eval_loss'])
                    self.valid_steps.append(state.global_step)
        except Exception as e:
            print(f"#ERROR \t LogCallback.on_step_end() \t Exception: {e}")
            raise

    def add_test_results(self, test_results, global_step):
        self.test_loss.append(test_results['eval_loss'])
        self.test_steps.append(global_step)

    def plot_learning_curves(self, output_dir):
        plt.figure(figsize=(10, 6))
        # plt.plot(self.train_steps, self.train_loss, label='Training Loss')
        # plt.plot(self.valid_steps, self.valid_loss, label='Validation Loss')
        # plt.plot(self.test_steps, self.test_loss, label='Test Loss')
        if self.train_steps and self.train_loss:
            plt.plot(self.train_steps, self.train_loss, label='Training Loss')
        if self.valid_steps and self.valid_loss:
            plt.plot(self.valid_steps, self.valid_loss, label='Validation Loss')
        if self.test_steps and self.test_loss:
            plt.plot(self.test_steps, self.test_loss, 'rx', label='Test Loss', markersize=10)
        plt.xlabel('Steps')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.title('Learning Curve')
        plt.savefig(f'{output_dir}/learning_curves.png')
```

#### source code) train with pyplot

```python
def train(self, *,
          model: Any,
          tokenizer: Any,
          target_path: str,
          train_data: Any,
          valid_data: Any = None,
          test_data: Any = None,
          ):
    training_args = TrainingArguments(**self.train_opt.params)
    self.sft_opt.update_params(new_params={
        'model': model,
        'tokenizer': tokenizer,
        'args': training_args,
        'train_dataset': train_data,
        'eval_dataset': valid_data,
    })
    trainer = SFTTrainer(
        **self.sft_opt.params
    )
    learning_curve_callback = LearningCurveCallback(trainer)
    trainer.add_callback(learning_curve_callback)
    trainer.train()
    if test_data is not None:
        test_results = trainer.evaluate(eval_dataset=test_data.set_format(type='torch'))
        learning_curve_callback.add_test_results(test_results, trainer.state.global_step)
        print(f"Test results: {test_results}")
    # Plot learning curves
    learning_curve_callback.plot_learning_curves(target_path)
    trainer_state_path = f"{target_path}/trainerinfo.log"
    with open(trainer_state_path, "w") as f:
        json.dump(trainer.state.__dict__, f, indent=4)
    print(f"Trainer state saved to {trainer_state_path}")
```

---

## 본문 수정 내역

**보안상 제거된 이미지**

다음 스크린샷은 내부 데이터/식별자 노출 우려로 제거했습니다. 본문 해당 위치에는 `*(이미지 보안상 제거됨 — ...)*` 표시만 남겼으며 주변 서술은 원본 그대로 보존합니다.

- `image7` — "다음 학습 데이터 자동 생성" 섹션, 추론 결과 JSON 샘플
- `image8` — "신규 학습 모델 추가" 섹션, 데이터셋 폴더 구조/파일 포맷
