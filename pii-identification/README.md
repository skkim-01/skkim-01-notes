# PII Identification

> 🇰🇷 **한국어 버전**: [README.ko.md](./README.ko.md)

> **Period**: 2024-04 ~ 2024-10 (pre-study 2024-04, main series 2024-05 ~ 2024-08, deep-dive notes continued through 2024-10)
>
> **TL;DR** — Three months (May~Aug 2024) of building a Korean-language PII detection system — **solo**, while learning ML/LLM from scratch. I had no hands-on experience in the stack going in, and no team to hand any phase off to, so I worked through each in order — GPU bring-up on a 4×H100 rig, a 1,102,385-row training corpus, DeepSpeed ZeRO-2 + LoRA fine-tuning of Llama-3-8B, cosine-similarity evaluation, and vLLM + FastAPI + Go-LB serving — and wrote down what I tried, what broke, and what I understood at each point. There is an end product (1.1 M rows, 10 checkpoints, a final merged model on a private HuggingFace repo, a running service), but this repo is really the learning trail, not a polished write-up. Public benchmark numbers are not published because the test set contains internal customer data. Things I got wrong and figured out later go in `Errata` per document — I don't silently edit the body.

## At a glance

| # | Phase | Artifact | What I worked through |
|---|---|---|---|
| 01 | GPU infra | 4×H100 training/inference rig | `Error 802: system not yet initialized` on first CUDA call. Didn't know Fabric Manager was a required service on NVLink; figured it out via forum archaeology + `systemctl` inspection. Recovered with `cuda-drivers-fabricmanager-535` + `systemctl enable --now` + DKMS-locked driver/kernel pairing |
| 02 | Dataset | 1,102,385-row corpus (1.1 M synthetic + 2,297 real) | How to generate 100k+ labeled rows without GPT-4 (EULA blocks it); landed on a template + slot-filling generator (5 families × randomized slot producers) mixed with hand-curated Freshdesk tickets. First pass taught me what "label format compatibility" actually means for decoder SFT |
| 03 | Training | 10 fine-tuned checkpoints | DeepSpeed ZeRO-2 fp16 + LoRA (r=16, α=32) on Llama-3-8B / Llama-3.1-8B, 128 effective batch over 4 GPUs. Lost 3 days of training to an OOM mid-epoch before building a pre-launch memory calculator — that single incident was the biggest "learn by failing" moment in the project |
| 04 | Evaluation | Cosine-similarity report | Built a 120-sample held-out evaluation using AWS Titan Text Embeddings (1,536-dim) + scikit-learn cosine. Ran into vLLM's `rope_scaling` incompatibility with Llama-3.1 the hard way — debugged by comparing degenerate outputs against the baseline |
| 05 | Serving | vLLM + FastAPI + Go LB stack | The Concurrency section of doc 05 only noted the problem; the answer took another iteration. Built a Go HTTP proxy LB fronting 6 vLLM backends with round-robin + least-conn, circuit breaker (3-fail → 30s open), 200-slot queue, active `/health` polling, graceful SIGTERM shutdown |

## Technical highlights

### Phase 01 — GPU infrastructure

[→ `01-ubuntu-22.04-h100-driver-settings/`](./01-ubuntu-22.04-h100-driver-settings/)

A fresh 4×H100 rig (Ubuntu 22.04.3 LTS, NVIDIA driver 535.161.08, CUDA 12.1) failed CUDA initialization with `Error 802: system not yet initialized` despite a clean `nvidia-smi`. The root cause was that **Fabric Manager was not running on the host at boot**: H100 NVLink topology refuses to bring up CUDA without `nvidia-fabricmanager.service`, and that dependency is not surfaced in the driver installer's success output — the failure is silent until the first CUDA call.

**Resolution path**:
- `apt install cuda-drivers-fabricmanager-535` + `systemctl enable --now nvidia-fabricmanager` (the `enable` step was initially missed, causing recurrence after reboot; logged in Errata).
- DKMS locked driver/kernel pairing to survive `apt upgrade` cycles.
- `nvidia-smi -pm 1` for persistence mode; confirmed NVLink topology with `nvidia-smi topo -m`.

**What I took away**: after Error 802, I got in the habit of checking each service's state after a fresh install — carried over into the rest of the project. More generally, "install succeeded" and "the thing actually works" aren't the same thing; `apt install` can deliver a systemd unit without enabling it, and `nvidia-smi` succeeding doesn't mean CUDA will initialize.

### Phase 02 — Dataset collection

[→ `02-dataset-collection/`](./02-dataset-collection/)

Training data target: **110만 건 이상** of Korean sentences containing PII to mask, in `(source_text, target_text-with-[MASK])` pairs for decoder SFT.

**Constraints that shaped the approach**:
- GPT-4 EULA prohibits using its output to train competing models → bulk-generating with GPT was off the table.
- Encoder NER (BIO-tagged spans, 5,272 rows separately curated) doesn't translate cleanly to decoder SFT format. Didn't block me, but it meant I couldn't reuse that corpus directly — something I'd catch earlier next time.
- At 100k+ rows, the real bottleneck isn't compute or format — it's how many rows one person can actually eyeball. Bulk synthesis without review just moves bad data downstream.

**Solution — [`gen.py`](./02-dataset-collection/code/gen.py) template + slot filling**:
- 5 template families (single-name, double-name, name+phone, name+AWS resource, name+email) × randomized slot producers:
  - Korean names via `korean_name_generator`
  - Phone numbers: 18 area-code prefixes × 5 separator styles × 10% country-code prefix probability → realistic format entropy
  - Emails: 5–20-char random local-part + realistic domain pool
  - AWS resource names: ~100 real service names (domain-specific to the customer-support ticket context)
- Output format: `{"source_text": ..., "target_text": "<PII replaced by [MASK]>"}` jsonl per line.

**Why template + real-data mixing rather than pure synthesis**: templates give you label consistency at scale (the MASK position is fixed by construction) but the model can learn the 10–20 sentence skeletons instead of the PII shape. Mixing in 2,297 hand-curated Freshdesk tickets pulled the training distribution back toward real customer-support prose. During validation the overfit-to-skeleton pattern was clearly weaker with the mix than without.

**GPT-4 hallucination observation**: spot-checked ~1,000 GPT-4 samples; a non-trivial chunk had subtly ungrammatical or off-context Korean. You can't trust it as bulk training data without per-row review — which at scale just sends you back to the template path anyway.

**Chinchilla and the "still too few" feeling**: reading Hoffmann et al. afterward made my gut reaction ("even a few million samples isn't enough") make sense. Their compute-optimal number is a pre-training result, but the shape of the argument is general — if the base model never saw your domain, no volume of SFT data will close that gap. What I really needed was a better base, not more task data.

### Phase 03 — Model training

[→ `03-model-training/`](./03-model-training/)

**Configuration**: `per_device_batch=8 × grad_accum=4 × world_size=4 = 128` effective batch, LoRA `r=16, α=32, dropout=0.1` across `q, k, v, o, gate_proj, up_proj, down_proj`, `AdamW β=(0.9, 0.95), weight_decay=0.1, lr=1e-5, linear scheduler, warmup_steps=0`. 1~4 epochs depending on run. Checkpoints every epoch, last-3 retention.

**Launch**: [`train.sft.py`](./03-model-training/code/train.sft.py) invoked via

```bash
WANDB_DISABLED=true \
    PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512 \
    deepspeed --include=localhost:4,5,6,7 --master_port 29502 train.sft.py
```

**Merge driver**: [`save_peft_lora.py`](./03-model-training/code/save_peft_lora.py) iterated over 10 `(adapter_path, target_path)` pairs to flatten LoRA adapters back into full weights for downstream serving.

**Issues captured in-body as retrospectives**:
- `total_batch_size` mis-tuning caused OOM mid-epoch — 3 days of training lost without a checkpoint. Afterwards I built a pre-launch memory calculator that estimates VRAM usage from the full step chain, so OOM gets caught before `trainer.train()` starts. This single incident shaped more of my later training setup than any successful run did.
- `learning_rate` mis-tuning → premature plateau visible in TensorBoard. Kept the bad curves alongside the normal ones so the pattern is recognizable next time.

**Post-hoc observations** (added to appendix, the 2024-08 body stays as written):
- `target_modules=['q', 'k', 'v', 'o', ...]` works on Llama-3 only because PEFT does substring matching to `q_proj`, `k_proj`, etc. On another architecture with different module names this could misfire quietly. I didn't know that going in — fine for Llama-3, but I'd use full names next time.
- **fp16 vs bf16 on Hopper**: I used fp16 throughout with `loss_scale`/`hysteresis` for stability. Learned later that bf16 has a wider exponent range and is generally the default on H100, and would start from bf16 if I ran this again. Not a bug — something I didn't know at the time.

### Phase 04 — Model evaluation

[→ `04-model-evaluation/`](./04-model-evaluation/)

**Method**: 100 Freshdesk tickets + 20 English samples (none seen during training) served as the held-out set. Each candidate model generated a masked output; AWS Titan Text Embeddings (1,536-dim) vectorized both the model output and the ground-truth masked reference; scikit-learn cosine similarity quantified distance.

**Selection rule**: only checkpoints with the `sft` postfix entered final evaluation; `llama-3-8b` base (untuned) was kept as an explicit baseline row so that absolute similarity numbers are read correctly.

**What I ran into**:
- **vLLM × Llama-3.1 `rope_scaling` incompatibility**: vLLM wasn't propagating the Llama-3.1 `rope_scaling` config at the time, so outputs came out garbled ("문장이 제멋대로 생성"). Debugged by comparing against the baseline. Pulled Llama-3.1 variants from the final eval until upstream vLLM caught up.
- **Cosine scores vs eyeballing**: the similarity ranking and a side-by-side human read sometimes disagreed. Kept both instead of trusting the metric alone.
- **Why keep the untuned `llama-3-8b` row**: without it in the result table, the absolute numbers look "good" no matter what. It's the anchor that lets you read the rest.

### Phase 05 — Service deployment

[→ `05-service-deployment/`](./05-service-deployment/)

**Stack**:
- **Inference engine**: vLLM wrapped in `VLLMInferencer(model_path, sampling_params)`.
- **API layer**: FastAPI ([`inf.py`](./05-service-deployment/code/inf.py)) exposing `/ping`, `/info`, `/invocations`, `/models/set`, `/playgrounds`.
- **Concurrency layer**: a Go HTTP proxy load balancer ([`multi_inference/main.go`](./05-service-deployment/code/multi_inference/main.go)) fronting N independent vLLM backends (6 by default), with:
  - Round-robin + least-connection backend selection
  - Circuit breaker: 3 consecutive failures → `CircuitOpenUntil = now + 30s`
  - 200-slot request queue with backpressure (503 on full)
  - Up to 2 retries on other backends per request
  - Active `/health` polling every 5s
  - Graceful shutdown on SIGINT/SIGTERM with 30s timeout
  - `/lb/stats` endpoint for observability (request counters, queue depth, per-backend circuit state)

**Why a proxy LB instead of an in-process queue**: queuing inside a single vLLM engine would hide the throughput ceiling but wouldn't raise it. An LB in front of N independent engines scales horizontally without touching model code, and the circuit breaker means one bad GPU doesn't take the whole service down.

**Open items** captured in Errata:
- `apiKey` header is declared but never validated on `/invocations` and `/models/set` (auth block is commented out). Fine for an internal-network deployment, but would need to be re-enabled before any external exposure.
- `/models/set` swaps the global `vllm` instance non-atomically; a concurrent `/invocations` can see `vllm = None`. Operator-initiated op in practice, but still a production hardening item.

## Series structure

Three tiers. **Main (01–05)** follows the project timeline. **Appendix** is two focused deep-dives that fed into the main work. **Notes (01–10)** are shorter technical write-ups I kept alongside the main series.

### Pre-study

- **00** — [GPT-2 test](./00-gpt-2-test/) — hands-on warm-up with GPT-2 / TF 1.15 before the main series kicked off (2024-04). Records the actual starting point of the learning curve.

### Main

- **01** — [Ubuntu 22.04.3 LTS H100 Driver Settings](./01-ubuntu-22.04-h100-driver-settings/)
- **02** — [개인 정보 데이터셋 수집](./02-dataset-collection/)
- **03** — [개인 정보 식별 모델 학습](./03-model-training/)
- **04** — [개인 정보 식별 모델 평가](./04-model-evaluation/)
- **05** — [개인 정보 식별 서비스 제공](./05-service-deployment/)

### Appendix

- **Appendix 01** — [llama3 모델 코드 분석](./appendix-01-llama3-code-analysis/) — reading notes on Meta's Llama-3 reference implementation, grounding the fine-tuning work.
- **Appendix 02** — [LiMA: Effective fine tuning with small datasets](./appendix-02-lima-small-datasets/) — proposed divergence from unsloth-based SFT toward full fine-tuning with pseudo-labeling / BIO, based on LiMA paper hyperparameters.

### Notes

- [Note 01 — 한국어 민감 정보 필터 기초 모델 제작](./note-01-korean-pii-filter-base-model/) — foundational mBERT-based NER experiment that predates the main series; includes the full fine-tuning jupyter notebook ([`kr_pii_finetune_full.ipynb`](./note-01-korean-pii-filter-base-model/code/kr_pii_finetune_full.ipynb)).
- [Note 02 — Hyper-Parameters](./note-02-hyper-parameters/) — reference table for `TrainingArguments` fields that the main series relies on.
- [Note 03 — Inference + FastAPI](./note-03-inference-fastapi/) — inference-class design note; screenshots of the live filter output were removed from the public version when it turned out the model masks PII but leaves organization-level identifiers (company, customer, internal project IDs) intact — a limitation itself worth recording.
- [Note 04 — Training metric](./note-04-training-metric/) — `TrainerCallback` + pyplot pattern for learning curves; underfitting case study.
- [Note 05 — vLLM serving test](./note-05-vllm-serving-test/) — benchmark and RoPE-scaling regression notes.
- [Note 06 — termination: learning params](./note-06-termination-learning-params/) — hyperparameter early-termination conditions.
- [Note 07 — Transformers: Multiple GPU and parallelism](./note-07-transformers-multi-gpu-parallelism/) — survey of DP / TP / PP / ZeRO / DDP tradeoffs that informed the ZeRO-2 choice in phase 03.
- [Note 08 — DeepSpeed](./note-08-deepspeed/) — deeper dive on the DeepSpeed side of the training stack.
- [Note 09 — Model Quantization](./note-09-model-quantization/) — AWQ / GPTQ exploration note.
- [Note 10 — Vector DB Comparison](./note-10-vector-db-comparison/) — Milvus / Qdrant / Chroma / Weaviate scratchpad from the retrieval-side research track.
- [Note 11 — PEFT / SFTTrainer / TrainResult](./note-11-peft-sfttrainer-trainresult/) — annotated reference of HuggingFace PEFT, `SFTTrainer`, and `TrainResult` parameter docs copied alongside the training stack. Mostly English source quotations.

## What three months taught me

- **A little real data beats a lot of synthetic.** My default was "scale up the generator" for better coverage. Adding ~2.3 K hand-curated Freshdesk rows did more for output quality than another 100 K of template rows ever did. Going on instinct I would have over-invested in synthesis and not noticed until much later.
- **Pick one label format early.** Committing to decoder SFT with `[MASK]` substitution made the 5,272-row encoder NER corpus effectively unusable without conversion work. I didn't see it coming at dataset time — it showed up at training. If I ran this project again I'd settle the label format before writing any generator code.
- **PII detection is not the same problem as confidentiality redaction.** The model handles person-level PII (name, phone, email, address), but it was never trained on organization-level identifiers (company names, customer names, internal GCP project IDs), so those pass straight through. I only saw this while reviewing screenshots for this public write-up — worth flagging *before* the model output goes anywhere external. Documented in Note 03.
- **Keep post-hoc corrections out of the original body.** H100 fp16-vs-bf16, LoRA `target_modules` substring matching, DDP-vs-ZeRO confusion — all of these I understood properly months after writing the original notes. Putting the corrections in appendices or Errata (not silently editing the body) keeps the "what I knew at the time" visible, which is the whole point of this repo.
- **Chinchilla changed how I think about SFT data.** I started out assuming more task data would straightforwardly give me a better model. Reading Hoffmann et al. and watching my own curves shifted that: compute-optimal is a pre-training number, but the argument generalizes — a base model that never saw your domain won't be rescued by more SFT tokens. The answer is a better base, not more data.

## Language

Body documents are mostly Korean field notes kept as originally written (see the repository's [language policy](../README.md#language-policy)). This README and the per-document summary blocks are English so the material is scannable via GitHub search and readable by non-Korean reviewers.
