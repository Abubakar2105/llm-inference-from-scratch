# llm-inference-from-scratch

Learning LLM inference engineering by building an inference engine from scratch, step by step, following [Nikhil Mourya's build plan](https://x.com/GonnabeNikhil/status/2132083480960118906). Each step gets its own notebook and benchmark numbers.

## Setup

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- GPU: Kaggle Tesla T4 (14.56 GB)
- PyTorch 2.11.0, Transformers 5.20.2

## Progress

| # | Step | Notebook | Status |
|---|------|----------|--------|
| 1 | Inference path: prefill, decode, manual generation loop | [01_baseline_inference_loop.ipynb](01_baseline_inference_loop.ipynb) | in progress |
| 2 | Naive streaming server | | |
| 3 | Batching | | |
| 4 | KV caching | | |
| 5 | Scheduler | | |
| 6 | Paged KV and prefix caching | | |
| 7 | GPU path (CUDA graphs, FlashAttention) | | |
| 8 | Speculative decoding | | |
| 9 | Observability | | |
| 10 | Real traffic | | |
| 11 | Distributed serving | | |
| 12 | Reading vLLM, SGLang and TensorRT-LLM | | |

## Step 1: baseline inference loop

A hand-written prefill and decode loop with greedy decoding, no `model.generate()`. Each decode step reruns the full sequence. Prompt is 64 tokens, 11 tokens generated, 5 warmup runs, median of 5 timed runs.

| Metric | Result |
|--------|--------|
| Prefill / TTFT | 31.3 ms |
| TPOT | 30.9 ms |
| Throughput | 32.2 tokens/sec |
| Total | 341.8 ms |

### Findings

- **fp16 vs bf16 on T4:** the model loaded in bf16 by default. Switching to fp16 raised throughput by about 79%, because the T4 has no native bf16 support and fp16 runs on its tensor cores.
- **Warmup matters:** the first cold run had a 2003 ms prefill against 31 ms after warmup, which is one-time CUDA startup cost.
- **TPOT ≈ prefill:** since every decode step reprocesses the whole sequence, each new token costs about as much as a full prefill. Fixing that is the next step.
