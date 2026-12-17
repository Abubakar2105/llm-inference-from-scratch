# llm-inference-from-scratch

Learning LLM inference engineering by building an inference engine from scratch, step by step, following [Nikhil Mourya's build plan](https://x.com/GonnabeNikhil/status/2132083480960118906). Each step gets its own notebook and benchmark numbers.

## Setup

- Model: `Qwen/Qwen2.5-0.5B-Instruct`
- GPU: Kaggle Tesla T4 (14.56 GB)
- PyTorch 2.11.0, Transformers 5.20.2

## Progress

| # | Step | Notebook | Status |
|---|------|----------|--------|
| 1 | Inference path: prefill, decode, manual generation loop | [01_baseline_inference_loop.ipynb](01_baseline_inference_loop.ipynb) | done |
| 2 | Naive streaming server | | |
| 3 | Batching | | |
| 4 | KV caching | [02_kv_cache_speedup.ipynb](02_kv_cache_speedup.ipynb) | done |
| 5 | Scheduler | | |
| 6 | Paged KV and prefix caching | | |
| 7 | GPU path (CUDA graphs, FlashAttention) | | |
| 8 | Speculative decoding | | |
| 9 | Observability | | |
| 10 | Real traffic | | |
| 11 | Distributed serving | | |
| 12 | Reading vLLM, SGLang and TensorRT-LLM | | |

## Contents

| File | What it is |
|------|------------|
| [01_baseline_inference_loop.ipynb](01_baseline_inference_loop.ipynb) | Baseline prefill and decode loop with a hand-written greedy generation loop and timing of TTFT, TPOT and throughput |
| [02_kv_cache_speedup.ipynb](02_kv_cache_speedup.ipynb) | KV cache benchmark comparing generation with and without the cache at 50, 100 and 200 tokens, plus cache memory measurement |
| [diagrams/kv_cache.png](diagrams/kv_cache.png) | Diagram of how the KV cache stores and reuses keys and values |

## Running the notebooks

The notebooks were run on a Kaggle Tesla T4. To run them yourself:

1. Open the notebook in Kaggle (or Jupyter with a CUDA GPU) and turn on a GPU accelerator.
2. Install the dependencies if they are missing: `pip install torch transformers huggingface_hub datasets`.
3. Run the cells from top to bottom. The model `Qwen/Qwen2.5-0.5B-Instruct` is downloaded from Hugging Face on first run.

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

## Step 4: KV cache

Stores the K and V of every token during prefill and reuses them on each decode step, so each step only feeds the 1 new token instead of rerunning the full sequence. Benchmarked on the 532-token prompt at 50, 100 and 200 generated tokens, fp16 on the T4, median of 5 runs.

![KV cache: prefill stores K, V of every prompt token, and each decode step appends the newest token's K, V](diagrams/kv_cache.png)

| Tokens generated | Without cache tok/s (TPOT ms) | With KV cache tok/s (TPOT ms) | Speedup |
|------------------|-------------------------------|-------------------------------|---------|
| 50 | 16.37 (60.95) | 33.70 (29.08) | 2.06x |
| 100 | 15.07 (66.24) | 33.55 (29.42) | 2.23x |
| 200 | 12.52 (79.80) | 33.86 (29.24) | 2.70x |

### Findings

- **Flat TPOT with the cache:** with the KV cache, TPOT stays flat at about 29 ms across all three lengths. Without it, TPOT climbs from 61 to 80 ms as the sequence grows.
- **Prefill unchanged:** prefill / TTFT is about the same either way, around 52–64 ms, since prefill runs the whole prompt once in both cases.
- **Cache size:** 6.81 / 7.39 / 8.57 MiB at 50 / 100 / 200 generated tokens, which is 12,288 bytes per cached position.
