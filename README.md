# tiny-serve

A minimal LLM inference engine, built from scratch to understand the serving
layer rather than the API above it. Each week adds one real optimisation and
measures what it bought.

## Why

I have shipped production AI systems on hosted APIs and on managed model
serving, but never owned a GPU inference stack end to end. This is me closing
that gap in public, with numbers.

## Setup

Python 3.10 or later.
Runs on CUDA, Apple Silicon (MPS) or CPU, selected automatically. MPS is
supported through week 3. Quantization from week 4 requires CUDA.

    git clone https://github.com/<you>/tiny-serve.git
    cd tiny-serve

    python3 -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate

    pip install --upgrade pip
    pip install -r requirements.txt

To leave the environment later: `deactivate`

## Running it

    python engine.py

Defaults to `Qwen/Qwen2.5-0.5B-Instruct`, up to 128 new tokens, and greedy
decoding. The engine picks CUDA first, then MPS on supported Macs, then CPU.
It uses fp16 on either GPU backend and fp32 on CPU. CUDA and MPS each
synchronize before and after the timed generation pass.

## Reproducing the benchmark

The results below are from an Apple M4 Pro. To run the same baseline on a
Colab T4, select a T4 GPU runtime and run these notebook cells:

    !git clone https://github.com/<you>/tiny-serve.git
    %cd tiny-serve
    !pip install -q -r requirements.txt
    !python engine.py

## Benchmark method

- Run one warmup pass with up to 8 new tokens before timing.
- `torch.cuda.synchronize()` or `torch.mps.synchronize()` before and after
  timing, because GPU calls are asynchronous and timing without it measures
  queueing rather than execution.
- Use greedy decoding with a fixed prompt and a batch size of 1.
- Divide the actual number of new tokens by elapsed generation time, which
  includes prompt processing and decoding.

## Results

| Week | Change | Device | dtype | Batch | Tokens/sec | Notes |
|------|--------|--------|-------|------:|-----------:|-------|
| 1 | `model.generate`, HF built-in KV cache | CPU | fp32 | 1 | 38.7 | baseline |
| 1 | same code | MPS (Apple Silicon) | fp16 | 1 | 121.9 | 3.15x |

Qwen2.5-0.5B, 128 new tokens requested, 100 generated with an EOS stop.

| Week | Change | Device | Prompt | TTFT (ms) | TPOT (ms) | Decode tok/s |
|------|--------|--------|-------:|----------:|----------:|-------------:|
| 1 | TTFT/TPOT split | MPS fp16 | 12 tok | 20.7 | 6.44 | 155 |
| 1 | TTFT/TPOT split | MPS fp16 | 1004 tok | 213.7 | 8.03 | 124 |

### Prefill vs decode

Separating the two shows the asymmetry clearly. An 84x longer prompt made
TTFT 10x worse but TPOT only 25% worse.

Prefill works out to ~0.19 ms per prompt token (~5,200 tokens/sec).
Decode runs at 6.44 ms per token (~155 tokens/sec).
Prefill handles tokens roughly 33x faster than decode.

Open question: the KV cache at 1004 tokens is only ~1% of the bytes read
per decode step, so the 25% TPOT increase is larger than the cache size
explains. To investigate in a later week.

### Where the 3.15x came from

At batch 1, approximate the weight traffic per decode step as one pass over
the model's 0.494B parameters, at 4 bytes each in fp32 and 2 bytes in fp16.
Multiplying by the observed token rate gives an estimate of weight traffic
per second.

    CPU  fp32: 1.98 GB/token x 38.7  tok/s ≈  76 GB/s
    MPS  fp16: 0.99 GB/token x 121.9 tok/s ≈ 121 GB/s

FP16 halves the weight bytes per step. The MPS run also has about 1.6x the
estimated weight throughput. Since the benchmark changes device and precision
together, separate runs would be needed to isolate their contributions.

Apple rates the M4 Pro at 273 GB/s of unified memory bandwidth. The MPS
estimate is about 44% of that peak. The timed run includes prompt processing,
and the calculation estimates weight traffic from model size. Determining
whether batch-1 decode is bandwidth limited would require profiling.
[Apple M4 Pro technical specifications](https://support.apple.com/en-us/121553)

Batching is the next experiment. Each decode step can reuse the same weights
across multiple sequences, reducing weight traffic per generated token.

## Roadmap

Each week adds one change and measures it. Expected effects are stated
before the work, so results can be checked against a prediction rather
than explained afterwards.

| Week | Change | What it should buy |
|------|--------|--------------------|
| 1 | Baseline, `model.generate` | the denominator |
| 2 | Own decode loop with explicit KV cache | close to nothing on speed. Buys control of the loop, without which batching and scheduling are not possible |
| 3 | Continuous batching | the large one. Aggregate throughput scales with batch size, since one weight read serves every sequence in the batch |
| 4 | Quantization | fewer bytes per step, so gains where bandwidth binds and little where it does not |
| 5 | Prefix caching | large when prompts share a prefix, nothing when they do not |
| 6 | Speculative decoding | single-stream latency, dependent on draft acceptance rate |
| 7 | Full sweep across model sizes and batch sizes | |
| 8 | Writeup | |

Every throughput figure states its batch size. Aggregate throughput at
batch N and single-stream latency are different claims and are not
interchangeable.
