# Benchmark methodology and results

This document explains how `ttsbench-bench` measures speed, memory, and intelligibility, and it summarizes the Apple M5 and NVIDIA L4 runs.

## Metrics

For each installed model and language, `ttsbench-bench` synthesizes the sentences in [`benchmarks/texts.json`](../benchmarks/texts.json). It records five measurements per model and language:

- **First call** measures constructing the engine, loading weights, and synthesizing the first sentence. It is the median across rounds.
- **Median latency** measures warm synthesis time per sentence after the first call, with the min-to-max range beside it.
- **Real-time factor (RTF)** equals total warm synthesis time divided by total generated audio length. An RTF of 0.016 means synthesis runs 62 times faster than real time.
- **Peak RAM** records the subprocess maximum resident set size (`ru_maxrss`). On Apple Silicon MPS and CUDA, `ru_maxrss` counts CPU memory only and excludes GPU allocations, so it is not directly comparable between CPU and GPU engines.
- **ASR error** transcribes the final round's clips with an ASR model and scores word error rate (WER) for English or character error rate (CER) for Bangla.

Each round runs every model in a fresh subprocess, alternating models across rounds. Subprocess isolation prevents shared memory or cached weights between engines. Alternating rounds spreads thermal throttling and background load across every model equally.

## ASR scoring design

English clips go to [NVIDIA Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2). Bangla clips go to [hishab/titu_stt_bn_conformer_large](https://huggingface.co/hishab/titu_stt_bn_conformer_large), which holds the lowest public-model WER on FLEURS Bengali in the [Bengali ASR benchmark](https://github.com/ehzawad/bengali-asr-benchmark).

An earlier version used Whisper large-v3 turbo. Whisper scored 17% CER on Edge TTS Bangla against 1% for the Conformer, which masked real differences between Bangla TTS engines.

The Conformer's training set includes OpenSLR 37, the dataset behind Piper's Bangla voice. That overlap may lower Piper's Bangla CER relative to other engines.

`ttsbench` batches all clips for a language into one ASR `transcribe` call on the active device. Bangla CER ignores spaces so split words such as "প্রতি দিন" do not count as speech errors.

## Apple M5 notes

The saved table in [`benchmarks/results/results.md`](../benchmarks/results/results.md) (shown in [`README.md`](../README.md)) reports medians from 15 warm syntheses per row across 3 interleaved rounds on an Apple M5 with 24 GB of RAM.

Key takeaways from that run:

- Piper, MMS-TTS, NeMo FastPitch + HiFi-GAN, and NeMo VITS all run between 48 ms and 80 ms per sentence, or more than 60 times faster than real time.
- Piper starts in 0.15 to 0.24 s and runs on CPU without MPS or CUDA.
- Kokoro 82M, NeMo FastPitch + HiFi-GAN, NeMo VITS, and Edge TTS reached 0.0% English WER on these five sentences. Piper reached 1.5% WER on this run (one word on sentence 1: "The" heard as "A").
- For Bangla, Edge TTS reached 0.5% CER, Piper reached 3.4% CER, and MMS-TTS reached 6.0% CER. Piper clipped "দয়া" to "দ" at the start of sentence 5 (10.8% CER on that clip). Other Bangla mismatches include spelling variants such as "ভালোবাসি" versus "ভালবাসি" and "ঠান্ডা" versus "ঠাণ্ডা". Inspect the transcripts in [`benchmarks/results/results.json`](../benchmarks/results/results.json).
- Piper, MMS-TTS, and NeMo VITS inject sampling noise during synthesis, so their ASR error varies from run to run.
- ASR error measures intelligibility, not naturalness. Listen to close models in the web UI before choosing one.

### Changes since the initial M5 CPU baseline

The initial M5 baseline ran PyTorch engines on CPU in fp32, used default ONNX Runtime thread spinning, contacted Hugging Face on every load, unpacked `.nemo` archives on every load, opened a new WebSocket per Edge request, and scored ASR clips one at a time on CPU. Six changes produced the current results:

- PyTorch TTS engines now run on MPS in half precision (`torch.autocast` fp16 for MMS-TTS so its spline duration predictor stays in fp32, and `.half()` for NeMo). Combined with local-first loading, median latency dropped from 0.399 s to 0.064 s for MMS-TTS English (6.2x faster), from 0.300 s to 0.057 s for MMS-TTS Bangla (5.3x faster), from 0.495 s to 0.079 s for NeMo FastPitch + HiFi-GAN (6.3x faster), and from 0.508 s to 0.080 s for NeMo VITS (6.4x faster).
- Local-first Hugging Face cache lookups eliminate Hub metadata checks when weights are cached. In isolated probes, Piper's weight lookup dropped from 0.831 s to 0.0003 s, and MMS `from_pretrained` dropped from 2.38 s to 0.068 s.
- Disabling ONNX Runtime intra-op spinning and capping CPU threads lowered Kokoro median latency from 0.845 s to 0.665 s and Piper from 0.066 s to 0.061 s in the 3-round runs.
- Reusing one persistent WebSocket per `Edge` instance cut Edge TTS warm latency from 1.128 s to 0.391 s in English (2.9x faster) and from 1.132 s to 0.344 s in Bangla (3.3x faster).
- Pre-extracting `.nemo` archives and avoiding `torch` or `nemo` imports in `ttsbench-download` cut cached download reruns from 13.5 s to 0.13 s.
- Batching ASR clips per language on MPS cut isolated Parakeet scoring (30 clips) from 12.21 s to 1.21 s and Conformer scoring (15 clips) from 2.58 s to 0.32 s with identical transcripts.

## NVIDIA L4 results

The saved GPU run in [`benchmarks/results/l4/results.md`](../benchmarks/results/l4/results.md) ran `uvx modal run modal_app.py --gpu L4` with PyTorch 2.15 on CUDA 13.2, 8 vCPUs, and 3 rounds. That run predates the `onnxruntime-gpu`, fp16, persistent Edge WebSocket, and pre-extracted `.nemo` changes.

| Model | Language | First call (s) | Median latency (s) | RTF |
|---|---|---:|---:|---:|
| Piper (CPU) | English | 1.33 | 0.115 | 0.029 |
| Piper (CPU) | Bangla | 0.82 | 0.088 | 0.030 |
| Kokoro 82M (CPU) | English | 2.55 | 1.033 | 0.250 |
| MMS-TTS | English | 11.31 | 0.060 | 0.023 |
| MMS-TTS | Bangla | 1.08 | 0.057 | 0.014 |
| NeMo FastPitch + HiFi-GAN | English | 61.38 | 0.082 | 0.018 |
| NeMo VITS | English | 56.71 | 0.107 | 0.029 |
| Edge TTS (cloud) | English | 0.78 | 0.390 | 0.082 |
| Edge TTS (cloud) | Bangla | 0.35 | 0.374 | 0.109 |

### L4 caveats

- Piper and Kokoro ran on CPU in this saved run. [`docker/Dockerfile.gpu`](../docker/Dockerfile.gpu) now installs `onnxruntime-gpu[cuda,cudnn]`, and the updated code has not yet been benchmarked on CUDA.
- An earlier L4 run on a different Modal host produced 0.044 s for MMS-TTS English and 0.050 s for NeMo FastPitch, a spread of up to 60% between hosts.
- NeMo first calls took 57 to 61 s in this run before `.nemo` pre-extraction existed. Reading and unpacking `.nemo` archives from the Modal volume and initializing CUDA are unprofiled candidate causes.

## Linux CPU container check

An earlier `uv sync`, `ttsbench-download`, and `ttsbench-bench` run also completed in a Linux aarch64 Docker container with 5 CPUs and 8 GB of RAM, with zero failures. Local engines ran 1.1 to 2.2 times slower than on the Apple M5 CPU baseline, with Piper at RTF 0.028 and Kokoro at RTF 0.229.
