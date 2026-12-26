# ttsbench

Compare and benchmark six English and Bangla text-to-speech engines from one web UI and one CLI.

[Quick start](#quick-start) · [Models](#models) · [Benchmarks](#benchmarks-apple-m5) · [CUDA GPU](#run-on-a-cuda-gpu) · [Development](#development)

## Quick start

Requires [uv](https://docs.astral.sh/uv/), Python 3.12, and 11 GB of free disk space for all weights and unpacked NeMo archives (2.1 GB environment on macOS, 2.3 GB TTS weights, 2.9 GB ASR models, 3.6 GB unpacked NeMo caches). `ttsbench` selects CUDA, then Apple Silicon MPS, then CPU. Set `TTSBENCH_DEVICE` to `cpu`, `mps`, or `cuda` to override.

```bash
uv sync --all-extras          # install all engines and ASR scoring
uv run ttsbench-download      # fetch weights and unpack NeMo archives
uv run ttsbench-serve         # start the web UI at http://127.0.0.1:8000
```

To install or download a subset, pass individual extras (`--extra piper`, `kokoro`, `mms`, `edge`, `nemo`, `asr`) or flags (`ttsbench-download --models piper kokoro --skip-asr`). Rerunning `ttsbench-download` skips cached files. Weights live in the Hugging Face cache and `models/` (or `TTSBENCH_MODELS`), and NeMo VITS reuses an existing archive from `NEMO_CACHE_DIR` if present.

The web UI has three tabs:

- **Try a model** synthesizes one clip and reports latency, audio duration, real-time factor, and sample rate.
- **Compare** runs the same text across every checked model in one table, overlapping cloud Edge calls with local synthesis.
- **Benchmark** renders the latest results from `benchmarks/results/results.json`.

## Models

| Model | Languages | Voices | Runtime | Speed | License |
|---|---|---|---|---|---|
| Piper | English, Bangla | Lessac, Amy, Alan, Google bn_BD | ONNX (CPU, CUDA) | Yes | MIT code, per-voice data |
| Kokoro 82M | English | 5 US and UK voices | ONNX (CPU, CUDA) | Yes | Apache-2.0 |
| MMS-TTS | English, Bangla | 1 per language | PyTorch (CPU, MPS, CUDA) | Yes | CC-BY-NC-4.0 |
| NeMo FastPitch + HiFi-GAN | English | LJSpeech | PyTorch (CPU, MPS, CUDA) | Yes | CC-BY-4.0 |
| NeMo VITS | English | LJSpeech | PyTorch (CPU, MPS, CUDA) | No | CC-BY-4.0 |
| Edge TTS | English, Bangla | 3 English, 3 Bangla | Microsoft cloud | Yes | Microsoft service terms |

> [!NOTE]
> MMS-TTS is non-commercial (`CC-BY-NC-4.0`). Edge TTS sends text to Microsoft over the internet. On macOS and ARM Linux, NeMo installs without its text normalizer, so write numbers as words for the NeMo models.

## Benchmarks (Apple M5)

Measured with `uv run ttsbench-bench --rounds 3` on an Apple M5 with 24 GB of RAM (15 warm syntheses per row across 3 interleaved rounds). PyTorch engines ran on MPS in fp16, ONNX engines ran on CPU, and Edge TTS reused one persistent WebSocket per round.

| Model | Language | First call | Median latency | RTF | ASR error |
|---|---|---:|---:|---:|---:|
| Piper | English | 0.24 s | 61 ms | 0.016 | 1.5% WER |
| Piper | Bangla | 0.15 s | 48 ms | 0.016 | 3.4% CER |
| Kokoro 82M | English | 1.50 s | 665 ms | 0.160 | 0.0% WER |
| MMS-TTS | English | 2.21 s | 64 ms | 0.013 | 5.9% WER |
| MMS-TTS | Bangla | 0.31 s | 57 ms | 0.014 | 6.0% CER |
| NeMo FastPitch + HiFi-GAN | English | 4.10 s | 79 ms | 0.016 | 0.0% WER |
| NeMo VITS | English | 4.35 s | 80 ms | 0.016 | 0.0% WER |
| Edge TTS | English | 1.07 s | 391 ms | 0.077 | 0.0% WER |
| Edge TTS | Bangla | 0.37 s | 344 ms | 0.107 | 0.5% CER |

RTF is warm synthesis time divided by audio length, so lower is faster (0.016 is 62x faster than real time). ASR error scores the final round with Parakeet TDT 0.6B v2 (English WER) and `hishab/titu_stt_bn_conformer_large` (Bangla CER).

See [docs/benchmarks.md](docs/benchmarks.md) for methodology, latency ranges, Peak RAM notes, baseline speedups, and NVIDIA L4 results, or view the full 9-column table in [benchmarks/results/results.md](benchmarks/results/results.md).

### Run the benchmark

```bash
uv run ttsbench-bench                                   # all installed models, 3 rounds
uv run ttsbench-bench --models piper mms --languages bn # subset of models and languages
uv run ttsbench-bench --rounds 5 --runs 2 --no-asr      # more rounds, skip ASR scoring
```

Results write to `benchmarks/results/results.json` and `benchmarks/results/results.md`, and final-round WAV clips write to `benchmarks/audio/`.

## Run on a CUDA GPU

[`docker/Dockerfile.gpu`](docker/Dockerfile.gpu) builds an x86_64 Linux image with CUDA 13.2 PyTorch wheels and `onnxruntime-gpu[cuda,cudnn]` so every local engine uses the GPU. Your host needs only a CUDA 13.2-compatible NVIDIA driver and the NVIDIA Container Toolkit.

### Modal

Log in once with `uvx modal setup`, then run [`modal_app.py`](modal_app.py):

```bash
uvx modal run modal_app.py --gpu L4
uvx modal run modal_app.py --gpu A10G --models mms,nemo-vits --rounds 1
```

Weights persist in the `ttsbench-cache` volume, and results save to `benchmarks/results/<gpu>/`.

### Docker

```bash
docker build -f docker/Dockerfile.gpu -t ttsbench-gpu .
docker run --rm --gpus all -v ttsbench-cache:/cache \
	-v "$PWD/benchmarks/results/gpu:/app/benchmarks/results" ttsbench-gpu
```

To serve the web UI instead of benchmarking, add `-p 8000:8000` and append `ttsbench-serve --host 0.0.0.0`.

## Development

### Tests

```bash
uv run python -m unittest discover -s tests -v
node tests/test_web_ui.mjs
```

### Add a model

1. Add an engine class under `src/ttsbench/engines/` with `download(cls, voices)` and `synthesize(self, text, voice, speed) -> Audio`. Load weights lazily so the server starts without waiting on model files.
2. Register a `ModelSpec` in [`src/ttsbench/registry.py`](src/ttsbench/registry.py). Set `weights_per_voice=True` if each voice loads its own checkpoint.
3. Add the dependencies as a new extra in [`pyproject.toml`](pyproject.toml) and include it in `all`.

The web UI, benchmark, and downloader read `MODELS` directly and pick up new engines automatically.

### Project layout

```text
src/ttsbench/
  core.py            types, device selection, local-first cache, ONNX and NeMo helpers
  registry.py        model catalog, voices, and extras
  engines/           edge.py, kokoro.py, mms.py, nemo.py, piper.py
  server.py          FastAPI app for ttsbench-serve
  web/               static HTML, CSS, and JS frontend
  benchmark.py       ttsbench-bench CLI and isolated worker runner
  asr.py             batched ASR scoring for WER and CER
  download.py        concurrent weight fetcher
tests/               Python contract tests and Node web UI tests
benchmarks/          texts.json and saved Apple M5 and NVIDIA L4 results
docs/benchmarks.md   benchmark methodology, speedup notes, and L4 caveats
docker/              Dockerfile.gpu for CUDA hosts
modal_app.py         Modal GPU benchmark runner
experiments/         archived standalone projects (each with its own pyproject.toml)
```

Earlier standalone experiments in [`experiments/`](experiments/) include [fastpitch-hifigan-finetune](experiments/fastpitch-hifigan-finetune/) (TitaNet speaker conditioning), [voice-swap-NeMo](experiments/voice-swap-NeMo/) (5-minute speaker fine-tuning), and [tts-test-kayutai](experiments/tts-test-kayutai/) (CUDA Kyutai TTS notebook).
