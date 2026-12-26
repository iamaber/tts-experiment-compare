# ttsbench

`ttsbench` runs six text-to-speech engines behind one web UI and one benchmark script. It supports English and Bangla. Older standalone projects live in [`experiments/`](experiments/).

## Supported models

Each engine loads weights on first use and exposes one or more voices.

| Model | Languages | Voices | Backend | Speed control | License |
|---|---|---|---|---|---|
| Piper | English, Bangla | Lessac, Amy, Alan, Google bn_BD | ONNX on CPU or CUDA | yes | MIT code, per-voice data licenses |
| Kokoro 82M | English | 5 US and UK voices | ONNX on CPU or CUDA | yes | Apache-2.0 |
| MMS-TTS | English, Bangla | one per language | PyTorch on CPU, MPS, or CUDA | yes | CC-BY-NC-4.0 |
| NeMo FastPitch + HiFi-GAN | English | LJSpeech | PyTorch on CPU, MPS, or CUDA | yes | CC-BY-4.0 |
| NeMo VITS | English | LJSpeech | PyTorch on CPU, MPS, or CUDA | no | CC-BY-4.0 |
| Edge TTS | English, Bangla | 3 English, 3 Bangla | Microsoft cloud | yes | Microsoft service terms |

Review these constraints before you pick a model:

- MMS-TTS permits non-commercial use only.
- Edge TTS sends input text to Microsoft and needs an internet connection.
- On macOS and ARM Linux, NeMo installs without its text normalizer, so write numbers as words for the NeMo models.

## Install and run the web UI

You need [uv](https://docs.astral.sh/uv/) and 11 GB of free disk space. The macOS environment uses 2.1 GB, the TTS weights use 2.3 GB, the two ASR models use 2.9 GB, and the unpacked NeMo archives under `models/nemo/` use 3.6 GB.

`ttsbench` selects CUDA first, Apple Silicon MPS second, and CPU otherwise. Set `TTSBENCH_DEVICE` to `cpu`, `mps`, or `cuda` to override that choice.

1. Install all six engines and the ASR accuracy check.

   ```bash
   uv sync --all-extras
   ```

   To install a subset, pass individual extras instead: `--extra piper`, `--extra kokoro`, `--extra mms`, `--extra edge`, `--extra nemo`, and `--extra asr`.

2. Download model weights and unpack NeMo archives ahead of time.

   ```bash
   uv run ttsbench-download
   ```

   Rerunning this command skips cached files. Pass `--models piper kokoro` to fetch a subset, or pass `--skip-asr` to skip the ASR models. Weights go to the Hugging Face cache and `models/`, or the directory in `TTSBENCH_MODELS`. NeMo VITS reuses an existing archive from `NEMO_CACHE_DIR` if one is present.

3. Start the web server and open `http://127.0.0.1:8000`.

   ```bash
   uv run ttsbench-serve
   ```

The web UI has three tabs:

- **Try a model** synthesizes one clip and shows latency, audio length, real-time factor, and sample rate.
- **Compare** runs the same text through every model you select and lists the audio clips and timings in one table.
- **Benchmark** displays the saved results from `benchmarks/results/results.json`.

## Run the benchmark

Run the benchmark across every installed model:

```bash
uv run ttsbench-bench
```

The command writes `results.json` and `results.md` to [`benchmarks/results/`](benchmarks/results/), and it writes the final round's WAV clips to `benchmarks/audio/`.

Use these flags to narrow or tune a run:

- `--models kokoro piper` benchmarks only the named models.
- `--languages bn` benchmarks only Bangla.
- `--rounds 5` runs five fresh subprocesses per model, alternating models each round.
- `--runs 2` synthesizes each sentence twice per round.
- `--no-asr` skips ASR transcription and error scoring.

### Apple M5 results

This table comes from one 3-round `uv run ttsbench-bench` run on an Apple M5 with 24 GB of RAM. PyTorch models ran on MPS in half precision, ONNX models ran on CPU, and Edge TTS reused one persistent WebSocket per round. Peak RAM reports CPU `ru_maxrss` and excludes MPS GPU buffers. Read [benchmark methodology and results](docs/benchmarks.md) for how these numbers are measured, optimization comparisons against the CPU baseline, and NVIDIA L4 results.

| Model | Language | Voice | First call (s) | Median latency (s) | Latency range (s) | RTF | Peak RAM (MB) | ASR error |
|---|---|---|---|---|---|---|---|---|
| Piper | English | en_US-lessac-medium | 0.24 | 0.061 | 0.056 to 0.083 | 0.016 | 492 | 1.5% WER |
| Piper | Bangla | bn_BD-google-medium | 0.15 | 0.048 | 0.043 to 0.059 | 0.016 | 492 | 3.4% CER |
| Kokoro 82M | English | af_heart | 1.50 | 0.665 | 0.592 to 0.808 | 0.160 | 717 | 0.0% WER |
| MMS-TTS | English | eng | 2.21 | 0.064 | 0.054 to 0.075 | 0.013 | 669 | 5.9% WER |
| MMS-TTS | Bangla | ben | 0.31 | 0.057 | 0.050 to 0.069 | 0.014 | 669 | 6.0% CER |
| NeMo FastPitch + HiFi-GAN | English | ljspeech | 4.10 | 0.079 | 0.054 to 0.086 | 0.016 | 1765 | 0.0% WER |
| NeMo VITS | English | ljspeech | 4.35 | 0.080 | 0.072 to 0.097 | 0.016 | 1649 | 0.0% WER |
| Edge TTS | English | en-US-AriaNeural | 1.07 | 0.391 | 0.315 to 0.508 | 0.077 | 59 | 0.0% WER |
| Edge TTS | Bangla | bn-BD-NabanitaNeural | 0.37 | 0.344 | 0.310 to 0.479 | 0.107 | 59 | 0.5% CER |

## Run on a CUDA GPU

[`docker/Dockerfile.gpu`](docker/Dockerfile.gpu) builds an x86_64 Linux image with every engine. Its PyTorch wheels include the CUDA 13.2 runtime, and the image replaces `onnxruntime` with `onnxruntime-gpu[cuda,cudnn]` so Piper and Kokoro use CUDA. Your host needs only an NVIDIA driver compatible with CUDA 13.2 and the NVIDIA Container Toolkit. Set `TTSBENCH_DEVICE=cpu` to force CPU execution.

### Run on Modal

Log in once with `uvx modal setup`, then run [`modal_app.py`](modal_app.py):

```bash
uvx modal run modal_app.py --gpu L4
```

[`modal_app.py`](modal_app.py) builds the GPU image, verifies CUDA access in PyTorch and ONNX Runtime, caches models in the `ttsbench-cache` volume, and saves results to `benchmarks/results/<gpu>/`. Pass `--gpu A10G` or `--gpu H100` to change GPUs, or pass `--models mms,nemo-vits --rounds 1` to narrow the run.

### Run with Docker

Build the image and run the benchmark container:

```bash
docker build -f docker/Dockerfile.gpu -t ttsbench-gpu .
docker run --rm --gpus all -v ttsbench-cache:/cache -v "$PWD/benchmarks/results/gpu:/app/benchmarks/results" ttsbench-gpu
```

To serve the web UI instead of running the benchmark, add `-p 8000:8000` and append `ttsbench-serve --host 0.0.0.0` to the `docker run` command.

## Run tests

Run the Python contract suite and the web UI tests after code changes:

```bash
uv run python -m unittest discover -s tests -v
node tests/test_web_ui.mjs
```

## Add a model

1. Create an engine class in `src/ttsbench/engines/` with a `download(cls, voices)` classmethod and a `synthesize(self, text, voice, speed)` method that returns `ttsbench.core.Audio`. Load weights lazily so the server starts without waiting on model files.
2. Add a `ModelSpec` entry to `MODELS` in [`src/ttsbench/registry.py`](src/ttsbench/registry.py) with the voices, required imports, and `pyproject.toml` extra. Set `weights_per_voice=True` if each voice loads a separate checkpoint.
3. Add the package dependencies as a new extra in [`pyproject.toml`](pyproject.toml) and include that extra in `all`.

The web UI, benchmark, and download CLI read `MODELS` directly, so they pick up the new engine automatically.

## Repository layout

These modules make up `ttsbench`:

- `src/ttsbench/core.py` defines core types, device selection, local-first downloads, and ONNX and NeMo helpers.
- `src/ttsbench/registry.py` lists every model, its voices, and its `pyproject.toml` extra.
- `src/ttsbench/engines/` holds one module per engine (`edge.py`, `kokoro.py`, `mms.py`, `nemo.py`, and `piper.py`).
- `src/ttsbench/server.py` and `src/ttsbench/web/` implement the FastAPI server and frontend behind `ttsbench-serve`.
- `src/ttsbench/benchmark.py`, `src/ttsbench/asr.py`, and `src/ttsbench/download.py` implement `ttsbench-bench` and `ttsbench-download`.
- `tests/` holds Python contract tests (`test_ttsbench.py`) and web UI unit tests (`test_web_ui.mjs`).
- `benchmarks/` holds `texts.json` and the saved Apple M5 and NVIDIA L4 results.
- `docker/Dockerfile.gpu` and `modal_app.py` build and run the CUDA container.
- `docs/benchmarks.md` documents the benchmark methodology and result analysis.

List the exact files in these directories with `find src tests docs docker benchmarks modal_app.py pyproject.toml README.md -maxdepth 3 -not -path '*/__pycache__*' -not -path 'benchmarks/audio*' | sort`.

## Archived experiments

Three earlier standalone projects live in [`experiments/`](experiments/). Each directory has its own `pyproject.toml` and README:

- [`experiments/fastpitch-hifigan-finetune`](experiments/fastpitch-hifigan-finetune/) tests voice cloning with a multi-speaker FastPitch model and TitaNet speaker embeddings.
- [`experiments/voice-swap-NeMo`](experiments/voice-swap-NeMo/) fine-tunes FastPitch and HiFi-GAN on five minutes of a target speaker and includes an ASR-to-TTS notebook.
- [`experiments/tts-test-kayutai`](experiments/tts-test-kayutai/) runs a Kyutai TTS notebook with voice conditioning on CUDA.
