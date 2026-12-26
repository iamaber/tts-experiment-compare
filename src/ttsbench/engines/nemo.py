import os
from functools import cached_property
from pathlib import Path

from ttsbench.core import (
    MODELS_DIR,
    Audio,
    Voice,
    download_file,
    extract_nemo,
    hf_download,
    restore_nemo,
    to_audio,
    torch_device,
)

FASTPITCH = ("nvidia/tts_en_fastpitch", "tts_en_fastpitch.nemo")
HIFIGAN = ("nvidia/tts_hifigan", "tts_hifigan.nemo")
VITS_URL = (
    "https://api.ngc.nvidia.com/v2/models/nvidia/nemo/tts_en_lj_vits"
    "/versions/1.13.0/files/vits_ljspeech_fp16_full.nemo"
)
VITS_FILE = "vits_ljspeech_fp16_full.nemo"


def _fetch_hf(spec: tuple[str, str]) -> Path:
    archive = hf_download(*spec)
    extract_nemo(archive)
    return archive


def _fetch_vits() -> Path:
    local = MODELS_DIR / "nemo" / VITS_FILE
    if local.exists():
        archive = local
    else:
        nemo_cache = Path(
            os.environ.get("NEMO_CACHE_DIR", Path.home() / ".cache/torch/NeMo")
        )
        existing = (
            next(nemo_cache.rglob(VITS_FILE), None) if nemo_cache.exists() else None
        )
        archive = existing or download_file(VITS_URL, local)
    extract_nemo(archive)
    return archive


def _load(cls, archive: Path):
    model = restore_nemo(cls, archive, map_location=torch_device())
    return model.half() if model.device.type in ("cuda", "mps") else model


class FastPitchHifiGan:
    @classmethod
    def download(cls, voices: tuple[Voice, ...]) -> None:
        _fetch_hf(FASTPITCH)
        _fetch_hf(HIFIGAN)

    @cached_property
    def models(self):
        from nemo.collections.tts.models import FastPitchModel, HifiGanModel

        return _load(FastPitchModel, _fetch_hf(FASTPITCH)), _load(
            HifiGanModel, _fetch_hf(HIFIGAN)
        )

    def synthesize(self, text: str, voice: Voice, speed: float) -> Audio:
        import torch

        fastpitch, vocoder = self.models
        with torch.inference_mode():
            tokens = fastpitch.parse(text).to(fastpitch.device)
            spec = fastpitch.generate_spectrogram(tokens=tokens, pace=speed)
            audio = vocoder.convert_spectrogram_to_audio(spec=spec)
        return to_audio(audio.float().cpu().numpy(), fastpitch.cfg.sample_rate)


class Vits:
    @classmethod
    def download(cls, voices: tuple[Voice, ...]) -> None:
        _fetch_vits()

    @cached_property
    def model(self):
        from nemo.collections.tts.models import VitsModel

        return _load(VitsModel, _fetch_vits())

    def synthesize(self, text: str, voice: Voice, speed: float) -> Audio:
        import torch

        model = self.model
        with torch.inference_mode():
            tokens = model.parse(text).to(model.device)
            audio = model.convert_text_to_waveform(tokens=tokens)
        return to_audio(audio.float().cpu().numpy(), model.cfg.sample_rate)
