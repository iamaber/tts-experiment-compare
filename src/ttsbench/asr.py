import unicodedata
from collections.abc import Callable
from functools import cache

import numpy as np

from ttsbench.core import (
    METRIC,
    Audio,
    Language,
    Metric,
    extract_nemo,
    hf_download,
    restore_nemo,
    torch_device,
)

ASR_MODELS: dict[Language, tuple[str, str]] = {
    "en": ("nvidia/parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v2.nemo"),
    "bn": ("hishab/titu_stt_bn_conformer_large", "titu_stt_bn_conformer_large.nemo"),
}
ASR_RATE = 16_000


def download_asr(language: Language) -> None:
    archive = hf_download(*ASR_MODELS[language])
    extract_nemo(archive)


def _wer(reference: str, hypothesis: str) -> float:
    import jiwer

    return jiwer.wer(reference, hypothesis)


def cer_ignoring_spaces(reference: str, hypothesis: str) -> float:
    import jiwer

    return jiwer.cer(reference.replace(" ", ""), hypothesis.replace(" ", ""))


SCORERS: dict[Metric, Callable[[str, str], float]] = {
    "WER": _wer,
    "CER": cer_ignoring_spaces,
}


def normalize(text: str) -> str:
    kept = (" " if unicodedata.category(c).startswith("P") else c for c in text.lower())
    return " ".join("".join(kept).split())


def error_rate(reference: str, hypothesis: str, language: Language) -> float:
    return SCORERS[METRIC[language]](normalize(reference), normalize(hypothesis))


@cache
def load_asr(language: Language):
    from nemo.collections.asr.models import ASRModel

    archive = hf_download(*ASR_MODELS[language])
    model = restore_nemo(ASRModel, archive, map_location=torch_device())
    decoding = getattr(model.cfg, "decoding", None)
    if (
        decoding is not None
        and getattr(decoding, "strategy", None) == "greedy"
        and hasattr(model, "change_decoding_strategy")
    ):
        decoding.strategy = "greedy_batch"
        model.change_decoding_strategy(decoding)
    return model


def transcribe(clips: list[Audio], language: Language) -> list[str]:
    if not clips:
        return []
    from scipy.signal import resample_poly

    arrays = [
        clip.samples.astype(np.float32, copy=False)
        if clip.sample_rate == ASR_RATE
        else resample_poly(clip.samples, ASR_RATE, clip.sample_rate).astype(np.float32)
        for clip in clips
    ]
    model = load_asr(language)
    batch_size = 16 if model.device.type in ("cuda", "mps") else 8
    outputs = model.transcribe(arrays, batch_size=batch_size, verbose=False)
    return [getattr(output, "text", output) for output in outputs]
