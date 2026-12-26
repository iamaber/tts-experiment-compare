from functools import cached_property
from pathlib import Path

from ttsbench.core import (
    MODELS_DIR,
    Audio,
    Voice,
    download_file,
    onnx_session,
    to_audio,
)

RELEASE = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
)
FILES = ("kokoro-v1.0.onnx", "voices-v1.0.bin")
LANG_BY_PREFIX = {"a": "en-us", "b": "en-gb"}


def _fetch(name: str) -> Path:
    return download_file(f"{RELEASE}/{name}", MODELS_DIR / "kokoro" / name)


class Kokoro:
    @classmethod
    def download(cls, voices: tuple[Voice, ...]) -> None:
        for name in FILES:
            _fetch(name)

    @cached_property
    def model(self):
        from kokoro_onnx import Kokoro as KokoroOnnx

        return KokoroOnnx.from_session(
            onnx_session(_fetch(FILES[0]), max_threads=8), str(_fetch(FILES[1]))
        )

    def synthesize(self, text: str, voice: Voice, speed: float) -> Audio:
        samples, sample_rate = self.model.create(
            text, voice=voice.id, speed=speed, lang=LANG_BY_PREFIX[voice.id[0]]
        )
        return to_audio(samples, sample_rate)
