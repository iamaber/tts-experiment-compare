import json
from functools import cache
from pathlib import Path

import numpy as np

from ttsbench.core import Audio, Voice, hf_download, onnx_session, to_audio

REPO = "rhasspy/piper-voices"


def _fetch(voice_id: str) -> tuple[Path, Path]:
    lang_code, name, quality = voice_id.split("-")
    folder = f"{lang_code.split('_')[0]}/{lang_code}/{name}/{quality}"
    config_path = hf_download(REPO, f"{folder}/{voice_id}.onnx.json")
    model_path = hf_download(REPO, f"{folder}/{voice_id}.onnx")
    return model_path, config_path


class Piper:
    @classmethod
    def download(cls, voices: tuple[Voice, ...]) -> None:
        for voice in voices:
            _fetch(voice.id)

    @staticmethod
    @cache
    def _voice(voice_id: str):
        from piper import PiperVoice
        from piper.config import PiperConfig

        model_path, config_path = _fetch(voice_id)
        config = PiperConfig.from_dict(json.loads(config_path.read_text()))
        return PiperVoice(
            config=config, session=onnx_session(model_path, max_threads=6)
        )

    def synthesize(self, text: str, voice: Voice, speed: float) -> Audio:
        from piper import SynthesisConfig

        model = self._voice(voice.id)
        config = SynthesisConfig(length_scale=1.0 / speed)
        chunks = [chunk.audio_float_array for chunk in model.synthesize(text, config)]
        if not chunks:
            samples = np.empty(0, np.float32)
        elif len(chunks) == 1:
            samples = chunks[0]
        else:
            samples = np.concatenate(chunks)
        return to_audio(samples, model.config.sample_rate)
