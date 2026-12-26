from contextlib import nullcontext
from functools import cache

from ttsbench.core import Audio, Voice, hf_snapshot, to_audio, torch_device


REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "vocab.json",
)


def _repo(voice_id: str) -> str:
    return f"facebook/mms-tts-{voice_id}"


class Mms:
    @classmethod
    def download(cls, voices: tuple[Voice, ...]) -> None:
        for voice in voices:
            hf_snapshot(_repo(voice.id), REQUIRED_FILES)

    @staticmethod
    @cache
    def _model(voice_id: str):
        from transformers import AutoTokenizer, VitsModel

        path = hf_snapshot(_repo(voice_id), REQUIRED_FILES)
        model = (
            VitsModel.from_pretrained(path, local_files_only=True)
            .to(torch_device())
            .eval()
        )
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return model, tokenizer

    def synthesize(self, text: str, voice: Voice, speed: float) -> Audio:
        import torch

        model, tokenizer = self._model(voice.id)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        model.speaking_rate = speed
        device_type = model.device.type
        precision = (
            torch.autocast(device_type=device_type, dtype=torch.float16)
            if device_type in ("cuda", "mps")
            else nullcontext()
        )
        with torch.inference_mode(), precision:
            waveform = model(**inputs).waveform[0]
        return to_audio(waveform.float().cpu().numpy(), model.config.sampling_rate)
