import hashlib
import importlib.util
import json
import os
import shutil
import tarfile
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

Language = Literal["en", "bn"]
Metric = Literal["WER", "CER"]
LANGUAGE_NAMES: dict[Language, str] = {"en": "English", "bn": "Bangla"}
METRIC: dict[Language, Metric] = {"en": "WER", "bn": "CER"}

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.environ.get("TTSBENCH_MODELS", REPO_ROOT / "models")).resolve()
TEXTS_PATH = REPO_ROOT / "benchmarks" / "texts.json"
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
ASR_REQUIRES = ("jiwer", "nemo")

_NEMO_RESTORE_LOCK = threading.Lock()


@dataclass(frozen=True)
class Voice:
    id: str
    name: str
    language: Language


@dataclass(frozen=True)
class Audio:
    samples: np.ndarray
    sample_rate: int

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate


class Engine(Protocol):
    @classmethod
    def download(cls, voices: tuple[Voice, ...]) -> None: ...

    def synthesize(self, text: str, voice: Voice, speed: float) -> Audio: ...


@cache
def load_texts() -> dict[Language, list[str]]:
    return json.loads(TEXTS_PATH.read_text())


def to_audio(samples, sample_rate: int) -> Audio:
    array = np.asarray(samples, dtype=np.float32).reshape(-1)
    return Audio(np.clip(array, -1.0, 1.0), sample_rate)


def installed(*modules: str) -> bool:
    return all(importlib.util.find_spec(module) for module in modules)


def download_file(url: str, path: Path) -> Path:
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def hf_download(repo_id: str, filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo_id, filename, local_files_only=True))
    except FileNotFoundError:
        return Path(hf_hub_download(repo_id, filename))


def hf_snapshot(repo_id: str, required_files: tuple[str, ...] = ()) -> Path:
    from huggingface_hub import snapshot_download

    try:
        path = Path(snapshot_download(repo_id, local_files_only=True))
    except FileNotFoundError:
        return Path(snapshot_download(repo_id))
    if all((path / name).exists() for name in required_files):
        return path
    return Path(snapshot_download(repo_id))


def extract_nemo(archive: Path) -> Path:
    resolved = archive.resolve()
    stat = resolved.stat()
    key = f"{resolved}:{stat.st_size}:{stat.st_mtime_ns}"
    digest = hashlib.sha256(key.encode()).hexdigest()[:12]
    target = MODELS_DIR / "nemo" / f"{archive.stem}-{digest}"
    if (target / "model_config.yaml").exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{archive.stem}-"))
    try:
        with tarfile.open(resolved, "r:*") as tar:
            tar.extractall(tmp, filter="data")
        try:
            tmp.rename(target)
        except OSError:
            if not (target / "model_config.yaml").exists():
                raise
            shutil.rmtree(tmp, ignore_errors=True)
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    for sibling in target.parent.glob(f"{archive.stem}-*"):
        if sibling != target and sibling.is_dir():
            shutil.rmtree(sibling, ignore_errors=True)
    return target


def restore_nemo(cls, archive: Path, map_location: str):
    from nemo.core.connectors.save_restore_connector import SaveRestoreConnector

    connector = SaveRestoreConnector()
    connector.model_extracted_dir = str(extract_nemo(archive))
    # NeMo's restore_from calls os.chdir() into the model directory.
    with _NEMO_RESTORE_LOCK:
        return cls.restore_from(
            str(archive), map_location=map_location, save_restore_connector=connector
        ).eval()


def torch_device() -> str:
    import torch

    if requested := os.environ.get("TTSBENCH_DEVICE"):
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@cache
def onnx_providers() -> list[str | tuple[str, dict[str, str]]]:
    import onnxruntime

    if os.environ.get("TTSBENCH_DEVICE") == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
        return ["CPUExecutionProvider"]
    onnxruntime.preload_dlls()
    return [
        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
        "CPUExecutionProvider",
    ]


def onnx_session(model_path: str | Path, max_threads: int = 8):
    import onnxruntime

    providers = onnx_providers()
    options = onnxruntime.SessionOptions()
    if providers[0] == "CPUExecutionProvider":
        options.intra_op_num_threads = min(os.cpu_count() or 4, max_threads)
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return onnxruntime.InferenceSession(
        str(model_path), sess_options=options, providers=providers
    )
