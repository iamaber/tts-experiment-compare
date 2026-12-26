import asyncio
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import aiohttp
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from ttsbench import asr, benchmark, core, registry, server
from ttsbench.engines import nemo as nemo_engine
from ttsbench.engines.edge import Edge


class CoreAndRegistryContractTests(unittest.TestCase):
    def test_to_audio_clips_and_flattens(self) -> None:
        audio = core.to_audio(np.array([[2.0, -2.0, 0.5]]), 16000)
        self.assertEqual(audio.samples.dtype, np.float32)
        self.assertEqual(audio.samples.ndim, 1)
        np.testing.assert_allclose(audio.samples, [1.0, -1.0, 0.5])
        self.assertAlmostEqual(audio.duration, 3 / 16000)

        scalar = core.to_audio(np.array([[0.25]]), 16000)
        self.assertEqual(scalar.samples.shape, (1,))
        self.assertAlmostEqual(scalar.duration, 1 / 16000)

    def test_registry_voices_and_download_contract(self) -> None:
        self.assertEqual(
            set(registry.MODELS),
            {"piper", "kokoro", "mms", "nemo-fastpitch", "nemo-vits", "edge"},
        )
        for spec in registry.MODELS.values():
            self.assertTrue(spec.voices)
            first = spec.voices[0]
            self.assertEqual(spec.voice(first.id), first)
            with self.assertRaises(KeyError):
                spec.voice("nonexistent-voice-id")
            if spec.online:
                spec.download()

    def test_hf_snapshot_falls_back_when_required_files_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            partial = Path(tmp) / "partial"
            partial.mkdir()
            (partial / "config.json").write_text("{}")
            complete = Path(tmp) / "complete"
            complete.mkdir()
            (complete / "config.json").write_text("{}")
            (complete / "model.safetensors").write_bytes(b"ok")

            calls = []

            def fake_snapshot(repo_id: str, local_files_only: bool = False) -> str:
                calls.append(local_files_only)
                return str(partial if local_files_only else complete)

            with mock.patch("huggingface_hub.snapshot_download", side_effect=fake_snapshot):
                resolved = core.hf_snapshot(
                    "facebook/mms-tts-eng",
                    required_files=("config.json", "model.safetensors"),
                )
            self.assertEqual(resolved, complete)
            self.assertEqual(calls, [True, False])

    def test_download_file_atomic_and_cleans_up_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "weights.bin"

            def fail_retrieve(url: str, filename: Path) -> None:
                Path(filename).write_bytes(b"partial")
                raise OSError("network failed")

            with mock.patch("urllib.request.urlretrieve", side_effect=fail_retrieve):
                with self.assertRaises(OSError):
                    core.download_file("https://example.invalid/weights.bin", target)
            self.assertEqual(list(Path(tmp).iterdir()), [])

            def ok_retrieve(url: str, filename: Path) -> None:
                Path(filename).write_bytes(b"complete")

            with mock.patch("urllib.request.urlretrieve", side_effect=ok_retrieve):
                path = core.download_file("https://example.invalid/weights.bin", target)
            self.assertEqual(path, target)
            self.assertEqual(target.read_bytes(), b"complete")

    def test_extract_nemo_invalidates_on_change_and_cleans_stale_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "sample.nemo"
            models_dir = root / "models"

            def write_tar(payload: bytes) -> None:
                with tarfile.open(archive, "w") as tar:
                    info = tarfile.TarInfo("model_config.yaml")
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))

            with mock.patch.object(core, "MODELS_DIR", models_dir):
                write_tar(b"v1: true\n")
                first = core.extract_nemo(archive)
                self.assertEqual((first / "model_config.yaml").read_bytes(), b"v1: true\n")

                write_tar(b"v2: longer-payload\n")
                second = core.extract_nemo(archive)
                self.assertNotEqual(first, second)
                self.assertFalse(first.exists())
                self.assertEqual(
                    (second / "model_config.yaml").read_bytes(), b"v2: longer-payload\n"
                )

    def test_fetch_vits_downloads_when_nemo_cache_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / "models"
            missing_cache = root / "no-nemo-cache"

            def fake_download(url: str, path: Path) -> Path:
                path.parent.mkdir(parents=True, exist_ok=True)
                with tarfile.open(path, "w") as tar:
                    data = b"sample_rate: 22050\n"
                    info = tarfile.TarInfo("model_config.yaml")
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                return path

            with (
                mock.patch.dict("os.environ", {"NEMO_CACHE_DIR": str(missing_cache)}),
                mock.patch.object(core, "MODELS_DIR", models_dir),
                mock.patch.object(nemo_engine, "MODELS_DIR", models_dir),
                mock.patch.object(nemo_engine, "download_file", side_effect=fake_download) as dl,
            ):
                archive = nemo_engine._fetch_vits()
                self.assertEqual(archive, models_dir / "nemo" / nemo_engine.VITS_FILE)
                dl.assert_called_once_with(nemo_engine.VITS_URL, archive)
                extracted = list((models_dir / "nemo").glob("vits_ljspeech_fp16_full-*"))
                self.assertEqual(len(extracted), 1)
                self.assertTrue((extracted[0] / "model_config.yaml").exists())


class _FakeWs:
    def __init__(self, messages: list[aiohttp.WSMessage], raise_on_iter: Exception | None = None) -> None:
        self._messages = list(messages)
        self._raise_on_iter = raise_on_iter
        self.closed = False

    async def send_str(self, data: str) -> None:
        pass

    async def close(self) -> None:
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self) -> aiohttp.WSMessage:
        if self._messages:
            return self._messages.pop(0)
        if self._raise_on_iter is not None:
            raise self._raise_on_iter
        raise StopAsyncIteration


class EdgeEngineTests(unittest.TestCase):
    def test_send_chunk_rejects_truncated_stream_without_turn_end(self) -> None:
        edge = Edge()
        self.addCleanup(edge.close)

        header = b"X-RequestId:1\r\nPath:audio\r\nContent-Type:audio/mpeg"
        payload = (len(header) + 2).to_bytes(2, "big") + header + b"\r\n" + b"partial-mp3"
        fake_ws = _FakeWs([aiohttp.WSMessage(aiohttp.WSMsgType.BINARY, payload, None)])
        edge._ws = fake_ws

        with mock.patch.object(edge, "_connect", new=mock.AsyncMock(return_value=fake_ws)):
            with self.assertRaises(ConnectionResetError):
                asyncio.run_coroutine_threadsafe(
                    edge._send_chunk(
                        mock.MagicMock(
                            voice="en-US-AriaNeural",
                            rate="+0%",
                            volume="+0%",
                            pitch="+0Hz",
                        ),
                        b"hello",
                    ),
                    edge._loop,
                ).result(timeout=5)

    def test_fetch_disconnects_on_timeout_so_next_request_reconnects(self) -> None:
        edge = Edge()
        self.addCleanup(edge.close)

        header = b"X-RequestId:1\r\nPath:audio\r\nContent-Type:audio/mpeg"
        audio_msg = aiohttp.WSMessage(
            aiohttp.WSMsgType.BINARY,
            (len(header) + 2).to_bytes(2, "big") + header + b"\r\n" + b"fresh-audio",
            None,
        )
        end_msg = aiohttp.WSMessage(
            aiohttp.WSMsgType.TEXT, "Path:turn.end\r\n\r\n", None
        )
        stalled_ws = _FakeWs([], raise_on_iter=TimeoutError("receive stalled"))
        fresh_ws = _FakeWs([audio_msg, end_msg])
        sockets = [stalled_ws, fresh_ws]

        async def fake_connect():
            if edge._ws is not None and not edge._ws.closed:
                return edge._ws
            edge._ws = sockets.pop(0)
            return edge._ws

        with mock.patch.object(edge, "_connect", side_effect=fake_connect):
            with self.assertRaises(TimeoutError):
                asyncio.run_coroutine_threadsafe(
                    edge._fetch("one", "en-US-AriaNeural", "+0%"), edge._loop
                ).result(timeout=5)
            self.assertTrue(stalled_ws.closed)
            self.assertIsNone(edge._ws)

            result = asyncio.run_coroutine_threadsafe(
                edge._fetch("two", "en-US-AriaNeural", "+0%"), edge._loop
            ).result(timeout=5)
            self.assertEqual(result, b"fresh-audio")
            self.assertIs(edge._ws, fresh_ws)

    def test_edge_retries_on_403_clock_skew(self) -> None:
        edge = Edge()
        self.addCleanup(edge.close)

        calls = []

        async def fake_403_then_ok(config, chunk: bytes) -> bytes:
            calls.append(len(calls))
            if len(calls) == 1:
                raise aiohttp.ClientResponseError(
                    request_info=mock.MagicMock(),
                    history=(),
                    status=403,
                    headers={},
                )
            return b"ok-bytes"

        with (
            mock.patch.object(edge, "_send_chunk", side_effect=fake_403_then_ok),
            mock.patch.object(edge, "_disconnect", new=mock.AsyncMock()),
            mock.patch("ttsbench.engines.edge.DRM.handle_client_response_error") as skew,
        ):
            result = asyncio.run_coroutine_threadsafe(
                edge._fetch("hello", "en-US-AriaNeural", "+0%"), edge._loop
            ).result(timeout=5)
            self.assertEqual(result, b"ok-bytes")
            skew.assert_called_once()


class AsrAndBenchmarkContractTests(unittest.TestCase):
    def test_normalize_and_error_rate(self) -> None:
        self.assertEqual(asr.normalize("Hello, World!"), "hello world")
        self.assertEqual(asr.error_rate("Hello, world!", "hello world", "en"), 0.0)
        self.assertEqual(asr.error_rate("প্রতিদিন", "প্রতি দিন", "bn"), 0.0)

    def test_summarize_and_markdown_schema(self) -> None:
        samples = [
            {
                "language": "en",
                "voice": "en_US-lessac-medium",
                "first_call_s": 0.5,
                "latencies": [0.1, 0.2],
                "audio_seconds": [2.0, 2.0],
                "peak_rss_mb": 120.0,
                "clips": [{"text": "hi", "path": "benchmarks/audio/piper/en/0.wav"}],
            },
            {
                "language": "en",
                "voice": "en_US-lessac-medium",
                "first_call_s": 0.7,
                "latencies": [0.15, 0.25],
                "audio_seconds": [2.0, 2.0],
                "peak_rss_mb": 140.0,
                "clips": [{"text": "hi", "path": "benchmarks/audio/piper/en/0.wav"}],
            },
        ]
        row = benchmark.summarize("piper", samples)
        self.assertEqual(row["metric"], "WER")
        self.assertEqual(row["rounds"], 2)
        self.assertEqual(row["runs"], 4)
        self.assertAlmostEqual(row["first_call_s"], 0.6)
        self.assertAlmostEqual(row["latency_min_s"], 0.1)
        self.assertAlmostEqual(row["latency_max_s"], 0.25)
        self.assertAlmostEqual(row["peak_rss_mb"], 140.0)
        table = benchmark.markdown([row, {"model": "kokoro", "error": "boom"}])
        self.assertIn("| Piper | English | en_US-lessac-medium |", table)
        self.assertIn("| Kokoro 82M | | | failed: boom |", table)

        empty = benchmark.summarize(
            "piper",
            [{**samples[0], "audio_seconds": [0.0, 0.0]}],
        )
        self.assertIsNone(empty["rtf"])
        self.assertIn("| n/a |", benchmark.markdown([empty]))

    def test_score_batches_clips_by_language(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "a.wav"
            p2 = root / "b.wav"
            sf.write(p1, np.zeros(1600, np.float32), 16000)
            sf.write(p2, np.zeros(1600, np.float32), 16000)
            rows = [
                {"model": "piper", "language": "en", "clips": [{"text": "hello", "path": "a.wav"}]},
                {"model": "kokoro", "language": "en", "clips": [{"text": "world", "path": "b.wav"}]},
            ]
            calls = []

            def fake_transcribe(clips, lang):
                calls.append((lang, len(clips)))
                return ["hello", "world"]

            with (
                mock.patch.object(benchmark, "REPO_ROOT", root),
                mock.patch("ttsbench.asr.transcribe", side_effect=fake_transcribe),
            ):
                benchmark.score(rows)
            self.assertEqual(calls, [("en", 2)])
            self.assertEqual(rows[0]["error_rate"], 0.0)
            self.assertEqual(rows[1]["error_rate"], 0.0)


class ServerContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(server.app)

    def test_index_and_metadata_endpoints(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 200)
        models = self.client.get("/api/models").json()
        self.assertEqual(len(models), len(registry.MODELS))
        for model in models:
            for key in ("id", "name", "languages", "voices", "available", "install_hint"):
                self.assertIn(key, model)
        languages = self.client.get("/api/languages").json()
        self.assertEqual(set(languages), {"en", "bn"})
        self.assertTrue(languages["en"]["sample"])
        system = self.client.get("/api/system").json()
        for key in ("cpu_percent", "ram_used_mb", "ram_total_mb", "process_rss_mb", "loaded_models"):
            self.assertIn(key, system)
        self.assertEqual(self.client.get("/api/benchmark").status_code, 200)

    def test_synthesize_validation_errors(self) -> None:
        r = self.client.post(
            "/api/synthesize",
            json={"model": "missing", "voice": "x", "text": "hello", "speed": 1.0},
        )
        self.assertEqual(r.status_code, 404)
        r = self.client.post(
            "/api/synthesize",
            json={"model": "piper", "voice": "bad", "text": "hello", "speed": 1.0},
        )
        self.assertEqual(r.status_code, 400)
        r = self.client.post(
            "/api/synthesize",
            json={"model": "piper", "voice": "en_US-lessac-medium", "text": "   ", "speed": 1.0},
        )
        self.assertEqual(r.status_code, 422)
        r = self.client.post(
            "/api/synthesize",
            json={"model": "piper", "voice": "en_US-lessac-medium", "text": "...", "speed": 1.0},
        )
        self.assertEqual(r.status_code, 400)

    def test_synthesize_piper_and_cold_flags(self) -> None:
        prev_engines = dict(server._engines)
        prev_warm = set(server._warm)
        self.addCleanup(
            lambda: (server._engines.clear(), server._engines.update(prev_engines))
        )
        self.addCleanup(lambda: (server._warm.clear(), server._warm.update(prev_warm)))
        server._engines.clear()
        server._warm.clear()
        r1 = self.client.post(
            "/api/synthesize",
            json={
                "model": "piper",
                "voice": "en_US-lessac-medium",
                "text": "Hello world.",
                "speed": 1.0,
            },
        )
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r1.headers["X-Cold"], "1")
        samples, sr = sf.read(io.BytesIO(r1.content), dtype="float32")
        self.assertGreater(len(samples), 0)
        self.assertEqual(sr, int(r1.headers["X-Sample-Rate"]))

        r2 = self.client.post(
            "/api/synthesize",
            json={
                "model": "piper",
                "voice": "en_US-lessac-medium",
                "text": "Hello again.",
                "speed": 1.2,
            },
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.headers["X-Cold"], "0")

        r3 = self.client.post(
            "/api/synthesize",
            json={
                "model": "piper",
                "voice": "bn_BD-google-medium",
                "text": "আমার সোনার বাংলা।",
                "speed": 1.0,
            },
        )
        self.assertEqual(r3.status_code, 200)
        self.assertEqual(r3.headers["X-Cold"], "1")


if __name__ == "__main__":
    unittest.main()
