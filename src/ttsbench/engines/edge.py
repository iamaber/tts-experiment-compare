import asyncio
import atexit
import io
import ssl
import threading
import weakref
from xml.sax.saxutils import escape

import aiohttp
import certifi
import soundfile as sf
from edge_tts.communicate import (
    WSS_HEADERS,
    WSS_URL,
    connect_id,
    date_to_string,
    get_headers_and_data,
    mkssml,
    remove_incompatible_characters,
    split_text_by_byte_length,
    ssml_headers_plus_data,
)
from edge_tts.constants import SEC_MS_GEC_VERSION
from edge_tts.data_classes import TTSConfig
from edge_tts.drm import DRM
from edge_tts.exceptions import NoAudioReceived, UnexpectedResponse, WebSocketError

from ttsbench.core import Audio, Voice, to_audio

SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

SPEECH_CONFIG = (
    "Content-Type:application/json; charset=utf-8\r\n"
    "Path:speech.config\r\n\r\n"
    '{"context":{"synthesis":{"audio":{"metadataoptions":{'
    '"sentenceBoundaryEnabled":"true","wordBoundaryEnabled":"false"},'
    '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n'
)


def _close_weak(ref: weakref.ReferenceType["Edge"]) -> None:
    if (engine := ref()) is not None:
        engine.close()


class Edge:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._cleanup = lambda ref=weakref.ref(self): _close_weak(ref)
        atexit.register(self._cleanup)

    @classmethod
    def download(cls, voices: tuple[Voice, ...]) -> None:
        pass

    def close(self) -> None:
        atexit.unregister(self._cleanup)
        if self._loop.is_closed():
            return
        with self._lock:
            if self._loop.is_closed():
                return
            try:
                asyncio.run_coroutine_threadsafe(self._disconnect(), self._loop).result(
                    timeout=5
                )
            except Exception:
                pass
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout=2)
                if not self._thread.is_alive():
                    self._loop.close()

    async def _disconnect(self) -> None:
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _connect(self) -> aiohttp.ClientWebSocketResponse:
        if self._ws is not None and not self._ws.closed:
            return self._ws
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                trust_env=True,
                timeout=aiohttp.ClientTimeout(
                    total=None, connect=None, sock_connect=10, sock_read=60
                ),
            )
        url = (
            f"{WSS_URL}&ConnectionId={connect_id()}"
            f"&Sec-MS-GEC={DRM.generate_sec_ms_gec()}"
            f"&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}"
        )
        ws = await self._session.ws_connect(
            url,
            compress=15,
            headers=DRM.headers_with_muid(WSS_HEADERS),
            ssl=SSL_CONTEXT,
            timeout=aiohttp.ClientWSTimeout(ws_receive=60),
        )
        await ws.send_str(f"X-Timestamp:{date_to_string()}\r\n{SPEECH_CONFIG}")
        self._ws = ws
        return ws

    async def _send_chunk(self, config: TTSConfig, chunk: bytes) -> bytes:
        ws = await self._connect()
        await ws.send_str(
            ssml_headers_plus_data(
                connect_id(), date_to_string(), mkssml(config, chunk)
            )
        )
        audio = []
        turn_ended = False
        async for message in ws:
            if message.type == aiohttp.WSMsgType.TEXT:
                raw = message.data.encode("utf-8")
                header_end = raw.find(b"\r\n\r\n")
                if header_end == -1:
                    raise UnexpectedResponse("Text message missing header separator")
                params, _ = get_headers_and_data(raw, header_end)
                if params.get(b"Path") == b"turn.end":
                    turn_ended = True
                    break
            elif message.type == aiohttp.WSMsgType.BINARY:
                if len(message.data) < 2:
                    raise UnexpectedResponse("Binary message missing header length")
                header_length = int.from_bytes(message.data[:2], "big")
                if header_length > len(message.data):
                    raise UnexpectedResponse("Binary header length exceeds payload")
                params, data = get_headers_and_data(message.data, header_length)
                if params.get(b"Path") != b"audio":
                    raise UnexpectedResponse("Unexpected binary message path")
                content_type = params.get(b"Content-Type")
                if content_type not in (b"audio/mpeg", None):
                    raise UnexpectedResponse("Unexpected audio content type")
                if data:
                    audio.append(data)
            elif message.type == aiohttp.WSMsgType.ERROR:
                raise WebSocketError(message.data or "WebSocket error")
            else:
                raise ConnectionResetError(f"WebSocket closed: {message.type}")
        if not turn_ended:
            raise ConnectionResetError("WebSocket closed before turn.end")
        if not audio:
            raise NoAudioReceived("No audio was received.")
        return b"".join(audio)

    async def _fetch(self, text: str, voice: str, rate: str) -> bytes:
        config = TTSConfig(voice, rate, "+0%", "+0Hz", "SentenceBoundary")
        parts = list(
            split_text_by_byte_length(
                escape(remove_incompatible_characters(text)), 4096
            )
        )
        audio = []
        for part in parts:
            for attempt in range(2):
                try:
                    audio.append(await self._send_chunk(config, part))
                    break
                except aiohttp.ClientResponseError as error:
                    await self._disconnect()
                    if error.status == 403 and attempt == 0:
                        DRM.handle_client_response_error(error)
                        continue
                    raise
                except (aiohttp.ClientError, ConnectionResetError, WebSocketError):
                    await self._disconnect()
                    if attempt == 1:
                        raise
                except BaseException:
                    await self._disconnect()
                    raise
        return b"".join(audio)

    def synthesize(self, text: str, voice: Voice, speed: float) -> Audio:
        rate = f"{round((speed - 1) * 100):+d}%"
        with self._lock:
            future = asyncio.run_coroutine_threadsafe(
                self._fetch(text, voice.id, rate), self._loop
            )
            try:
                mp3 = future.result(timeout=70)
            except TimeoutError:
                future.cancel()
                try:
                    asyncio.run_coroutine_threadsafe(
                        self._disconnect(), self._loop
                    ).result(timeout=5)
                except Exception:
                    pass
                raise
        if not mp3:
            return to_audio([], 24000)
        samples, sample_rate = sf.read(io.BytesIO(mp3), dtype="float32")
        return to_audio(samples, sample_rate)
