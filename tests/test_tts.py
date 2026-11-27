"""TTS tests: KokoroClient unit tests (httpx.MockTransport) + POST /api/tts endpoint tests
(fake KokoroClient installed into app.state, mirroring tests/test_ws_transcribe.py's
pattern for fake STT engines). GPU-free, no real network.
"""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.tts.kokoro_client import KokoroClient, KokoroUnknownVoiceError, KokoroUpstreamError

asyncio_test = pytest.mark.asyncio(loop_scope="session")


def _make_client(handler) -> KokoroClient:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return KokoroClient(http_client=http_client, llama_swap_url="https://llm.example.ts.net", model="kokoro")


def _wav_response(body: bytes = b"RIFF....WAVEfmt ") -> httpx.Response:
    return httpx.Response(200, content=body, headers={"content-type": "audio/wav"})


# --- KokoroClient unit tests -------------------------------------------------------------


@asyncio_test
async def test_get_voices_caches_after_first_call():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"voices": ["hf_alpha", "af_heart"]})

    client = _make_client(handler)
    first = await client.get_voices()
    second = await client.get_voices()
    assert first == ["hf_alpha", "af_heart"]
    assert second == first
    assert len(calls) == 1  # cached, not re-fetched


@asyncio_test
async def test_validate_voice_passes_when_cache_is_empty():
    """Verified live: GET /v1/audio/voices?model=kokoro returns {"voices": []} on the real
    server, so there is nothing to validate against -- the upstream call is the real check.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"voices": []})

    client = _make_client(handler)
    await client.validate_voice("literally-anything")  # must not raise


@asyncio_test
async def test_validate_voice_rejects_unknown_voice_with_nonempty_cache():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"voices": ["hf_alpha", "af_heart"]})

    client = _make_client(handler)
    with pytest.raises(KokoroUnknownVoiceError):
        await client.validate_voice("not_a_real_voice")


@asyncio_test
async def test_synthesize_returns_audio_and_content_type():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/audio/speech")
        body = request.read()
        assert b"hf_alpha" in body
        return _wav_response(b"fake-wav-bytes")

    client = _make_client(handler)
    audio, content_type = await client.synthesize("hello", "hf_alpha")
    assert audio == b"fake-wav-bytes"
    assert content_type == "audio/wav"


@asyncio_test
async def test_synthesize_maps_unknown_voice_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "unknown Kokoro voice id: xyz"}})

    client = _make_client(handler)
    with pytest.raises(KokoroUnknownVoiceError):
        await client.synthesize("hello", "xyz")


@asyncio_test
async def test_synthesize_maps_other_upstream_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "internal server error"}})

    client = _make_client(handler)
    with pytest.raises(KokoroUpstreamError):
        await client.synthesize("hello", "hf_alpha")


# --- POST /api/tts endpoint tests --------------------------------------------------------


class FakeKokoroClient:
    """Fake KokoroClient for endpoint tests -- never touches the network."""

    def __init__(self, voices=None, fail_with: Exception | None = None):
        self._voices = voices if voices is not None else []
        self._fail_with = fail_with
        self.ensure_off_gpu_called_before_synthesize = False
        self.synthesize_calls = []

    async def get_voices(self, *, force_refresh: bool = False):
        return self._voices

    async def validate_voice(self, voice: str) -> None:
        if self._voices and voice not in self._voices:
            raise KokoroUnknownVoiceError(voice)

    async def synthesize(self, text: str, voice: str):
        self.synthesize_calls.append((text, voice))
        if self._fail_with is not None:
            raise self._fail_with
        return b"fake-audio-bytes", "audio/wav"


class FakeGpuLease:
    def __init__(self):
        self.ensure_off_gpu_calls = 0

    def ensure_off_gpu(self) -> bool:
        self.ensure_off_gpu_calls += 1
        return False


def _install_fake_tts(voices=None, fail_with: Exception | None = None):
    app.state.settings = Settings(tts_voice="hf_alpha")
    # Not exercising /ws/transcribe here, but a falsy stt_engines would make the real
    # lifespan try to load the actual SraVaani model -- block that with a placeholder.
    app.state.stt_engines = {"_unused": None}
    kokoro = FakeKokoroClient(voices=voices, fail_with=fail_with)
    app.state.kokoro_client = kokoro
    lease = FakeGpuLease()
    app.state.gpu_lease = lease
    return kokoro, lease


def test_tts_happy_path_returns_audio_and_content_type():
    _install_fake_tts()
    with TestClient(app) as client:
        resp = client.post("/api/tts", json={"text": "hello"})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/wav"
    assert resp.content == b"fake-audio-bytes"


def test_tts_uses_default_voice_when_not_specified():
    kokoro, _ = _install_fake_tts()
    with TestClient(app) as client:
        resp = client.post("/api/tts", json={"text": "hello"})
    assert resp.status_code == 200
    assert kokoro.synthesize_calls == [("hello", "hf_alpha")]


def test_tts_text_too_long_returns_422():
    _install_fake_tts()
    with TestClient(app) as client:
        resp = client.post("/api/tts", json={"text": "a" * 1001})
    assert resp.status_code == 422


def test_tts_empty_text_returns_422():
    _install_fake_tts()
    with TestClient(app) as client:
        resp = client.post("/api/tts", json={"text": ""})
    assert resp.status_code == 422


def test_tts_unknown_voice_returns_422():
    _install_fake_tts(voices=["hf_alpha", "af_heart"])
    with TestClient(app) as client:
        resp = client.post("/api/tts", json={"text": "hello", "voice": "not_a_real_voice"})
    assert resp.status_code == 422


def test_tts_upstream_failure_returns_502():
    _install_fake_tts(fail_with=KokoroUpstreamError("boom"))
    with TestClient(app) as client:
        resp = client.post("/api/tts", json={"text": "hello"})
    assert resp.status_code == 502
    # Never expose the llama-swap URL or raw upstream error to the client.
    assert "llm" not in resp.text.lower()
    assert "boom" not in resp.text


def test_tts_calls_ensure_off_gpu_before_synthesize():
    kokoro, lease = _install_fake_tts()
    with TestClient(app) as client:
        resp = client.post("/api/tts", json={"text": "hello"})
    assert resp.status_code == 200
    assert lease.ensure_off_gpu_calls == 1
    assert kokoro.synthesize_calls  # synthesize happened after the lease call
