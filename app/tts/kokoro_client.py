"""Kokoro TTS client via llama-swap's OpenAI-compatible /v1/audio/speech endpoint.

Verified live against llama-swap (see README.md): `POST /v1/audio/speech` with
`{"model": "kokoro", "input": "...", "voice": "..."}` returns `audio/wav` bytes directly
(no JSON wrapper); standard Kokoro voice ids (e.g. `hf_alpha`, `af_heart`) all work without
needing to be requested first. Cold call (model not yet loaded) ~1.8s; warm ~0.5-1s for a
short sentence.

**`GET /v1/audio/voices?model=kokoro` returns `{"voices": []}` -- genuinely empty on this
llama-swap build**, even though synthesis with any valid voice id succeeds. So voice
validation here is best-effort: if the cached list is ever non-empty, validate strictly
against it (refreshing once on a miss, in case a voice was just added); if it's empty (the
observed reality today), skip client-side validation entirely and let the upstream call be
the real arbiter -- its "unknown Kokoro voice id" error is mapped back to our own
"unknown voice" error instead of a generic upstream failure.
"""

import logging

import httpx

logger = logging.getLogger(__name__)


class KokoroUnknownVoiceError(Exception):
    """The requested voice id doesn't exist (per our cache, or upstream's own rejection)."""


class KokoroUpstreamError(Exception):
    """llama-swap/kokoro failed for a reason other than an unknown voice."""


class KokoroClient:
    """Thin client for llama-swap's kokoro voices list + speech synthesis endpoints."""

    def __init__(self, http_client: httpx.AsyncClient, llama_swap_url: str, model: str) -> None:
        self._http = http_client
        self._llama_swap_url = llama_swap_url
        self._model = model
        self._voices_cache: list[str] | None = None

    async def get_voices(self, *, force_refresh: bool = False) -> list[str]:
        """Return the cached voices list, fetching (or re-fetching) it if needed."""
        if self._voices_cache is not None and not force_refresh:
            return self._voices_cache
        try:
            resp = await self._http.get(
                f"{self._llama_swap_url}/v1/audio/voices", params={"model": self._model}
            )
            resp.raise_for_status()
            self._voices_cache = resp.json().get("voices", [])
        except httpx.HTTPError as exc:
            logger.warning("failed to fetch kokoro voices list: %s", exc)
            self._voices_cache = []
        return self._voices_cache

    async def validate_voice(self, voice: str) -> None:
        """Raise KokoroUnknownVoiceError if the (non-empty) cached list excludes `voice`.

        Refreshes once on a miss before rejecting. A genuinely empty list (the observed
        reality on this llama-swap build) means there is nothing to validate against, so
        this passes silently -- the actual /v1/audio/speech call is the real check then.
        """
        voices = await self.get_voices()
        if not voices or voice in voices:
            return
        voices = await self.get_voices(force_refresh=True)
        if voices and voice not in voices:
            raise KokoroUnknownVoiceError(voice)

    async def synthesize(self, text: str, voice: str) -> tuple[bytes, str]:
        """Synthesize speech; returns (audio_bytes, upstream content-type)."""
        try:
            resp = await self._http.post(
                f"{self._llama_swap_url}/v1/audio/speech",
                json={"model": self._model, "input": text, "voice": voice},
            )
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            body = exc.response.text.lower()
            if "unknown" in body and "voice" in body:
                raise KokoroUnknownVoiceError(voice) from exc
            raise KokoroUpstreamError(str(exc)) from exc
        except httpx.HTTPError as exc:
            raise KokoroUpstreamError(str(exc)) from exc
        content_type = resp.headers.get("content-type", "audio/wav")
        return resp.content, content_type
