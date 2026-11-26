# Procucev STT assignment - plan + knowledge share (for coding agent)
2026-11-26. Inputs: EMAIL.md (brief), C:\work\expirement\indic_bench\REPORT.md (CPU bench), OpenAI research briefs (STT/TTS), llama-swap setup by Yash.
No code here: decisions, contracts, constraints. Repo `procucev-stt`, developed + deployed on Yash's GPU server.

## Settled decisions (do not relitigate)
1. Scope = brief's core: real-time Hindi+English STT web app, Postgres history, CRUD dashboard. TTS optional ("Play" button). STT and TTS never run at the same time.
2. Stack: Python 3.11, FastAPI, SQLAlchemy 2 (async) + Alembic, Postgres 16, plain HTML/JS frontend served by FastAPI (no build step).
3. GPU = 4 GB, shared with Yash's other work -> just-in-time load/offload, max one model on GPU at a time.
4. Engines:
   - `sravaani` (DEFAULT): ARTPARK-IISc/SraVaani-0.5-live, in-process, native streaming (new_stream / stream_audio / finalize), lookahead 480 ms. Card: Hindi WER 19.3% @480 ms; may write English words in Latin script (what we want). MIT, gated HF repo (HF_TOKEN).
   - `whisper`: llama-swap model `whisper-turbo` (whisper.cpp, ggml-large-v3-turbo) via OpenAI `/v1/audio/transcriptions`. Pseudo-streaming (windowed). Comparison engine; weak on Hindi (bench 33% WER).
   - TTS: llama-swap model `kokoro` (audio.cpp) via `/v1/audio/speech`. Voice id TBD (hf_alpha unconfirmed).
   - Not in this build: IndicConformer, Mithi, SraVaani-1.0, Whisper LoRA, script normalizer, benchmarks.
5. Persist only final text (one row per recording). Partials are never stored.
6. Do NOT copy code from C:\work\expirement\voice-agents (employer repo). Fresh code only.

## Flow
Browser mic -> AudioWorklet (downsample to 16 kHz mono PCM16, ~100 ms frames)
 -> WS /ws/transcribe (FastAPI) -> STT session (engine from start msg)
    sravaani: GpuLease -> feed frames to stream_audio -> partial events -> finalize on stop
    whisper : buffer utterance -> every WINDOW_INTERVAL_MS POST WAV to llama-swap -> partial; on stop POST full -> final
 -> final saved to Postgres -> {"type":"final", transcription_id}
Dashboard -> REST /api/transcriptions (CRUD) ; Play -> POST /api/tts -> backend proxies llama-swap kokoro -> audio/wav
llama-swap is never exposed to the browser.

## Contracts
WS client->server: text `{"type":"start","engine":"sravaani"|"whisper","title"?:str}`, binary PCM16 LE frames, text `{"type":"stop"}`.
WS server->client: `{"type":"status","state":"loading"|"ready","device":"cuda"|"cpu"}`, `{"type":"partial","text","revision"}`, `{"type":"final","text","revision","transcription_id"}`, `{"type":"error","message"}`. `revision` monotonic per session; client ignores stale.
Frames received while the model loads are buffered server-side and fed once ready (no lost first second).

STT engine seam (one small Protocol, two impls + FakeEngine for tests):
`open_session() -> session`; `session.feed(pcm_f32_16k) -> str | None` (partial or nothing); `session.finalize() -> str`; `engine.name`.
All model calls run in ONE dedicated worker thread (serialized GPU access), never on the event loop.

GpuLease (in-process models only), driven by settings:
- acquire: POST `{LLAMA_SWAP_URL}/api/models/unload` (frees llama-swap's GPU use) -> move model to cuda -> on CUDA OOM fall back to cpu for this session (status event reports device).
- active session pins the model; release starts idle timer `GPU_IDLE_TTL_S` (120).
- on expiry: model.to("cpu") + torch.cuda.empty_cache() (weights stay in RAM; disk load ~20 s on bench vs ~0.4 s warm). If TorchScript .to() is not supported, fall back to reload from local HF cache and record the measured time in README.
- before any llama-swap call (whisper/kokoro) offload the in-process model first.
- first disk load at app startup onto CPU (warm RAM), not GPU.

DB table `transcriptions`: id uuid pk, title text not null, text text not null, raw_text text null (engine output before any future normalization; = text for now), engine varchar(32) not null ("sravaani"|"whisper"|"manual"), duration_ms int null, created_at timestamptz default now(), updated_at timestamptz. Index on created_at desc. One Alembic migration.

REST: GET /api/transcriptions?q=&limit=&offset= (ILIKE on title/text, newest first, total count) | GET /{id} | POST {title,text} (engine=manual) | PATCH /{id} {title?,text?} | DELETE /{id} -> 204 | POST /api/tts {text, voice?} -> audio/wav | GET /api/health (db + llama-swap reachability).

Settings (pydantic-settings, .env; .env.example committed, .env never): DATABASE_URL, LLAMA_SWAP_URL, HF_TOKEN, STT_DEFAULT_ENGINE=sravaani, SRAVAANI_LOOKAHEAD_MS=480, GPU_IDLE_TTL_S=120, DEVICE=auto, WHISPER_MODEL=whisper-turbo, WINDOW_INTERVAL_MS=1000, MAX_RECORDING_S=120, TTS_MODEL=kokoro, TTS_VOICE.

## Phases (each shippable)
P1 Skeleton + data: repo, compose (app + postgres), settings, Alembic migration, CRUD API, dashboard page (list/search/paginate, edit inline, delete with confirm, new-from-text). Tests: CRUD against throwaway Postgres DB migrated by Alembic.
P2 Live STT (sravaani): AudioWorklet capture, WS protocol, GpuLease, partial/final UI, save on stop. Tests: FakeEngine WS flow (start -> frames -> partials -> stop -> row saved), revision ordering, buffering-during-load, GpuLease idle/evict/OOM-fallback with fake model + fake clock, unload call to mocked llama-swap (httpx MockTransport).
P3 Whisper engine: windowed pseudo-streaming via llama-swap, engine dropdown in UI, engine shown in history. Whisper hard 30 s window: commit a segment every ~25 s of audio. Test with mocked llama-swap.
P4 TTS: /api/tts proxy + Play button per row (sentence-split client-side, play chunks in order). Test with mocked llama-swap.
P5 Deploy + docs: compose on GPU server with NVIDIA runtime for app container; public HTTPS via Tailscale Funnel (mic requires HTTPS); README (architecture diagram, model choice rationale from bench, run/deploy steps, known limits), short demo GIF. Push to GitHub.

## Constraints for the coding agent
- Minimal diff per phase; no auth, no React, no Redis, no extra services (each adds review surface the brief doesn't ask for).
- No real model weights in tests; GPU-free test suite (reviewers run it on laptops).
- Never call llama-swap from the browser; never log audio; never commit .env, HF token, weights, or tailnet hostnames.
- One GPU worker thread; no concurrent calls into the same SraVaani stream (state corruption).
- Max one model on GPU; always unload llama-swap before in-process GPU use (4 GB shared card -> OOM otherwise).
- Keep raw_text column even though unused (avoids a migration if a normalizer lands later).
- Verify every external API shape against the live server before coding to it (llama-swap endpoints, audio.cpp speech params, SraVaani method signatures) and note findings in README.

## Register
| Item | Where |
|---|---|
| Hinglish script (English in Latin) | SraVaani default (P2); normalizer out of scope |
| 4 GB shared GPU | GpuLease + llama-swap unload (P2) |
| Cold start | warm CPU RAM at startup + frame buffering (P2) |
| GPU busy by other jobs | CPU fallback (P2) |
| Kokoro voice id unconfirmed | verify in P4 |
| llama-swap unreachable from Claude sandbox | agent on server verifies directly |
| HF gated repo access | Yash accepts terms + sets HF_TOKEN before P2 |
| Public HTTPS | Tailscale Funnel (P5) |
| Submission email + 7 answers, Q5 PR links | after P5 (Claude drafts; Yash approves) |
