# Procucev STT

Real-time Hindi + English speech-to-text web app with Postgres-backed history and a CRUD
dashboard, built for the Procucev take-home (`A-20261124-45`). Full design doc:
[`docs/PLAN.md`](docs/PLAN.md).

## Status

- **P1: done.** Skeleton + data layer — compose stack, Alembic migration, CRUD REST API, plain
  HTML/JS dashboard (list/search/paginate/inline-edit/delete/new-from-text).
- **P2 (this phase): done.** Live SraVaani-0.5-live STT — AudioWorklet mic capture, WS
  `/ws/transcribe`, GpuLease, single STT worker thread, final saved on stop.
  Manually verified end to end on this CPU-only laptop: spoke a Hinglish sentence, got
  `saved (stop->final: 250 ms)`, and the row persisted correctly
  (`engine="sravaani"`, `duration_ms=17875`, text mixing Devanagari/Latin as expected of this
  model — see [Known limits](#known-limits--deviations-so-far) for the one rough edge seen).
- P3 (whisper engine), P4 (TTS), P5 (deploy) are not started yet.

## Dev environment

Developed and tested entirely on a laptop with **no GPU** (`DEVICE=auto` resolves to `cpu` via
`torch.cuda.is_available()`). llama-swap (serving `whisper-turbo` + `kokoro` on the real GPU
server) is reachable over Tailscale at `LLAMA_SWAP_URL` even from this laptop, so its live API
shapes could be verified directly (see below) despite SraVaani itself running CPU-only here.
GpuLease treats "no CUDA runtime at all" exactly like "GPU busy / OOM": `acquire()` checks
`cuda_available()` first and, if false, goes straight to `device="cpu"` without even calling
llama-swap's unload endpoint (no GPU contention to resolve if we're never taking the GPU).

## SraVaani API notes (verified against the live HF repo, not guessed)

Read `modeling_sravaani_streaming.py`, `configuration_sravaani_streaming.py`, `config.json`, and
`README.md` directly from `ARTPARK-IISc/SraVaani-0.5-live` on the Hub (code + config files only,
not the ~900 MB weights) before writing `app/stt/sravaani_engine.py`:

- `model = AutoModel.from_pretrained(REPO, trust_remote_code=True, token=HF_TOKEN).to(device).eval()`
  — `from_pretrained` eagerly downloads the TorchScript graph/`preproc.pt`/tokenizer, but does
  **not** load them into memory; that happens lazily on the first call that needs the model
  (`new_stream`, `extract_features`, ...). We force it eagerly at startup by calling
  `model.new_stream()` once right after load (`load_model()` in `sravaani_engine.py`), so the
  "warm CPU RAM at startup" requirement is a real disk read at startup, not deferred to the
  first request.
- `model.new_stream(batch_size=1)` → opaque `StreamState`.
- **`model.stream_audio(state, pcm_f32, sampling_rate=16000)` returns the CUMULATIVE transcript
  so far, not a delta.** This matters for the partial/revision contract: each partial we emit
  already *is* the full text-so-far, so the client just replaces whatever it last displayed —
  no client-side concatenation needed. Confirmed both by the docstring ("Returns the transcript
  so far") and by reading `_text()`, which always decodes `state.tokens[b]` from index 0.
- `model.finalize(state)` flushes the trailing partial chunk and also returns the full
  cumulative text (same shape as `stream_audio`).
- `model.set_lookahead_ms(ms)` picks the nearest *trained* `att_context_size`. This checkpoint's
  `config.json` lists exactly `[70,13]` (1040 ms), `[70,6]` (480 ms), `[70,1]` (80 ms), `[70,0]`
  (0 ms) — so the plan's default of 480 ms is an **exact** match, not a nearest-fit, and lands on
  `chunk_size=56` feature frames = 0.56 s of audio per encoder step.
- Checkpoint's `decoder_type` is actually **`"ctc"`**, not `"tdt"` (the class/module names say
  "TDT model" generically, but this export's `config.json` overrides to CTC greedy decoding with
  cross-chunk repeat-collapse state).
- `model.stream_audio` recomputes mel features over the **entire** buffered stream-so-far on
  every call (not just the new audio), so calling it once per 100 ms AudioWorklet frame would
  make each call's cost grow with recording length for no accuracy benefit — the model only
  emits new tokens once a full chunk's worth of frames (0.56 s at 480 ms lookahead) is available
  anyway. `SraVaaniSession.feed()` buffers incoming frames locally and only calls `stream_audio`
  once ~one chunk's worth has accumulated, which keeps this CPU-efficient without changing
  output (same tokens, same cumulative text, far fewer/cheaper calls than per-100ms).
- `.to(device)` on the TorchScript graph: the graph is assigned as a plain submodule
  (`self.encoder = ...`, `self.ctc_decoder = ...`) on a regular `transformers.PreTrainedModel`
  (itself an `nn.Module`), so `model.to("cuda")` on the wrapper recurses into those submodules
  the normal `nn.Module.to()` way — nothing special-cased, no override in the modeling file.
  **This is a code-read finding, not an empirically-verified one**: this laptop has no GPU to
  actually run `.to("cuda")` against. GpuLease's OOM-fallback path exists precisely so that if
  this assumption is wrong on the real GPU server, a session degrades to CPU instead of crashing
  — flag this as the one thing to specifically watch in P5 (deploy onto the real GPU box).
- Requires `torch`, `transformers`, `sentencepiece`, `soundfile`, `numpy` (added to
  `requirements.txt`); MIT licensed, gated (needs `HF_TOKEN`).

## llama-swap API (verified live over Tailscale from this laptop)

```
GET  {LLAMA_SWAP_URL}/v1/models
  -> {"data":[{"id":"whisper-turbo","status":{"value":"unloaded"},...}, {"id":"kokoro",...}, ...],"object":"list"}

POST {LLAMA_SWAP_URL}/api/models/unload
  -> 200 {"msg":"ok"}
```
`whisper-turbo`'s transcription request/response shape and `kokoro`'s speech params/voice id are
deferred to P3/P4 respectively (out of scope for what P2 actually calls).

## Stack

FastAPI + SQLAlchemy 2 (async) + Alembic + Postgres 16, in Docker Compose. Plain HTML/JS
frontend served by FastAPI as static files (no build step, no React).

## Run with Docker Compose

```powershell
Copy-Item .env.example .env   # fill in HF_TOKEN, LLAMA_SWAP_URL
docker compose up --build
```

App: http://localhost:8000 — dashboard at `/`, API under `/api`. First boot downloads the
~900 MB SraVaani weights (gated; needs `HF_TOKEN`) and loads them onto CPU RAM before the app
starts serving.

## Run locally (no Docker, for iterating on the app)

```powershell
conda create -n procucev-stt python=3.11
conda activate procucev-stt
pip install -r requirements-dev.txt
docker compose up -d postgres     # Postgres still runs in Docker
Copy-Item .env.example .env       # set HF_TOKEN, LLAMA_SWAP_URL
alembic upgrade head
uvicorn app.main:app --reload
```

## Tests

GPU-free and never load real model weights. Requires the `postgres` service running
(`docker compose up -d postgres`); the suite creates/migrates/drops its own
`procucev_stt_test` database via Alembic, so it never touches your dev data.

```powershell
docker compose up -d postgres
pytest
```

- `test_transcriptions_crud.py`, `test_health.py` — CRUD + search/pagination against the real
  throwaway Postgres DB.
- `test_ws_transcribe.py` — full WS flow (start → frames → partials → stop → row saved,
  monotonic revisions, frames-buffered-during-load) against `tests/fakes.py`'s `FakeSTTEngine`,
  never the real SraVaani model.
- `test_gpu_lease.py` — `GpuLease` against a fake model + fake (manually-advanced) clock +
  `httpx.MockTransport` standing in for llama-swap: pinned-while-active, idle-TTL eviction,
  CUDA-OOM → CPU fallback, cpu-setting/no-cuda skip the unload call entirely.

## API

- `GET  /api/transcriptions?q=&limit=&offset=` — search (ILIKE on title/text, `%`/`_` escaped) +
  paginate, newest first
- `GET  /api/transcriptions/{id}`
- `POST /api/transcriptions` `{title, text}` — manual entry (`engine="manual"`)
- `PATCH /api/transcriptions/{id}` `{title?, text?}`
- `DELETE /api/transcriptions/{id}` — 204
- `GET  /api/health` — `{db, llama_swap}` reachability
- `WS   /ws/transcribe` — live transcription (see below)

### WS /ws/transcribe contract

Client → server: text `{"type":"start","engine":"sravaani"|"whisper","title"?}`, binary PCM16 LE
mono 16 kHz frames, text `{"type":"stop"}`.

Server → client: `{"type":"status","state":"loading"|"ready","device"}`,
`{"type":"partial","text","revision"}` (text is cumulative, not a delta — see SraVaani notes
above), `{"type":"final","text","revision","transcription_id"}`, `{"type":"error","message"}`.
`revision` increases monotonically per connection across both partials and the final; the client
ignores any message whose revision isn't greater than the last one it rendered. Frames that
arrive before the session is ready (GpuLease still acquiring) are buffered server-side and fed
in order once ready — the first ~1s of audio is never dropped.

## Known limits / deviations so far

- The manual smoke test's transcript included a stray Bengali-script word
  (`আচ্ছা`) and an odd merged token (`submitang`) in an otherwise-Hindi/English sentence.
  This matches the model card's documented limitations (63-language multi-script tokenizer,
  causal per-stream normalization settling over the first few words), not a bug in our
  integration — flagging it here rather than treating it as P2 scope.
- `whisper-turbo`'s transcription request/response shape and `kokoro`'s speech params/voice id
  are deferred to P3/P4 — not needed for P2 and not yet verified.
- `.to("cuda")` on the TorchScript-wrapped SraVaani model is a code-read finding (see above), not
  empirically verified — this laptop has no GPU. Watch this specifically when P5 deploys to the
  real GPU server; GpuLease's OOM fallback exists as the safety net if it doesn't hold.
- Multiple concurrent `/ws/transcribe` sessions are not explicitly load-tested; each gets its own
  `StreamState` and all model calls still serialize through the one worker thread, so it should
  be correct, just not fast, under concurrency — not a concern for this take-home's scope.
- Out of scope per the brief/plan: IndicConformer, Mithi, text normalizer, benchmarks, true
  streaming for whisper.
