# Procucev STT

Real-time Hindi + English speech-to-text web app with Postgres-backed history and a CRUD
dashboard, built for the Procucev take-home (`A-20261124-45`). Full design doc:
[`docs/PLAN.md`](docs/PLAN.md).

## Status

- **P1: done.** Skeleton + data layer — compose stack, Alembic migration, CRUD REST API, plain
  HTML/JS dashboard (list/search/paginate/inline-edit/delete/new-from-text).
- **P2 (this phase): done.** Live SraVaani-0.5-live STT — AudioWorklet mic capture, WS
  `/ws/transcribe`, GpuLease, single STT worker thread, final saved on stop.
- **P2.1 (mic capture bug investigation): done.** The first smoke test's transcript was
  garbled well beyond the model's documented WER. Root-caused and fixed a real capture bug;
  see [Mic capture bug investigation](#mic-capture-bug-investigation-p21) for the full
  writeup — short version: `new AudioContext({sampleRate: 16000})` silently fails to
  resample a *live* getUserMedia source on this browser/OS, so audio arrived at 3x speed and
  was unrecognizable. Fixed and confirmed (duration now correct, offline `transcribe()` on
  the saved capture agrees with the live WS path). A separate, milder script-mixing artifact
  remains on long rambling multi-language test speech — confirmed to be model behavior (not
  a pipeline bug) via gain-normalization (rules out SNR) and offline/live agreement.
- **P3 (this phase): done.** WhisperEngine (windowed pseudo-streaming via llama-swap's
  `whisper-turbo`), behind the same `STTEngine`/`STTSession` seam as SraVaani; engine
  dropdown + history column were already in place from P2. Carry-over from P2.1: a rate
  guard in `/ws/transcribe` that catches a capture pipeline whose real audio rate doesn't
  match what it claims (exactly the bug class found in P2.1), plus logging the client's
  reported `AudioContext.sampleRate`.
- P4 (TTS), P5 (deploy) are not started yet.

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

### `stream_audio` latency on this CPU (`scripts/measure_sravaani_latency.py`)

Per-call latency for one `stream_audio()` call (0.56 s audio chunk, 480 ms lookahead),
measured at 10 s / 60 s / 120 s of continuous synthetic audio on this laptop's CPU:

| elapsed audio | call latency | vs. chunk duration (0.56 s) |
|---|---|---|
| 10 s | 121 ms | 4.6x real-time margin |
| 60 s | 130 ms | 4.3x real-time margin |
| 120 s | 193 ms | 2.9x real-time margin |

Grows ~1.6x from 10 s to 120 s (consistent with recomputing mel features over the whole
buffered stream every call — cost is a function of total elapsed audio, not just the new
chunk). It stays comfortably real-time-safe through `MAX_RECORDING_S=120`, but the trend is
monotonic, not flat: a session well past 120 s would eventually stop being real-time-safe on
this CPU. **Not building this now** (out of today's scope), but if it needs addressing later:
finalize the current stream and open a fresh one after a period of silence (VAD-gated), so
each stream's `state.audio` buffer — and therefore each `stream_audio` call's feature-extract
cost — resets periodically instead of growing for the whole session.

## Mic capture bug investigation (P2.1)

The P2 smoke test produced a transcript garbled well beyond SraVaani's documented ~19-22%
Hindi WER. Treated as a bug, not model noise, until proven otherwise:

1. **Reference A/B, offline vs. streaming** (`tests/test_sravaani_reference.py`, opt-in
   `pytest -m slow`): resampled `parler__hinglish_mixed.wav` (44.1 kHz) to 16 kHz with
   `torchaudio.functional.resample(..., resampling_method="sinc_interp_kaiser")` (proper
   anti-aliasing), then compared `model.transcribe()` against the same audio pushed through
   `/ws/transcribe` as 100 ms PCM16 frames:
   ```
   reference:  आपका order confirm हो गया है, और delivery कल evening तक हो जाएगी।
   offline:    आपका ऑर्डर कन्फर्म हो गया है और डिलीवरी कल इवनिंग तक हो जाए
   streaming:  आपका ऑर्डर कन्फर्म हो गया है और डिलीवरी कल इवनि तक हो जाए
   similarity: 0.983
   ```
   Clean, near-identical, and reasonably close to the reference text. **This proved the
   server-side streaming/feed path itself was correct** — the bug had to be in capture.

2. **Fixed the resampler's aliasing** (as instructed): `pcm-worklet.js` was decimating by
   sample-skipping with no low-pass filter, aliasing 8-24 kHz content into the speech band.
   Added a biquad low-pass (cutoff just under 8 kHz) before decimation.

3. **Added `DEBUG_SAVE_AUDIO`** (`app/stt/debug_audio.py`): when true, each WS session's
   received audio is saved to `debug/<timestamp>_<engine>.wav` (gitignored). Re-ran the mic
   smoke test — **still garbled**, and now with an even stranger script (Meetei Mayek). This
   ruled out "it was just the aliasing" and pointed at something else in capture.

4. **Found the real bug** by inspecting the saved WAV: duration was **23.4 s** for a sentence
   that took roughly 7-8 s to speak — almost exactly a 3x inflation (48000/16000 = 3). The
   `new AudioContext({ sampleRate: 16000 })` requested in step 2's fix reports
   `audioContext.sampleRate === 16000` and the worklet's `sampleRate` global agrees, but on
   this browser/OS the browser does **not** actually resample a *live* `getUserMedia`
   `MediaStreamSource` to match a non-native context rate — it still delivers samples at the
   mic's native rate (e.g. 48 kHz) while claiming 16000. Treating those as already-16kHz
   triples playback speed, which scrambles phonemes into something a 63-language tokenizer
   will happily render as *some* script, just not the right one.
   **Fix:** stopped requesting a custom context rate entirely. `app.js` now always uses
   `new AudioContext()` (native rate), and `pcm-worklet.js` always does its own
   low-pass-then-decimate based on the *actual* native rate it observes (the "fallback" from
   step 2 is now the only path, except on the rare device whose native rate is already
   16 kHz). Re-ran the smoke test: saved-WAV duration came back to a sane **16.6 s** for a
   longer rambling sentence — the 3x inflation is gone and confirmed fixed.

5. **Remaining script-mixing is model behavior, not a bug.** Even after the fix, free-form
   rambling multi-language test speech (one take literally said "...I mean Tamil...Telugu
   wrong" out loud) still produced script-mixed output (Tamil/Telugu/Bengali tokens). Two
   checks rule out a remaining pipeline bug: (a) **SNR is fine** — noise floor was ~125x
   quieter than speech, and gain-normalizing the captured audio to peak barely changed the
   output; (b) **offline `transcribe()` on the exact saved WAV reproduces the same
   script-mixed text as the live WS path**, i.e. capture → streaming → decode are all
   internally consistent now, agreeing with each other on whatever is actually in the audio.
   A 63-language multi-script CTC model given long, topic-jumping, language-naming
   free-form speech choosing odd scripts for some syllables is consistent with its
   documented limitations, not with a software defect. The clean reference clip (step 1,
   single topic, clearly enunciated) produced zero such artifacts both offline and live.

**Net result:** one real, now-fixed capture bug (3x speed distortion); the aliasing fix from
step 2 was also real and worth keeping, but wasn't the actual root cause of the garbling. A
short, single-topic, clearly-enunciated sentence was not re-tested after the final fix (the
developer judged the existing evidence — correct duration, offline/live agreement, clean
reference-clip pipeline — sufficient and deferred a confirmatory clean retake); if that
matters before sign-off, it's a 30-second manual check against `/ws/transcribe`.

## llama-swap API (verified live over Tailscale from this laptop)

```
GET  {LLAMA_SWAP_URL}/v1/models
  -> {"data":[{"id":"whisper-turbo","status":{"value":"unloaded"},...}, {"id":"kokoro",...}, ...],"object":"list"}

POST {LLAMA_SWAP_URL}/api/models/unload
  -> 200 {"msg":"ok"}
```

### `whisper-turbo` transcription (verified live, P3)

`POST {LLAMA_SWAP_URL}/v1/audio/transcriptions`, multipart `file` (WAV) + `model=whisper-turbo`
(+ optional `language`) → `{"text": "..."}` (plain OpenAI-compatible shape, no segments/language
unless you ask for `response_format=verbose_json`, which we don't need).

Tested against the same 16 kHz reference clip (reference text: "आपका order confirm हो गया है, और
delivery कल evening तक हो जाएगी।"):

| call | latency | text |
|---|---|---|
| 1st (cold — model not yet loaded on llama-swap's GPU) | 14.75 s | आपका order confirm हो गया है और delivery कल evening तक हो जाएगी. |
| 2nd (warm, no `language`) | 4.27 s | (identical) |
| 3rd (warm, `language=hi`) | 2.26 s | (identical) |

All three produced identical, essentially-correct text (word-for-word, differing only in
trailing punctuation from the reference). `language=hi` is ~1.9x faster than no hint with no
accuracy cost — it skips Whisper's own language-detection pass — so it's the default
(`WHISPER_LANGUAGE=hi`). Cold start (14.75 s) matters for the UX: the first window request in
any session pays it, hence `{"type":"status","state":"loading"}` stays up until that first
response returns rather than flipping to "ready" immediately.

`kokoro`'s speech params/voice id are deferred to P4 (out of scope for what P3 actually calls).

### WhisperEngine end-to-end check (internal — teammates were in a meeting, so run by the
### agent via a WS script rather than a live mic)

Pushed the same reference clip through the real server's `/ws/transcribe` (`engine=whisper`)
as 100 ms frames at real-time cadence. **Final text matched the reference almost exactly:**
`आपका order confirm हो गया है और delivery कल evening तक हो जाएगी.` — and the 42 partials
along the way visibly refine as Whisper re-decodes a longer, more complete window each time
(expected pseudo-streaming behavior: Whisper decodes best on complete utterances, so early
partials on short/truncated windows are rougher).

**But `stop->final` took 89 s for a 5 s clip.** Cause: `WINDOW_INTERVAL_MS=1000` assumes each
window decode finishes well within 1 second; the verified live latency is 2-11 s per call.
"Skip the tick if a request is already in flight" (as specced) correctly prevents concurrent
request pile-up, but it can't prevent a *backlog* — frames keep queuing while one slow decode
is in flight, and each queued tick that becomes due the instant the server catches up fires
another multi-second call. For this 5 s clip that compounded into ~90 s of real session time
before `stop` (sent right after the audio) finally got processed. The final result was
correct throughout; this is a real-time/throughput characteristic, not a correctness bug.

**Not fixed now** (flagging per the brief's spirit rather than scope-creeping): the simplest
mitigation is raising `WINDOW_INTERVAL_MS` to something closer to the observed per-call
latency (e.g. 3000-5000 ms) so fewer, larger windows are attempted — reduces backlog pressure
but doesn't eliminate it for long utterances on a slow/cold llama-swap. A deeper fix would
need either a faster warm backend or decoupling window-partial decode from the main feed loop
(background task + a way to push a partial to the client asynchronously, as discussed and
deliberately not built in the architecture notes above to keep `feed()` uniformly awaitable
and simple to test).

## Rate guard (P2.1 carry-over, scoped down in P3)

A WS rate guard tracks received-audio-seconds vs. session wall-clock seconds; once >= 3 s
of wall-clock has passed, a ratio outside 0.8-1.2 sends
`{"type":"error","message":"browser audio sample-rate mismatch"}` and stops the session
(catching the exact bug class found in P2.1 — capture claiming one rate while actually
sending another). The client's `AudioContext.sampleRate` is also logged from the `start`
message for the same reason.

**It only applies to the `sravaani` engine.** First implementation checked it for every
engine, and a live test immediately caught a real bug in that: a mic session that Whisper
decoded *correctly* (llama-swap's own logs showed `200`s with real text coming back) still
got killed by this guard. Cause: `WhisperSession.feed()` blocks for seconds on each
llama-swap round trip (observed 2-15 s). While the WS handler awaits that one `feed()`
call, it isn't reading new frames, so wall-clock keeps advancing while
`audio_seconds_fed` stalls — producing the exact same low ratio a genuine capture-rate bug
would, with no way to tell the two apart from this signal alone. SraVaani's `feed()` is
local and fast enough (~100-200 ms per chunk, see the latency numbers above) that it never
falls behind its own audio arrival rate, so the guard stays meaningful there. Regression
test: `test_rate_guard_does_not_apply_to_whisper` in `tests/test_ws_transcribe.py`.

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
- `test_sravaani_reference.py` — **opt-in, not in the default run** (`pytest -m slow`):
  loads the real ~900 MB SraVaani weights (needs `HF_TOKEN`) and compares `model.transcribe()`
  offline against the same audio pushed through `/ws/transcribe` as 100 ms frames. Isolates the
  streaming/feed path from the mic capture path.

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

Client → server: text `{"type":"start","engine":"sravaani"|"whisper","title"?,"sampleRate"?}`
(`sampleRate` is the client's real `AudioContext.sampleRate`, logged server-side — a P2.1
carry-over so a future capture-rate bug shows up in logs immediately), binary PCM16 LE mono
16 kHz frames, text `{"type":"stop"}`.

Server → client: `{"type":"status","state":"loading"|"ready","device"}` (for `whisper`,
"ready" is held back until the first llama-swap call actually succeeds, not sent eagerly —
cold start observed up to ~15 s), `{"type":"partial","text","revision"}` (text is cumulative,
not a delta — see SraVaani notes above), `{"type":"final","text","revision","transcription_id"}`,
`{"type":"error","message"}`. `revision` increases monotonically per connection across both
partials and the final; the client ignores any message whose revision isn't greater than the
last one it rendered. Frames that arrive before the session is ready (GpuLease still
acquiring, for sravaani) are buffered server-side and fed in order once ready — the first ~1s
of audio is never dropped.

## Known limits / deviations so far

- Script-mixing on long, topic-jumping, multi-language free-form speech — see
  [Mic capture bug investigation](#mic-capture-bug-investigation-p21), point 5. Confirmed
  model behavior under adversarial test input, not a pipeline bug; not re-verified with a
  final clean short-sentence retest (deferred, see that section's last paragraph).
- `kokoro`'s speech params/voice id are deferred to P4 — not needed for P3 and not yet
  verified.
- Whisper's UI feedback during a slow window is just the stale previous partial (or nothing,
  pre-first-decode) with no "processing" indicator — the client can't tell "still capturing"
  apart from "backend is slow right now." Noted live while testing; a `{"type":"status",
  "state":"processing"}` event (sent when a decode call starts, distinct from
  `"ready"`/`"loading"`) would fix this but wasn't requested as part of P3 scope, so it
  wasn't built — flag if wanted for P4/P5.
- `.to("cuda")` on the TorchScript-wrapped SraVaani model is a code-read finding (see above), not
  empirically verified — this laptop has no GPU. Watch this specifically when P5 deploys to the
  real GPU server; GpuLease's OOM fallback exists as the safety net if it doesn't hold.
- Multiple concurrent `/ws/transcribe` sessions are not explicitly load-tested; each gets its own
  `StreamState` and all model calls still serialize through the one worker thread, so it should
  be correct, just not fast, under concurrency — not a concern for this take-home's scope.
- Out of scope per the brief/plan: IndicConformer, Mithi, text normalizer, benchmarks, true
  streaming for whisper.
