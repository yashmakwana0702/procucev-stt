# Procucev STT

Real-time Hindi + English speech-to-text web app with Postgres-backed history and a CRUD
dashboard, built for the Procucev take-home (`A-20261124-45`). Live at
**https://procucev.warlord0702.xyz**. Full design doc: [`docs/PLAN.md`](docs/PLAN.md).

## Architecture

```
Browser mic ──AudioWorklet (16kHz PCM16)──► WS /ws/transcribe ──► FastAPI app
                                                                      │
                          ┌───────────────────────────────────────┬──┴──────────────┐
                          │                                       │                 │
                   SraVaani-0.5-live                    llama-swap (whisper-turbo,   │
                   (in-process, GpuLease)                kokoro) — never exposed     │
                          │                               to the browser             │
                          └──────────────┬────────────────────────┘                  │
                                         GPU (4GB, shared, one model at a time)       │
                                                                                       │
                                                                  Postgres ◄───────────┘
                                                              (final transcriptions only)

Public: Cloudflare tunnel → nginx (procucev.warlord0702.xyz) → app container (host-internal
network only — Postgres and llama-swap are never reachable from outside).
```

## Model choices, with the reasoning

CPU benchmark (`indic_bench/REPORT.md`, FLEURS test set, Hindi/Marathi, 2 vCPU):

| Model | Hindi WER | RTF | Streaming |
|---|---|---|---|
| IndicConformer-600M CTC | **13.2%** | **0.15** | no (utterance-level) |
| SraVaani-0.5-live, 480ms lookahead | 17.0% | 0.80 | **yes**, 100ms pushes |
| Whisper large-v3-turbo int8 | 32.8% | 1.52 | no |

IndicConformer is the more accurate, faster CPU option — but it's not streaming. The brief
asks for *real-time* transcription with partials as the user speaks, which only SraVaani
and (pseudo-streaming) Whisper actually do; IndicConformer is out of scope for exactly that
reason (see `docs/PLAN.md`'s "Not in this build" list). **SraVaani is the default STT**
because it's the only model here with genuine low-latency partials. **Whisper (via
llama-swap) is the comparison engine** — windowed pseudo-streaming, worse Hindi accuracy,
but useful as a second opinion and for its own tradeoffs (see
[P3.1](#p31-decoupling-receive-from-decode-one-root-cause-two-symptoms) for the
architecture work this engine required). **Kokoro is the TTS** — the bench's TTS
intelligibility round-trip (synthesize → re-transcribe, compare text) showed Kokoro's
Hindi voice (`hf_alpha`) is clean on Hindi/Hinglish but **degrades on English words**
("will be delivered" → "उुल बी दिलिवथ" in one bench clip); Indic Parler-TTS keeps English
clean but is GPU-only and ~18x slower on CPU, not worth it for this app's scope. This
matches what P4 found live: `hf_alpha` vs `af_heart` is a real accuracy tradeoff on the
embedded English words, not just an accent choice — Yash is picking the final default after
listening to both (`debug/reference_hf_alpha.wav` / `debug/reference_af_heart.wav`).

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
- **P3: superseded by P3.1 below** (not separately "done" — its first cut had a real
  architecture bug, found before sign-off). Added WhisperEngine (windowed pseudo-streaming
  via llama-swap's `whisper-turbo`) behind the same `STTEngine`/`STTSession` seam as
  SraVaani; engine dropdown + history column were already in place from P2. Also added the
  P2.1-carry-over rate guard and client `AudioContext.sampleRate` logging.
- **P3.1 (this phase): done.** P3's rate guard and WhisperEngine both had the same root
  cause: the WS receive loop awaited engine `feed()` calls directly, so a slow decode (2-15s
  observed) stalled frame reading, causing both a 89s `stop->final` backlog and a false
  rate-guard trip. Fixed by decoupling receive from decode (receive only buffers; a
  per-session background task does the actual decode calls on its own tick) — see
  [P3.1: decoupling receive from decode](#p31-decoupling-receive-from-decode-one-root-cause-two-symptoms).
  Re-verified live, both engines: `stop->final` 620ms (sravaani) / 9.9s, down from 89s
  (whisper), both producing accurate text.
  **Carry-over fixed in P4:** on `stop`, the in-flight decode step is now *cancelled*
  (httpx request actually aborted) instead of awaited to completion, since `finalize()`
  re-decodes the segment anyway — see [P4](#p4-tts-via-llama-swap-kokoro) below.
- **P4 (this phase): done.** TTS via llama-swap's `kokoro`: `POST /api/tts` proxy,
  sentence-split Play/Stop in the UI, GpuLease integration. Also found and fixed a
  pre-existing bug in `main.py`'s lifespan that was silently clobbering any test's
  pre-set `app.state.settings` — see below.
- **P5 (this phase): done.** Deployed to the real GPU server over SSH/Tailscale — CUDA
  container, public URL via nginx + Cloudflare tunnel, public-exposure guardrails
  (`MAX_CONCURRENT_SESSIONS`, `MAX_RECORDING_S` now actually enforced), full GPU
  verification (`.to("cuda")`, idle-eviction frees VRAM, llama-swap-unload-before-GPU,
  CPU fallback under real GPU pressure, whisper-turbo confirmed GPU-accelerated). See
  [P5: deploy](#p5-deploy--docs) below. **Public URL:** https://procucev.warlord0702.xyz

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

### P3.1: decoupling receive from decode (one root cause, two symptoms)

P3's first cut had the WS handler's receive loop `await` the engine's `feed()` call
directly, per frame. Pushing the reference clip through `/ws/transcribe` as 100 ms frames
found two symptoms that looked unrelated but shared one cause:

1. **`stop->final` took 89 s for a 5 s clip.** `WINDOW_INTERVAL_MS=1000` assumes each
   window decode finishes within a second; real whisper-turbo latency is 2-15 s. While the
   receive loop awaited one slow `feed()` call, it wasn't reading new frames, so they queued
   up; the instant that call returned, *every* newly-unblocked queued frame looked "due" for
   its own decode, firing roughly one multi-second call per backlogged frame.
2. **The rate guard false-tripped on whisper even when decoding was correct** (llama-swap's
   own logs showed `200`s with real text while our client got killed). Same root cause from
   the other side: `audio_seconds_fed` was only incremented once a frame's `feed()` call
   *returned*, so while the receive loop was stalled on a slow call, wall-clock kept
   advancing but the counter didn't — indistinguishable from a real capture-rate bug.

**Fix:** the receive loop now only decodes PCM16 bytes and appends to a buffer — it never
awaits engine work (see `transcribe_ws.py`'s module docstring for the full design). A single
background decode task per session, started once the session is ready, does the actual
`feed()` calls on its own tick: sleep, check for new audio, run one step, send a partial.
Because that task is one sequential loop, there's at most one request in flight by
construction — `WhisperSession`'s old `_in_flight` flag and internal window timer are gone
entirely; pacing is the WS handler's job now (see `whisper_engine.py`'s docstring). On
`stop`, the task is signalled, the in-flight step is awaited, then whatever arrived after
that gets fed once more before `finalize()` — targeting one more decode, not a backlog
drain. Audio-seconds are now counted at **receive** time, never at decode time, so the rate
guard is accurate — and meaningful — for both engines again; the whisper-only exemption is
gone. Test: `test_slow_decode_does_not_stall_receive_or_pile_up_or_trip_rate_guard` in
`tests/test_ws_transcribe.py` (a fake whose `feed()` sleeps 2s while 60 frames arrive over
6s of real time: decode count stays in the low single digits — not ~60 — `stop->final`
stays under a few seconds, and the rate guard never fires).

**Re-verified live against the real server, both engines, same reference clip** (5 s audio,
100 ms frames at real-time cadence, via `/ws/transcribe`):

| engine | stop->final | partials along the way | final text |
|---|---|---|---|
| sravaani | 620 ms | 6 | `आपका ऑर्डर कन्फर्म हो गया है और डिलीवरी कल इवनिंग तक हो जाए` |
| whisper | 9.9 s (was 89 s before this fix) | 1 | `आपका order confirm हो गया है और delivery कल evening तक हो जाएगी.` (exact) |

Whisper firing only 1 partial + 1 final-decode for a 6 s session (vs. firing roughly one
decode per 100 ms frame — dozens — before) is the direct evidence the backlog is gone; the
remaining 9.9 s is genuine llama-swap round-trip latency for the final segment, not queued
backlog.

**Not changed:** the per-call whisper-turbo latency itself (2-15 s observed). Warm latency
of ~2.3 s for a 5 s clip on a GPU-backed llama-swap looks more like CPU inference than GPU —
flagging this for Yash to check `nvidia-smi` on the llama-swap host during a request; not an
app-side fix.

## P4: TTS via llama-swap kokoro

### Carry-over fix: cancel the in-flight decode on stop, don't await it

`_handle_stop` used to signal the decode task and *await* whatever step was already in
flight before finalizing. Since `finalize()` re-decodes the whole segment regardless, that
in-flight step's result was always superseded — there was no reason to pay for it. Now
`_cancel_decode_task` calls `task.cancel()` and awaits the task (catching
`CancelledError`), which both aborts the in-flight httpx request immediately (confirmed: no
"Task exception was never retrieved" warnings, and `test_stop_cancels_in_flight_decode_instead_of_awaiting_it`
asserts `stop->final` lands at ~one step, not two) and guarantees the task's exception is
retrieved so asyncio never logs it as orphaned.

**Found and fixed a real bug while testing this carry-over** (not what the test initially
caught, but worse): `main.py`'s `lifespan` unconditionally did `app.state.settings =
get_settings()` *before* checking whether a test had already set up fake engines. Any test
that pre-set a custom `Settings(...)` (e.g. a shorter `window_interval_ms` to make a decode
tick fast enough to test) had it silently overwritten the moment `with TestClient(app)`
triggered startup — the test would then run against the *real* `.env` values with no
error, no warning, just a wrong number. Fixed by only falling back to `get_settings()` when
`app.state.settings` isn't already set, mirroring the existing `stt_engines` guard.

### Verified live before coding (`GET`/`POST` against the real llama-swap)

```
GET  {LLAMA_SWAP_URL}/v1/audio/voices?model=kokoro
  -> 200 {"voices": []}   -- genuinely empty, confirmed with several query param variants

POST {LLAMA_SWAP_URL}/v1/audio/speech
  {"model":"kokoro","input":"...","voice":"hf_alpha"}
  -> 200, Content-Type: audio/wav, raw WAV bytes (no JSON wrapper)
  -> also sets X-Audiocpp-Audio-Duration-Ms / X-Audiocpp-Rtf / X-Audiocpp-Wall-Ms
```

**The voices-listing endpoint is broken (or at least empty) on this build**, despite
`POST /v1/audio/speech` happily synthesizing with any standard Kokoro voice id — tried all
of `hf_alpha`, `hf_beta`, `hm_omega`, `hm_psi`, `af_heart`, `af_bella`, `af_sarah`,
`am_adam`, `am_michael`, `bf_emma`, `bm_george` and every one returned 200. An unknown id
(`not_a_real_voice_xyz`) gets a distinct `500 {"error":{"message":"unknown Kokoro voice id:
..."}}` — so the *speech* endpoint itself is the real source of truth for validity, not the
voices list. `KokoroClient.validate_voice` reflects this: it validates strictly against a
non-empty cache (refreshing once on a miss), but silently passes through when the cache is
empty (the observed reality) and lets the actual synthesis call be the arbiter, mapping its
specific "unknown ... voice" error back to a 422 instead of a generic 502.

**Didn't assume `hf_alpha`** — verified it live before picking it as `TTS_VOICE`'s default,
same reasoning as `WHISPER_LANGUAGE=hi`: this app's primary audience is Hindi+English, and
`hf_alpha` (Hindi) is a confirmed-working voice. `af_heart` (English) also confirmed working,
used for the English-voice comparison.

Cold call (model not yet loaded, after `POST /api/models/unload`): 1.80 s. Warm: ~0.46-1.04 s
for sentences of 1-20 words. Both far faster than whisper-turbo's cold/warm latency — TTS
isn't the bottleneck here.

Synthesized the reference sentence ("आपका order confirm हो गया है, और delivery कल evening
तक हो जाएगी।") with both a Hindi voice (`hf_alpha`) and an English voice (`af_heart`), saved
to `debug/reference_hf_alpha.wav` and `debug/reference_af_heart.wav` (gitignored) for Yash
to listen to — in particular whether `af_heart` pronounces the embedded English words
("order", "confirm", "delivery", "evening") more naturally than `hf_alpha` does, which is
the actual tradeoff between the two, not just an accent difference. **Manual check:**
clicked Play in the dashboard UI — worked, playback timing felt fine. Listened to a
real-mic-saved transcription's Play output and confirmed the audio matched the written
text, though that particular row wasn't a clean known-reference sentence, so it wasn't a
precise word-for-word accuracy check — not re-tested against the exact reference sentence
specifically.

### Backend: `POST /api/tts`

`{text, voice?}` → proxies to llama-swap, returns the raw audio bytes with the upstream
`Content-Type` (`audio/wav`). Validates `text` is 1-1000 chars (via Pydantic `Field`,
auto-422s). Validates `voice` per the best-effort scheme above. Calls
`GpuLease.ensure_off_gpu()` before synthesizing (same pattern as `WhisperSession._decode` —
make sure SraVaani isn't sitting on the 4 GB card before a llama-swap call). On upstream
failure (connection error, timeout, non-voice 500, etc.) returns `502` with a short generic
message — the llama-swap URL and any raw upstream error text are never sent to the client.

### UI: Play/Stop per row (and while editing)

There's no separate "detail" page in this app — editing happens inline in the history row
(contenteditable cells). Play/Stop lives in that same row's action buttons, reads the
**live** text cell content (so it reflects in-progress edits too, satisfying "and in the
detail edit view" without a separate view), and toggles to "Stop" while playing.
`SentencePlayer` (`app.js`) splits on `. ? ! ।` and newlines, fetches sentence 0, starts
playing as soon as its audio arrives, and prefetches sentence *n+1* the moment sentence *n*
starts playing — no gap waiting on the network between sentences for anything after the
first. `Stop` aborts in-flight fetches (`AbortController`) and halts playback immediately.

### Tests (MockTransport + fakes, GPU-free)

`tests/test_tts.py` — `KokoroClient` unit tests (voices caching, best-effort validation with
both empty and non-empty caches, synthesize happy path, unknown-voice-error mapping,
other-upstream-error mapping) + `POST /api/tts` endpoint tests via a fake `KokoroClient`
installed into `app.state` (happy path + content-type, default voice used when none given,
text-too-long → 422, empty text → 422, unknown voice → 422, upstream failure → 502,
`ensure_off_gpu` called before synthesize). Endpoint tests pre-set a placeholder
`app.state.stt_engines` too, so `TestClient`'s lifespan startup doesn't try to load the real
SraVaani model just because a TTS test doesn't care about STT.

## P5: deploy + docs

Deployed directly on the real GPU server over SSH/Tailscale (reachable once Yash shared
the host) rather than producing a runbook for someone else to run — see
[`DEPLOY.md`](DEPLOY.md) for the exact steps, written from what was actually done.

### Public-exposure guardrails (no auth)

- `MAX_CONCURRENT_SESSIONS=2` — a 3rd simultaneous `/ws/transcribe` start gets
  `{"type":"error","message":"server busy, try again"}` instead of being accepted.
  Verified live: opened 2 sessions, a 3rd was correctly rejected, and `active_sessions`
  returned to 0 after both closed (no leak).
- `MAX_RECORDING_S=120` — was only a config field before P5; **now actually enforced**: a
  session past the cap auto-finalizes (saves whatever was captured) instead of a no-auth
  public link being able to hold a slot open indefinitely.
- `TTS` 1000-char cap — already enforced since P4 (`Field(max_length=1000)`).
- Postgres (127.0.0.1 only, no host port needed beyond that) and llama-swap (reached via
  the `private_ai_net` Docker network, never a host port) are not reachable from outside
  the app container itself.

### Container

CUDA-enabled Dockerfile (torch installed from the `cu121` wheel index first — see the
Dockerfile for why), NVIDIA runtime via `deploy.resources.reservations.devices` in compose,
named volumes for Postgres data and the HF cache (weights persist across restarts, don't
re-download), `restart: unless-stopped`, `HF_TOKEN` from the deploy `.env` only (never baked
into the image — confirmed via `.dockerignore` excluding `.env*`).

**Real networking wrinkle found and fixed:** the first deploy used `network_mode: host`
for the app (simplest-looking way to reach both the GPU and `127.0.0.1`-bound host
services). It silently broke llama-swap connectivity: this host has **two different
services both claiming host port 8080** (llama-swap and an unrelated qBittorrent
instance) — whichever bound first wins, and `curl 127.0.0.1:8080/v1/models` was actually
hitting qBittorrent's web UI, not llama-swap, producing a bizarre
`"Unacceptable file type, only regular file is allowed."` 500 that looked like an app bug
at first. Fixed by dropping host networking entirely and joining the app container to
llama-swap's actual Docker network (`private_ai_net`), reaching it by container name
(`http://llama-swap:8080`) instead of a contested host port — also just more idiomatic
Docker than host networking was.

### GPU verification (what P2 couldn't test on a laptop)

All measured live on the deploy host (GTX 1650 Ti, 4 GB VRAM) via `nvidia-smi` and the
app's own logs, pushing the reference clip through `/ws/transcribe`:

| Check | Result |
|---|---|
| `SraVaani.to("cuda")` | **Works.** `{"type":"status","state":"ready","device":"cuda"}`; VRAM baseline 67 MiB → 1907 MiB while resident. |
| Idle-TTL eviction frees VRAM | **Confirmed.** 120s after the last session, VRAM dropped 1907 MiB → 167 MiB and the app logged `SraVaani idle-evicted from GPU back to CPU`. |
| llama-swap unloaded before SraVaani takes the GPU | **Confirmed.** Querying llama-swap mid/post-session showed every model (`kokoro`, `whisper-turbo`, etc.) `"status":"unloaded"`. |
| CPU fallback when the GPU is full | **Confirmed.** Allocated ~3.6 GB in an independent process (431 MiB free, not enough for SraVaani's ~1.8 GB) and started a session: `{"state":"ready","device":"cpu"}`, and it produced a correct transcript anyway. |
| Whisper-turbo (llama-swap) uses the GPU | **Confirmed — this corrects a wrong guess in the P4 report.** `nvidia-smi` during a `/v1/audio/speech`-adjacent whisper request spiked to 98-100% utilization and +266 MiB; P4 had speculated the ~2.3s warm latency "looked CPU-bound." It isn't — that latency is just this model+GPU's real speed for this clip length. |

**`stop->final`, both engines, same reference clip, live on this GPU:**

| engine | cold (first call after container start) | first call after an idle-TTL offload (same process) | warm |
|---|---|---|---|
| sravaani | 10.6 s | **460 ms** | 431 ms |
| whisper | 10.9 s | *(not re-measured — see note)* | *(not separately re-measured — see note)* |

The ~10.6-10.9s "cold" numbers on *both* engines on the *first-ever* call after a fresh
container start are a one-time cost (CUDA kernel/cuDNN algorithm-selection cache warming
for SraVaani; model-not-yet-loaded-on-llama-swap for Whisper). **P5.1 verified this is
genuinely one-time per process, not per idle-eviction cycle**: triggered a real idle-TTL
offload (waited past `GPU_IDLE_TTL_S`, confirmed via the `idle-evicted` log line and
`nvidia-smi`), then ran a fresh session in that same (2-hour-old, never-restarted)
container — 460ms, statistically the same as the already-warm 431ms, not the ~10s cold
cost. Reasoning: PyTorch/cuDNN's algorithm cache lives in the CUDA context for the
process's lifetime; moving a model CPU→GPU→CPU→GPU again within one process doesn't
re-trigger kernel selection, only a full container restart does. **Conclusion: no
startup warm-up was added** — there's nothing to warm that isn't already warm after the
first request of a container's life, and 460ms vs 431ms isn't a material difference worth
building for.

### Public exposure: Tailscale Funnel wasn't available, used nginx + Cloudflare instead

`tailscale funnel` failed with `Funnel is not enabled on your tailnet` (needs enabling via
the Tailscale admin console, a one-time account-level setting Claude can't do). Per Yash's
redirect, used the existing nginx + Cloudflare tunnel setup instead (already wildcard-routes
`*.warlord0702.xyz` to nginx): joined the app container to the existing `public_net` Docker
network and added an nginx `server_name procucev.warlord0702.xyz` block proxying to
`procucev-stt-app:8000` with WebSocket upgrade headers and a 300s `proxy_read_timeout` (long
enough for whisper's cold start plus a 120s recording). **Public URL:**
**https://procucev.warlord0702.xyz** — verified live: `/api/health`, the dashboard HTML, and
a full `wss://` `/ws/transcribe` session (SraVaani, real transcript) all work over the
public domain, not just over Tailscale.

**Not done — needs Yash:** the specific "phone on mobile data, outside the tailnet" manual
test (record, see history, edit, delete, play). My own verification already goes over the
real public internet (Cloudflare, not Tailscale) from this laptop, so it's a genuine
external-network test, but not from a phone specifically — flagging the literal ask as
not yet done by a human on a phone.

### Docs

- Architecture diagram + model-choice reasoning (CPU bench numbers, SraVaani card,
  llama-swap engines): added near the top of this README, see
  [Architecture](#architecture) / [Model choices](#model-choices-with-the-reasoning).
- `DEPLOY.md`: the runbook, written from what was actually run (not a guess).
- **Demo GIF: not made.** Recording a screen capture of the live app requires an actual
  screen/browser session; this was deployed and verified via SSH/curl/WS scripts from a
  terminal, not a GUI session Claude can screen-record. Flagging for Yash to record (e.g.
  ScreenToGif) if wanted for the submission.
- `.env`, `debug/`, `*.log`, and model weights are confirmed untracked (`.gitignore` /
  `.dockerignore`), checked below under GitHub readiness.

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
`procucev_stt_test` database via Alembic, so it never touches your dev data. Several
`test_ws_transcribe.py` cases exercise real (small) wall-clock delays to test the decode
task's actual timing, so the suite takes ~1.5 min, not seconds — that's expected.

```powershell
docker compose up -d postgres
pytest
```

- `test_transcriptions_crud.py`, `test_health.py` — CRUD + search/pagination against the real
  throwaway Postgres DB.
- `test_ws_transcribe.py` — full WS flow (start → frames → partials → stop → row saved,
  monotonic revisions, frames-buffered-during-load, rate guard for both engines) against
  `tests/fakes.py`'s fake engines, never the real SraVaani/Whisper. Includes
  `test_slow_decode_does_not_stall_receive_or_pile_up_or_trip_rate_guard` — the P3.1
  regression test: a fake whose `feed()` sleeps 2s while 60 frames arrive over 6s of real
  time; asserts decode count stays low (not ~60), `stop->final` stays low (not ~89s), and
  the rate guard never fires. Also includes `test_stop_cancels_in_flight_decode_instead_of_awaiting_it`
  (P4 carry-over): a 2s step still in flight at `stop` asserts `stop->final` lands at ~one
  step (~2s), not two (~4s).
- `test_tts.py` — `KokoroClient` unit tests via `httpx.MockTransport` + `POST /api/tts`
  endpoint tests via a fake `KokoroClient` in `app.state` (happy path, default voice,
  text-too-long/empty-text/unknown-voice → 422, upstream failure → 502, `ensure_off_gpu`
  called before synthesize).
- `test_whisper_engine.py` — `WhisperSession`/`WhisperEngine` in isolation via
  `httpx.MockTransport`: cumulative previews vs. commits, silent-window skip, 25s segment
  boundary, llama-swap 500 → `LlamaSwapError`/no crash, `GpuLease.ensure_off_gpu()` called
  before each decode. (Pacing/in-flight serialization moved to the WS handler in P3.1, so
  it's tested there now, not here.)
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
- `POST /api/tts` `{text, voice?}` → `audio/wav` bytes (1-1000 chars; 422 on bad input/voice,
  502 on upstream failure)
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

- **SraVaani and Whisper disagree on script for embedded English words** — observed live on
  the real GPU server, same reference clip, both engines:
  - SraVaani: `आपका ऑर्डर कन्फर्म हो गया है और डिलीवरी कल इवनिंग तक हो जाए` — writes
    "order", "confirm", "delivery", "evening" in **Devanagari transliteration**
    ("ऑर्डर", "कन्फर्म", "डिलीवरी", "इवनिंग").
  - Whisper: `आपका order confirm हो गया है और delivery कल evening तक हो जाएगी.` — keeps
    those same words in **Latin script**.

  Neither is "wrong" — it's a genuine tokenizer/training difference between the two
  models, not a bug in either engine integration. Worth knowing if a reviewer expects
  one consistent script across engines; `STT_DEFAULT_ENGINE=sravaani` is what ships by
  default (kept per Yash's call), so Devanagari-for-English-words is the default behavior.
- Script-mixing on long, topic-jumping, multi-language free-form speech — see
  [Mic capture bug investigation](#mic-capture-bug-investigation-p21), point 5. Confirmed
  model behavior under adversarial test input, not a pipeline bug; not re-verified with a
  final clean short-sentence retest (deferred, see that section's last paragraph).
- Kokoro's `hf_alpha` (Hindi) voice degrades on embedded English words (confirmed in the CPU
  bench and consistent with what P4 found live) — `af_heart` (English) is cleaner on those
  words but is a different accent for the Hindi parts. Yash is picking the final
  `TTS_VOICE` default after listening to both debug WAVs; not yet decided.
- Whisper's UI feedback during a slow window is just the stale previous partial (or nothing,
  pre-first-decode) with no "processing" indicator — the client can't tell "still capturing"
  apart from "backend is slow right now." Noted live while testing; a `{"type":"status",
  "state":"processing"}` event (sent when a decode call starts, distinct from
  `"ready"`/`"loading"`) would fix this but wasn't requested, so it wasn't built.
- **No auth** — per the brief. Mitigated for public exposure by P5's guardrails
  (`MAX_CONCURRENT_SESSIONS=2`, `MAX_RECORDING_S=120` enforced, TTS 1000-char cap), but
  anyone with the URL can use the app; there's no login or rate-limit-per-IP.
- Multiple concurrent `/ws/transcribe` sessions are capped at 2 (P5) but not load-tested
  beyond that; each session gets its own `StreamState` and all SraVaani calls still
  serialize through the one worker thread, so correctness should hold, just not throughput,
  under concurrency.
- Out of scope per the brief/plan: IndicConformer, Mithi, text normalizer, benchmarks, true
  streaming for whisper, demo GIF (needs a human screen recording).
