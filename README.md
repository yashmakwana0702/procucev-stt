# Procucev STT

Real-time Hindi + English speech-to-text web app with Postgres-backed history and a CRUD
dashboard, built for the Procucev take-home (`A-20261124-45`). Full design doc:
[`docs/PLAN.md`](docs/PLAN.md).

## Status

- **P1 (this phase): done.** Skeleton + data layer — compose stack, Alembic migration, CRUD
  REST API, plain HTML/JS dashboard (list/search/paginate/inline-edit/delete/new-from-text).
- P2 (live SraVaani STT), P3 (whisper engine), P4 (TTS), P5 (deploy) are not started yet.

## Dev environment note

This phase was developed on a machine **with no GPU**. The settings contract already has a
`DEVICE` setting (`auto` / `cuda` / `cpu`); P2's GPU lease logic must treat "no CUDA runtime at
all" the same as "GPU busy / OOM" — detect via `torch.cuda.is_available()` and fall back to CPU
cleanly, never crash, and stay reasonably efficient CPU-only (this is a slight widening of the
plan's OOM-fallback case, not a new decision).

## Stack

FastAPI + SQLAlchemy 2 (async) + Alembic + Postgres 16, in Docker Compose. Plain HTML/JS
frontend served by FastAPI as static files (no build step, no React).

## Run with Docker Compose

```powershell
Copy-Item .env.example .env   # fill in HF_TOKEN etc. before P2
docker compose up --build
```

App: http://localhost:8000 — dashboard at `/`, API under `/api`.

## Run locally (no Docker, for iterating on the app)

```powershell
conda create -n procucev-stt python=3.11
conda activate procucev-stt
pip install -r requirements-dev.txt
docker compose up -d postgres     # Postgres still runs in Docker
Copy-Item .env.example .env
alembic upgrade head
uvicorn app.main:app --reload
```

## Tests

GPU-free. Requires the `postgres` service running (`docker compose up -d postgres`); the suite
creates/migrates/drops its own `procucev_stt_test` database via Alembic, so it never touches your
dev data.

```powershell
docker compose up -d postgres
pytest
```

## API (P1 slice)

- `GET  /api/transcriptions?q=&limit=&offset=` — search (ILIKE on title/text) + paginate, newest first
- `GET  /api/transcriptions/{id}`
- `POST /api/transcriptions` `{title, text}` — manual entry (`engine="manual"`)
- `PATCH /api/transcriptions/{id}` `{title?, text?}`
- `DELETE /api/transcriptions/{id}` — 204
- `GET  /api/health` — `{db, llama_swap}` reachability

## Known limits / deviations so far

- Live API shapes for llama-swap (`/v1/models`, `whisper-turbo`, `kokoro`) and SraVaani's
  `new_stream`/`stream_audio`/`finalize` signatures have **not** been verified against a live
  server yet — there is no GPU/llama-swap endpoint reachable from this dev machine. This is
  deferred to P2/P3/P4, where it must be verified against whatever server will actually host
  llama-swap before coding the client against it.
- Out of scope per the brief/plan: IndicConformer, Mithi, text normalizer, benchmarks, true
  streaming for whisper.
