# Deploy runbook

Written from what was actually run deploying to the GPU server (Pop!_OS, GTX 1650 Ti
4GB, part of Yash's `serversetup` homelab — many unrelated services already running
there). Not a guess; every command below was executed and its result checked.

## Prerequisites on the host

- Docker + Docker Compose v2, NVIDIA Container Toolkit (`nvidia` runtime registered —
  check with `docker info | grep -i runtime`).
- llama-swap already running as its own container on an existing Docker network (here:
  `private_ai_net`), reachable by container name.
- nginx + Cloudflare tunnel already routing a wildcard domain to this host (here:
  `*.warlord0702.xyz` → nginx via `docker/core/nginx/conf.d/`), if you want a public URL
  without Tailscale Funnel enabled.
- **Check for port conflicts before picking ports.** `ss -tlnp` / `ss -ulnp` to list
  everything already bound. On this host two unrelated services both had a claim on
  8080 (llama-swap and qBittorrent) — see "Networking wrinkle" below for what that broke.

## 1. Transfer the repo (no GitHub push yet)

```bash
mkdir -p ~/serversetup/docker/apps/procucev-stt/src
# from the local working tree, over SSH (only git-tracked files, respects .gitignore):
git archive --format=tar HEAD | ssh <host> "tar -x -C ~/serversetup/docker/apps/procucev-stt/src"
```

## 2. Deploy `.env` (separate from the repo's own `.env.example`)

Create `~/serversetup/docker/apps/procucev-stt/.env`:

```
POSTGRES_PASSWORD=<random, e.g. `openssl rand -hex 16`>
HF_TOKEN=<your HF token for the gated SraVaani repo>

STT_DEFAULT_ENGINE=sravaani
SRAVAANI_LOOKAHEAD_MS=480
GPU_IDLE_TTL_S=120
DEVICE=auto

WHISPER_MODEL=whisper-turbo
WHISPER_LANGUAGE=hi
WINDOW_INTERVAL_MS=1000
MAX_RECORDING_S=120
MAX_CONCURRENT_SESSIONS=2

TTS_MODEL=kokoro
TTS_VOICE=hf_alpha

DEBUG_SAVE_AUDIO=false
```

`chmod 600 .env`. `DATABASE_URL` and `LLAMA_SWAP_URL` are **not** set here — they're
overridden directly in `docker-compose.yml`'s `environment:` block below (host-specific
internal addresses, not the laptop-dev defaults in `.env.example`).

## 3. `docker-compose.yml`

```yaml
name: procucev-stt

services:
  postgres:
    image: postgres:16
    container_name: procucev-stt-postgres
    restart: unless-stopped
    environment:
      POSTGRES_USER: procucev
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
      POSTGRES_DB: procucev_stt
    volumes:
      - procucev_stt_pgdata:/var/lib/postgresql/data
    ports:
      - "127.0.0.1:5433:5432"   # not 5432 -- check for conflicts on your host first
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U procucev -d procucev_stt"]
      interval: 5s
      timeout: 5s
      retries: 10

  app:
    build:
      context: ./src
    container_name: procucev-stt-app
    restart: unless-stopped
    networks:
      - default           # private to this compose project, for app<->postgres
      - private_ai_net     # to reach llama-swap by container name (see below)
      - public_net         # only if nginx-routing for a public URL; omit otherwise
    env_file:
      - .env
    environment:
      DATABASE_URL: postgresql+asyncpg://procucev:${POSTGRES_PASSWORD}@postgres:5432/procucev_stt
      LLAMA_SWAP_URL: http://llama-swap:8080   # container name on private_ai_net, NOT a host port
    volumes:
      - hf_cache:/root/.cache/huggingface   # weights persist across restarts
    ports:
      - "127.0.0.1:8010:8000"   # host-local only; public access goes through nginx, not this port
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    depends_on:
      postgres:
        condition: service_healthy

networks:
  private_ai_net:
    external: true
  public_net:
    external: true

volumes:
  procucev_stt_pgdata:
  hf_cache:
```

**Networking wrinkle actually hit:** the first attempt used `network_mode: host` on
`app` (seemed simplest for reaching both the GPU and 127.0.0.1-bound host services).
It silently broke llama-swap connectivity, because this host has **two different
services both bound to host port 8080** — llama-swap and an unrelated qBittorrent
instance. `curl 127.0.0.1:8080/v1/models` was actually hitting qBittorrent's web UI,
returning a confusing `"Unacceptable file type, only regular file is allowed."` 500
that looked like an app bug. Fixed by dropping host networking and joining the app to
llama-swap's **actual Docker network** (find it with
`docker inspect llama-swap --format '{{json .NetworkSettings.Networks}}'`), reaching it
by container name instead of a contested host port. If your llama-swap is reachable on
an uncontested host port, host networking (or just `extra_hosts` +
`host.docker.internal`) is simpler — check for port collisions first either way.

## 4. Build and bring up

```bash
cd ~/serversetup/docker/apps/procucev-stt
docker compose build
# sanity-check CUDA actually resolved before starting anything:
docker run --rm --gpus all procucev-stt-app python -c \
  "import torch; print(torch.__version__, torch.cuda.is_available())"
# -> should print something like "2.5.1+cu121 True"

docker compose up -d postgres
# wait for healthy:
docker compose ps postgres

docker compose up -d app
# first start downloads ~900MB of gated SraVaani weights (needs HF_TOKEN) -- watch:
docker compose logs -f app
```

`alembic upgrade head` runs automatically as part of the app's `CMD` on every start
(idempotent).

## 5. Verify

```bash
curl http://127.0.0.1:8010/api/health   # -> {"db":true,"llama_swap":true}
```

If `llama_swap` is `false`, you're probably hitting the wrong thing on whatever port/host
you pointed `LLAMA_SWAP_URL` at — re-check for a port collision like the one above, this
time from *inside* the app's network path, not just the host's.

GPU verification (optional, but worth doing once): watch `nvidia-smi` on the host while
running a session through `/ws/transcribe` — VRAM should rise while a SraVaani session is
active, and drop back down `GPU_IDLE_TTL_S` seconds after the session ends (the app also
logs `SraVaani idle-evicted from GPU back to CPU` when that happens).

## 6. Public exposure

**Tried Tailscale Funnel first** (`tailscale funnel --bg 8010`) — failed with
`Funnel is not enabled on your tailnet` (an account-level setting enabled via the
Tailscale admin console, a one-time human action, not something scriptable here).

**Used the existing nginx + Cloudflare tunnel setup instead.** If your Cloudflare tunnel
already wildcard-routes a domain to nginx (check your tunnel's public hostname rules),
add a new `server` block to your nginx config:

```nginx
server {
    listen 8080;
    server_name procucev.yourdomain.com;

    location / {
        proxy_pass http://procucev-stt-app:8000;   # container name, on the shared public_net

        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto https;

        proxy_set_header Upgrade $http_upgrade;       # WebSocket support
        proxy_set_header Connection $connection_upgrade;

        proxy_buffering off;
        proxy_read_timeout 300s;   # whisper's cold start + up to MAX_RECORDING_S
    }
}
```

Test the config, then reload nginx (`nginx -t` / `nginx -s reload`, or your project's
task-runner equivalent). Mic capture requires HTTPS — this works because the tunnel
terminates TLS.

Verify from a real external network (not just the host or Tailscale):

```bash
curl https://procucev.yourdomain.com/api/health
```

## Rollback / teardown

```bash
cd ~/serversetup/docker/apps/procucev-stt
docker compose down            # stop + remove containers, keep volumes (DB data, HF cache)
docker compose down -v         # also wipe the named volumes (destroys DB data + weights cache)
```

Removing the nginx server block + reloading nginx takes the public URL down without
touching the containers.
