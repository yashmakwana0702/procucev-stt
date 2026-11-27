const PAGE_SIZE = 10;

const state = {
  q: "",
  offset: 0,
  total: 0,
};

const historyBody = document.getElementById("history-body");
const pageInfo = document.getElementById("page-info");
const searchInput = document.getElementById("search");
const newForm = document.getElementById("new-form");

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = value;
  return div.innerHTML;
}

async function fetchPage() {
  const params = new URLSearchParams({
    limit: String(PAGE_SIZE),
    offset: String(state.offset),
  });
  if (state.q) params.set("q", state.q);

  const resp = await fetch(`/api/transcriptions?${params.toString()}`);
  if (!resp.ok) {
    console.error("failed to list transcriptions", resp.status);
    return;
  }
  const page = await resp.json();
  state.total = page.total;
  renderRows(page.items);
  renderPagination();
}

function renderRows(items) {
  historyBody.innerHTML = "";
  for (const item of items) {
    const tr = document.createElement("tr");
    tr.dataset.id = item.id;
    tr.innerHTML = `
      <td class="editable" data-field="title" contenteditable="false">${escapeHtml(item.title)}</td>
      <td class="editable" data-field="text" contenteditable="false">${escapeHtml(item.text)}</td>
      <td>${escapeHtml(item.engine)}</td>
      <td>${new Date(item.created_at).toLocaleString()}</td>
      <td class="row-actions">
        <button data-action="play">▶ Play</button>
        <button data-action="edit">Edit</button>
        <button data-action="save" hidden>Save</button>
        <button data-action="delete">Delete</button>
      </td>
    `;
    historyBody.appendChild(tr);
  }
}

function renderPagination() {
  const page = Math.floor(state.offset / PAGE_SIZE) + 1;
  const pageCount = Math.max(1, Math.ceil(state.total / PAGE_SIZE));
  pageInfo.textContent = `Page ${page} / ${pageCount} (${state.total} total)`;
  document.getElementById("prev-page").disabled = state.offset <= 0;
  document.getElementById("next-page").disabled = state.offset + PAGE_SIZE >= state.total;
}

historyBody.addEventListener("click", async (event) => {
  const button = event.target.closest("button");
  if (!button) return;
  const row = button.closest("tr");
  const id = row.dataset.id;
  const action = button.dataset.action;

  if (action === "edit") {
    row.querySelectorAll("td.editable").forEach((cell) => (cell.contentEditable = "true"));
    row.querySelector('[data-action="edit"]').hidden = true;
    row.querySelector('[data-action="save"]').hidden = false;
  } else if (action === "save") {
    const title = row.querySelector('[data-field="title"]').textContent.trim();
    const text = row.querySelector('[data-field="text"]').textContent.trim();
    const resp = await fetch(`/api/transcriptions/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, text }),
    });
    if (!resp.ok) {
      alert("Failed to save changes");
      return;
    }
    row.querySelectorAll("td.editable").forEach((cell) => (cell.contentEditable = "false"));
    row.querySelector('[data-action="edit"]').hidden = false;
    row.querySelector('[data-action="save"]').hidden = true;
  } else if (action === "delete") {
    if (!confirm("Delete this transcription?")) return;
    const resp = await fetch(`/api/transcriptions/${id}`, { method: "DELETE" });
    if (!resp.ok) {
      alert("Failed to delete");
      return;
    }
    await fetchPage();
  } else if (action === "play") {
    // Reads the text cell's LIVE content, so Play reflects the current edit-mode text too
    // (the "detail edit view") without needing a separate view.
    const text = row.querySelector('[data-field="text"]').textContent.trim();
    togglePlay(row, id, text);
  }
});

searchInput.addEventListener("input", () => {
  state.q = searchInput.value.trim();
  state.offset = 0;
  fetchPage();
});

document.getElementById("prev-page").addEventListener("click", () => {
  state.offset = Math.max(0, state.offset - PAGE_SIZE);
  fetchPage();
});

document.getElementById("next-page").addEventListener("click", () => {
  state.offset = state.offset + PAGE_SIZE;
  fetchPage();
});

newForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const title = document.getElementById("new-title").value.trim();
  const text = document.getElementById("new-text").value.trim();
  const resp = await fetch("/api/transcriptions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title, text }),
  });
  if (!resp.ok) {
    alert("Failed to save");
    return;
  }
  newForm.reset();
  state.offset = 0;
  await fetchPage();
});

fetchPage();

// --- Live transcription (mic -> AudioWorklet -> WS /ws/transcribe) ---

const micButton = document.getElementById("mic-button");
const liveStatus = document.getElementById("live-status");
const livePartial = document.getElementById("live-partial");
const liveTitle = document.getElementById("live-title");
const liveEngine = document.getElementById("live-engine");

let liveSession = null; // { ws, lastRevision, stream, audioContext, workletNode }

function waitForOpen(ws) {
  return new Promise((resolve, reject) => {
    ws.addEventListener("open", () => resolve(), { once: true });
    ws.addEventListener(
      "error",
      () => reject(new Error(`WebSocket connection to ${ws.url} failed`)),
      { once: true }
    );
  });
}

async function startLive() {
  // Request mic access directly in response to the click (not inside a WS callback), so
  // the permission prompt fires immediately and any failure here reaches the outer
  // try/catch instead of becoming a silently-swallowed rejection in an event handler.
  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  // Deliberately NOT `new AudioContext({ sampleRate: 16000 })`: on this browser/OS it
  // silently fails to resample a *live* getUserMedia MediaStreamSource to match a
  // non-native context rate -- audioContext.sampleRate reports 16000, the worklet's
  // `sampleRate` global reports 16000, but the samples arriving are still at the mic's
  // native rate (e.g. 48 kHz), so treating them as already-16kHz triples playback speed
  // and scrambles the phonemes beyond recognition (confirmed: a 23s capture of a ~8s
  // sentence, a near-exact 48000/16000 = 3x inflation). Always use the context's native
  // rate and always resample explicitly in the worklet instead of trusting the browser.
  const audioContext = new AudioContext();
  await audioContext.audioWorklet.addModule("/pcm-worklet.js");
  const source = audioContext.createMediaStreamSource(stream);
  const workletNode = new AudioWorkletNode(audioContext, "pcm-worklet");

  const ws = new WebSocket(`${location.origin.replace(/^http/, "ws")}/ws/transcribe`);
  liveSession = { ws, lastRevision: -1, stream, audioContext, workletNode };

  ws.addEventListener("message", (event) => {
    const msg = JSON.parse(event.data);
    if (msg.type === "status") {
      liveStatus.textContent = `${msg.state}${msg.device ? ` (${msg.device})` : ""}`;
    } else if (msg.type === "partial") {
      if (msg.revision <= liveSession.lastRevision) return; // ignore stale/out-of-order
      liveSession.lastRevision = msg.revision;
      livePartial.textContent = msg.text;
    } else if (msg.type === "final") {
      if (msg.revision > liveSession.lastRevision) {
        liveSession.lastRevision = msg.revision;
        livePartial.textContent = msg.text;
      }
      const elapsedMs = liveSession.stopSentAt
        ? Math.round(performance.now() - liveSession.stopSentAt)
        : null;
      const elapsedSuffix = elapsedMs !== null ? ` (stop->final: ${elapsedMs} ms)` : "";
      // P5.1: no transcription_id means nothing was saved (no speech detected).
      liveStatus.textContent = msg.transcription_id
        ? `saved${elapsedSuffix}`
        : `No speech detected${elapsedSuffix}`;
      liveSession = null;
      if (msg.transcription_id) {
        state.offset = 0;
        fetchPage();
      }
    } else if (msg.type === "error") {
      liveStatus.textContent = `error: ${msg.message}`;
    }
  });

  ws.addEventListener("close", () => stopLiveMedia());

  await waitForOpen(ws);
  ws.send(
    JSON.stringify({
      type: "start",
      engine: liveEngine.value,
      title: liveTitle.value.trim() || undefined,
      sampleRate: audioContext.sampleRate,
    })
  );
  workletNode.port.onmessage = (event) => {
    if (ws.readyState === WebSocket.OPEN) ws.send(event.data);
  };
  source.connect(workletNode);
}

function stopLiveMedia() {
  if (!liveSession) return;
  liveSession.workletNode?.port.close();
  liveSession.workletNode?.disconnect();
  liveSession.audioContext?.close();
  liveSession.stream?.getTracks().forEach((t) => t.stop());
}

function stopLive() {
  if (!liveSession) return;
  if (liveSession.ws.readyState === WebSocket.OPEN) {
    liveSession.stopSentAt = performance.now();
    liveSession.ws.send(JSON.stringify({ type: "stop" }));
  }
  stopLiveMedia();
}

micButton.addEventListener("click", async () => {
  if (liveSession) {
    stopLive();
    micButton.textContent = "🎙 Start";
    micButton.classList.remove("recording");
    return;
  }
  livePartial.textContent = "";
  liveStatus.textContent = "connecting";
  try {
    await startLive();
    micButton.textContent = "⏹ Stop";
    micButton.classList.add("recording");
  } catch (err) {
    liveStatus.textContent = `error: ${err.message}`;
    liveSession = null;
  }
});

// --- TTS playback (Play/Stop per history row) ---

/**
 * Fetches and plays one sentence at a time via POST /api/tts, starting playback as soon
 * as the first sentence's audio arrives. Prefetches the next sentence while the current
 * one plays, so there's no gap waiting on the network between sentences. stop() aborts
 * any in-flight fetches and halts playback immediately.
 */
class SentencePlayer {
  constructor() {
    this.audioEl = new Audio();
    this.sentences = [];
    this.fetches = new Map(); // index -> { promise, controller }
    this.stopped = true;
  }

  static splitSentences(text) {
    return text
      .split(/(?<=[.?!।])\s+|\n+/)
      .map((s) => s.trim())
      .filter(Boolean);
  }

  _startFetch(index) {
    if (this.fetches.has(index) || index >= this.sentences.length) return;
    const controller = new AbortController();
    const promise = fetch("/api/tts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: this.sentences[index] }),
      signal: controller.signal,
    })
      .then((resp) => {
        if (!resp.ok) throw new Error(`tts failed: ${resp.status}`);
        return resp.blob();
      })
      .then((blob) => URL.createObjectURL(blob));
    this.fetches.set(index, { promise, controller });
  }

  async play(text, onStateChange) {
    this.stop();
    this.stopped = false;
    this.sentences = SentencePlayer.splitSentences(text);
    if (this.sentences.length === 0) {
      onStateChange("idle");
      return;
    }
    this._startFetch(0);
    await this._playFrom(0, onStateChange);
  }

  async _playFrom(index, onStateChange) {
    if (this.stopped || index >= this.sentences.length) {
      onStateChange("idle");
      return;
    }
    onStateChange("loading");
    let url;
    try {
      url = await this.fetches.get(index).promise;
    } catch {
      return this._playFrom(index + 1, onStateChange); // skip a sentence that failed to fetch
    }
    if (this.stopped) return;

    this._startFetch(index + 1); // prefetch the next sentence while this one plays

    onStateChange("playing");
    this.audioEl.src = url;
    await new Promise((resolve) => {
      this.audioEl.onended = resolve;
      this.audioEl.onerror = resolve;
      this.audioEl.play().catch(resolve);
    });
    await this._playFrom(index + 1, onStateChange);
  }

  stop() {
    this.stopped = true;
    this.audioEl.pause();
    this.audioEl.removeAttribute("src");
    for (const { controller } of this.fetches.values()) controller.abort();
    this.fetches.clear();
  }
}

const ttsPlayer = new SentencePlayer();
let playingRowId = null;

function setPlayButtonState(row, uiState) {
  const btn = row?.querySelector('[data-action="play"]');
  if (!btn) return;
  if (uiState === "playing") {
    btn.textContent = "⏹ Stop";
    btn.classList.add("playing");
  } else if (uiState === "loading") {
    btn.textContent = "… loading";
    btn.classList.add("playing");
  } else {
    btn.textContent = "▶ Play";
    btn.classList.remove("playing");
  }
}

function togglePlay(row, id, text) {
  if (playingRowId === id) {
    ttsPlayer.stop();
    setPlayButtonState(row, "idle");
    playingRowId = null;
    return;
  }
  if (playingRowId) {
    setPlayButtonState(historyBody.querySelector(`tr[data-id="${playingRowId}"]`), "idle");
  }
  playingRowId = id;
  ttsPlayer.play(text, (uiState) => {
    if (playingRowId !== id) return; // superseded by a different row's Play
    if (uiState === "idle") playingRowId = null;
    setPlayButtonState(row, uiState);
  });
}
