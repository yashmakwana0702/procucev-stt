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
