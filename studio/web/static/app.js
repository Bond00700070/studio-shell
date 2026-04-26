// Minimal vanilla-JS frontend for lowvram-studio.

async function jget(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path} → ${r.status}`);
  return r.json();
}

async function jpost(path, body) {
  const r = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${path} → ${r.status}: ${await r.text()}`);
  return r.json();
}

// --- chat ----------------------------------------------------------------

document.getElementById("chat-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const input = document.getElementById("chat-input");
  const log = document.getElementById("chat-log");
  const message = input.value.trim();
  if (!message) return;
  log.textContent += `> ${message}\n`;
  input.value = "";
  try {
    const res = await jpost("/api/chat", { message });
    for (const t of res.tools) {
      log.textContent += `  ${t.ok ? "✓" : "✗"} ${t.name}: ${t.content}\n`;
    }
    log.textContent += `  workflow=${res.session.workflow}\n`;
    if (res.queued_ids.length) {
      log.textContent += `  queued: ${res.queued_ids.join(", ")}\n`;
    }
    log.textContent += "\n";
    log.scrollTop = log.scrollHeight;
    refreshJobs();
  } catch (e) {
    log.textContent += `! ${e.message}\n\n`;
  }
});

// --- queue ---------------------------------------------------------------

async function refreshJobs() {
  const tbody = document.querySelector("#jobs-table tbody");
  try {
    const jobs = await jget("/api/jobs?limit=50");
    tbody.innerHTML = jobs.map((j) => `
      <tr>
        <td>${j.id}</td>
        <td><code>${j.workflow}</code></td>
        <td class="status-${j.status}">${j.status}</td>
        <td>${j.retries}/${j.max_retries}</td>
        <td>${j.error ? escapeHtml(j.error) : ""}</td>
        <td>${j.outputs.length}</td>
      </tr>
    `).join("");
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="6">error: ${e.message}</td></tr>`;
  }
}
document.getElementById("refresh-jobs").addEventListener("click", refreshJobs);

// --- gallery -------------------------------------------------------------

async function refreshGallery() {
  const grid = document.getElementById("gallery-grid");
  try {
    const items = await jget("/api/gallery?limit=60");
    grid.innerHTML = items.map((it) => {
      const isVideo = /\.(mp4|webm|webp)$/i.test(it.rel_path);
      const url = `/api/gallery/file?rel=${encodeURIComponent(it.rel_path)}`;
      const media = isVideo
        ? `<video src="${url}" muted loop autoplay></video>`
        : `<img src="${url}" loading="lazy">`;
      return `<div class="thumb">
                ${media}
                <div class="meta" title="${escapeAttr(it.prompt || "")}">
                  ${escapeHtml(it.workflow || it.rel_path)}
                </div>
              </div>`;
    }).join("");
  } catch (e) {
    grid.innerHTML = `<p>error: ${e.message}</p>`;
  }
}
document.getElementById("refresh-gallery").addEventListener("click", refreshGallery);

// --- helpers -------------------------------------------------------------

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
function escapeAttr(s) { return escapeHtml(s); }

// initial load
refreshJobs();
refreshGallery();
