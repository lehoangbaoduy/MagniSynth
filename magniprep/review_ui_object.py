"""Object page of the review app (upload_features_PRD §6.1, UP-FR1-5): an
object's state, structure check and every raw image as thumbnails, each
opening in the existing full-resolution viewer.

Raw strings spliced into the page by review_app._splice_setup_flow, like
review_ui_setup.py. File and folder names are user-controlled once uploads
exist, so every server-supplied value is rendered with textContent; innerHTML
is only ever used to clear a container.
"""

OBJECT_CSS = r"""
.o-head { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.o-head h1 { margin: 0; word-break: break-word; }
.o-state { padding: 2px 10px; border-radius: 999px; font-size: 13px; background: #333a48; color: #e8e8ea; }
.o-state.awaiting_analysis { background: #3d3410; color: #f0c674; }
.o-state.new_images { background: #3d2a10; color: #ffb86c; }
.o-state.analysed { background: #173b22; color: #8fd19e; }
.o-state.incomplete { background: #4a1d1d; color: #ff9b9b; }
.o-level { margin: 18px 0; }
.o-level h2 { font-size: 16px; margin: 0 0 8px; }
.o-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px; }
.o-card { background: #1d2029; border: 1px solid #2c3140; border-radius: 6px; padding: 6px; min-width: 0; }
.o-card.excluded { opacity: 0.55; }
.o-thumb { display: block; width: 100%; padding: 0; border: 0; background: #0e1015; cursor: zoom-in; }
.o-thumb:focus-visible { outline: 2px solid #8fb8ff; outline-offset: 2px; }
.o-thumb img { display: block; width: 100%; aspect-ratio: 4 / 3; object-fit: contain; }
.o-name { font-size: 13px; margin-top: 4px; overflow-wrap: anywhere; }
.o-meta { font-size: 12px; color: #9aa0ad; }
.o-badges { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
.o-badge { font-size: 11px; padding: 1px 6px; border-radius: 4px; background: #2c3140; }
.o-badge.new { background: #3d2a10; color: #ffb86c; }
.o-badge.locked { background: #173b22; color: #8fd19e; }
.o-badge.excluded { background: #3a3a3a; color: #c0c0c0; }
.o-badge.overview { background: #3d3410; color: #f0c674; }
.o-missing { display: flex; align-items: center; justify-content: center; aspect-ratio: 4 / 3;
  color: #9aa0ad; font-size: 12px; }
.o-upload { margin: 12px 0; }
.o-upload-row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
.o-drop { margin-top: 8px; padding: 14px; border: 2px dashed #3a4050; border-radius: 6px; text-align: center; color: #9aa0ad; }
.o-drop.over { border-color: #8fb8ff; color: #e8e8ea; }
.o-queue { list-style: none; padding: 0; margin: 8px 0 0; }
.o-queue li { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 13px; overflow-wrap: anywhere; }
.o-queue progress { width: 140px; }
.o-queue .ok { color: #8fd19e; } .o-queue .bad { color: #ff9b9b; } .o-queue .warn { color: #ffb86c; }
.o-actions { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 6px; }
.o-actions button { font-size: 12px; padding: 2px 8px; }
.o-danger { margin: 18px 0; }
.s-btn.danger { border-color: #8a3a3a; color: #ff9b9b; }
.o-new { margin-top: 10px; }
.o-new input { width: 100%; max-width: 360px; }
.o-banner { background: #2a2414; border: 1px solid #5a4a20; padding: 8px 10px; border-radius: 6px; margin: 10px 0; }
"""

OBJECT_HTML = r"""
<div class="s-screen" id="screen-object" hidden>
  <div class="o-head">
    <button class="s-link" id="objectBack" type="button">&larr; Back to folders</button>
    <h1 id="objectTitle" tabindex="-1"></h1>
    <span class="o-state" id="objectState"></span>
  </div>
  <p class="s-hint" id="objectProblem"></p>
  <div class="o-banner" id="objectBanner" hidden></div>
  <div class="s-error" id="objectError" role="alert"></div>
  <div class="s-panel o-upload" id="objectUpload" hidden>
    <h2>Add images</h2>
    <p class="s-hint">Images you upload may be published in the project's public dataset.</p>
    <div class="o-upload-row">
      <label>Magnification <select id="uploadLevel">
        <option value="5">5x</option><option value="10">10x</option>
        <option value="20">20x</option><option value="40">40x</option></select></label>
      <label>Upload as <select id="uploadRole">
        <option value="image">higher-magnification images</option>
        <option value="overview">the overview (one lowest-magnification image)</option></select></label>
      <label class="s-btn">Choose files…<input type="file" id="uploadFiles" multiple hidden
        accept=".bmp,.tif,.tiff,.jpg,.jpeg,.png"></label>
    </div>
    <div class="o-drop" id="uploadDrop">…or drop image files here</div>
    <ul class="o-queue" id="uploadQueue" aria-live="polite"></ul>
  </div>
  <div id="objectLevels"></div>
  <div class="o-danger">
    <button class="s-btn danger" id="objectDelete" type="button" hidden>Delete object</button>
    <span class="s-hint" id="objectDeleteHint"></span>
  </div>
</div>
"""

NEW_OBJECT_HTML = r"""
<form class="s-panel o-new" id="newObjectForm" hidden>
  <h2>New object</h2>
  <label>Name <input id="newObjectName" maxlength="80" autocomplete="off" required></label>
  <p class="s-hint">Letters, digits, spaces and - _ . ( ) , only. You add the images on the next screen.</p>
  <p class="s-hint">Images you upload may be published in the project's public dataset.</p>
  <div class="s-actions">
    <button class="s-btn primary" type="submit">Create</button>
    <button class="s-link" type="button" id="newObjectCancel">Cancel</button>
  </div>
  <div class="s-error" id="newObjectError" role="alert"></div>
</form>
"""

OBJECT_JS = r"""
// ---- Object page (upload_features_PRD §6.1): raw images of one object ------
// Same wording as the Browse list's state tags (BROWSE_STATE_LABELS), capitalised.
const OBJECT_STATE_LABELS = { incomplete: "Incomplete", awaiting_analysis: "Awaiting analysis",
  analysed: "Analysed", new_images: "Analysed · new images awaiting analysis" };
const THUMB_WIDTH = 320;
const THUMB_RETRY_MS = 2000;  // a busy server answers 503; try once more, then show a placeholder

function retryThenPlaceholder(img) {
  img.onerror = () => {
    if (!img.dataset.retried) {
      img.dataset.retried = "1";
      setTimeout(() => { img.src = img.src + "&retry=1"; }, THUMB_RETRY_MS);
      return;
    }
    img.replaceWith(el("div", { class: "o-missing", text: "Image unavailable" }));
  };
}

function rawImageUrl(objectName, path, extra) {
  return "/images/raw?object=" + encodeURIComponent(objectName) + "&path=" + encodeURIComponent(path) + (extra || "");
}

function formatBytes(n) {
  if (n >= 1048576) return (n / 1048576).toFixed(1) + " MB";
  if (n >= 1024) return Math.round(n / 1024) + " KB";
  return n + " B";
}

function objectBadges(image) {
  const box = el("div", { class: "o-badges" });
  if (image.role === "overview") box.appendChild(el("span", { class: "o-badge overview", text: "overview" }));
  if (image.excluded) box.appendChild(el("span", { class: "o-badge excluded", text: "excluded" }));
  if (image.locked) box.appendChild(el("span", { class: "o-badge locked", text: "analysed",
    title: "Used by analysis results, so it cannot be deleted or renamed" }));
  if (image.is_new) box.appendChild(el("span", { class: "o-badge new", text: "new" }));
  return box;
}

function objectCard(view, level, index) {
  const image = level.images[index];
  const img = el("img", { src: rawImageUrl(view.name, image.path, "&width=" + THUMB_WIDTH), alt: image.name,
    loading: "lazy" });
  retryThenPlaceholder(img);
  const thumb = el("button", { class: "o-thumb", type: "button", "aria-label": "Open " + image.name + " at full size" }, img);
  thumb.onclick = () => openImageModal(
    level.images.map(im => ({ src: rawImageUrl(view.name, im.path), label: im.name })), index);
  const dims = image.width ? image.width + "×" + image.height + " px · " : "";
  const meta = el("div", { class: "o-meta", text: dims + formatBytes(image.size_bytes) });
  const card = el("div", { class: "o-card" + (image.excluded ? " excluded" : "") }, thumb,
    el("div", { class: "o-name", text: image.name }), meta, objectBadges(image));
  if (image.uploaded_by) {
    card.appendChild(el("div", { class: "o-meta", text: "uploaded by " + image.uploaded_by + ", "
      + (image.uploaded_at || "").slice(0, 10) }));
  }
  // Locked images are used by analysis results: no delete or rename is ever offered (PRD §5.2).
  if (view.editable && !image.locked) card.appendChild(imageActions(view, image));
  return card;
}

const CONFIRM_MS = 5000;  // two-step confirm window (same pattern as "Reset all")
const objectUploads = { active: 0 };
let currentObjectName = null;

function twoStep(btn, label, action) {
  btn.textContent = label;
  btn.onclick = () => {
    if (btn.dataset.armed) { delete btn.dataset.armed; action(); return; }
    btn.dataset.armed = "1";
    btn.textContent = "Click again to confirm";
    setTimeout(() => { if (btn.dataset.armed) { delete btn.dataset.armed; btn.textContent = label; } }, CONFIRM_MS);
  };
}

async function objectAction(url, payload) {
  const r = await fetchJson(url, { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload) });
  if (!r.ok) {
    document.getElementById("objectError").textContent = (r.body && r.body.error) || "That change was refused.";
    return null;
  }
  await refreshObject(currentObjectName);
  return r.body;
}

function imageActions(view, image) {
  const box = el("div", { class: "o-actions" });
  const del = el("button", { class: "s-btn", type: "button", "aria-label": "Delete " + image.name });
  twoStep(del, "Delete", () => objectAction("/api/object/delete-image", { object: view.name, path: image.path }));
  box.appendChild(del);
  // Only a leading "!" (the app's own mark) can be removed again.
  if (!image.excluded || image.name.startsWith("!")) {
    box.appendChild(el("button", { class: "s-btn", type: "button",
      text: image.excluded ? "Unmark excluded" : "Mark excluded",
      onclick: () => objectAction("/api/object/exclude",
        { object: view.name, path: image.path, excluded: !image.excluded }) }));
  }
  return box;
}

function configureUpload(view) {
  document.getElementById("objectUpload").hidden = !view.editable;
  const role = document.getElementById("uploadRole");
  const level = document.getElementById("uploadLevel");
  if (!view.levels.length) { role.value = "overview"; level.value = "5"; return; }
  const lowest = view.levels[0].magnification;
  const higher = [10, 20, 40].find(m => m > lowest);
  role.value = "image";
  level.value = String(higher || 40);
}

function configureObjectDelete(view) {
  const btn = document.getElementById("objectDelete");
  const deletable = view.editable && (view.state === "incomplete" || view.state === "awaiting_analysis");
  btn.hidden = !deletable;
  document.getElementById("objectDeleteHint").textContent = deletable
    ? "Moves the whole object to the trash (kept for 30 days)." : "";
  twoStep(btn, "Delete object", async () => {
    const r = await fetchJson("/api/object/delete", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ object: view.name, confirm_name: view.name }) });
    if (!r.ok) { document.getElementById("objectError").textContent = (r.body && r.body.error) || "Not deleted."; return; }
    showSetup();
    browse(setup.listing ? setup.listing.path : "");
  });
}

function uploadOne(objectName, file, level, role, onProgress) {
  return new Promise(resolve => {
    const xhr = new XMLHttpRequest();
    const query = new URLSearchParams({ object: objectName, level: level, role: role, filename: file.name });
    xhr.open("POST", "/api/upload?" + query.toString());
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = e => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    xhr.onload = () => {
      let body = null;
      try { body = JSON.parse(xhr.responseText); } catch (e) { body = null; }
      resolve({ status: xhr.status, body: body });
    };
    xhr.onerror = () => resolve({ status: 0, body: { error: "the upload was interrupted (network error)" } });
    xhr.send(file);
  });
}

// One file at a time per tab (PRD UP-NFR3a): a slow link never splits its bandwidth over stalled streams.
async function uploadFiles(files) {
  const name = currentObjectName;
  const level = document.getElementById("uploadLevel").value;
  const role = document.getElementById("uploadRole").value;
  const queue = document.getElementById("uploadQueue");
  objectUploads.active += 1;
  try {
    for (const file of files) {
      const bar = el("progress", { max: "1", value: "0" });
      const note = el("span", { text: "uploading…" });
      queue.appendChild(el("li", {}, el("span", { text: file.name }), bar, note));
      const r = await uploadOne(name, file, level, role, fraction => { bar.value = fraction; });
      bar.value = 1;
      if (r.status === 201) {
        note.className = r.body.warning ? "warn" : "ok";
        note.textContent = r.body.warning ? "uploaded — " + r.body.warning : "uploaded";
      } else {
        note.className = "bad";
        note.textContent = (r.body && r.body.error) || ("failed (" + r.status + ")");
      }
    }
  } finally {
    objectUploads.active -= 1;
  }
  await refreshObject(name);
}

async function refreshObject(name) {
  const r = await fetchJson("/api/object?name=" + encodeURIComponent(name));
  if (r.ok) renderObject(r.body);
}

function openNewObject() {
  const form = document.getElementById("newObjectForm");
  form.hidden = false;
  document.getElementById("newObjectError").textContent = "";
  document.getElementById("newObjectName").focus();
}

async function submitNewObject(e) {
  e.preventDefault();
  const input = document.getElementById("newObjectName");
  const r = await fetchJson("/api/object/create", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: input.value.trim() }) });
  if (!r.ok) {
    document.getElementById("newObjectError").textContent = (r.body && r.body.error) || "Could not create the object.";
    return;
  }
  document.getElementById("newObjectForm").hidden = true;
  input.value = "";
  openObject(r.body.name);
}

function wireObjectBuilder() {
  document.getElementById("uploadFiles").onchange = e => { uploadFiles([...e.target.files]); e.target.value = ""; };
  const drop = document.getElementById("uploadDrop");
  drop.ondragover = e => { e.preventDefault(); drop.classList.add("over"); };
  drop.ondragleave = () => drop.classList.remove("over");
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove("over"); uploadFiles([...e.dataTransfer.files]); };
  window.addEventListener("beforeunload", e => {
    if (objectUploads.active) { e.preventDefault(); e.returnValue = ""; }
  });
  document.getElementById("newObjectBtn").onclick = openNewObject;
  document.getElementById("newObjectCancel").onclick = () => { document.getElementById("newObjectForm").hidden = true; };
  document.getElementById("newObjectForm").onsubmit = submitNewObject;
}
wireObjectBuilder();

function renderObject(view) {
  // Only top-level objects under the data root can be changed (PRD §5.3).
  view.editable = !view.name.includes("/");
  configureUpload(view);
  configureObjectDelete(view);
  document.getElementById("objectTitle").textContent = view.name;
  const stateEl = document.getElementById("objectState");
  stateEl.className = "o-state " + view.state;
  stateEl.textContent = OBJECT_STATE_LABELS[view.state] || view.state;
  document.getElementById("objectProblem").textContent = view.first_problem || "";
  const banner = document.getElementById("objectBanner");
  banner.hidden = view.state !== "new_images";
  banner.textContent = view.state === "new_images"
    ? view.new_count + " new image(s) awaiting analysis. Images that were already analysed are not re-checked against the new ones."
    : "";
  const levels = document.getElementById("objectLevels");
  levels.innerHTML = "";
  if (!view.levels.length) levels.appendChild(el("p", { class: "s-empty", text: "No images in this object yet." }));
  for (const level of view.levels) {
    const grid = el("div", { class: "o-grid" });
    level.images.forEach((_, i) => grid.appendChild(objectCard(view, level, i)));
    const count = level.images.length + (level.images.length === 1 ? " image" : " images");
    levels.appendChild(el("section", { class: "o-level" },
      el("h2", { text: level.magnification + "x · " + count }), grid));
  }
}

async function openObject(name) {
  currentObjectName = name;
  document.getElementById("uploadQueue").innerHTML = "";
  showScreen("object");
  document.getElementById("objectError").textContent = "";
  document.getElementById("objectLevels").innerHTML = "";
  document.getElementById("objectTitle").textContent = name;
  // Re-list the folders: creating, uploading or deleting here changes what Browse shows.
  document.getElementById("objectBack").onclick = () => { showSetup(); if (setup.listing) browse(setup.listing.path); };
  const r = await fetchJson("/api/object?name=" + encodeURIComponent(name));
  if (!r.ok) {
    document.getElementById("objectError").textContent = (r.body && r.body.error) || "Could not open this object.";
    return;
  }
  renderObject(r.body);
  document.getElementById("objectTitle").focus();  // keyboard/screen-reader users land on the new screen
}
"""
