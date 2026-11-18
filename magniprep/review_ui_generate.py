"""Generate page of the review app (GAN-FR41-47, local only): pick an input (an object's image or
an imported file), place one field-of-view box, run a generation, compare input / bicubic /
GAN side by side with synchronised zoom and pan, download, and browse past generations.

Raw strings spliced into the page by review_app._splice_setup_flow, like review_ui_object.py.
Server-supplied values (file, object and model names, warnings) are rendered with
textContent only; innerHTML is used only to clear a container. Every view of a generated
image carries a visible "GAN-generated" badge.
"""

GENERATE_CSS = r"""
.g-synthetic { background: #3d2a10; color: #ffcf8a; border-radius: 6px; padding: 8px 12px; font-size: 13px; }
.g-warning { background: #4a3a10; color: #ffd36b; border-radius: 6px; padding: 8px 12px; margin: 8px 0; }
.g-row { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 6px 0; }
.g-row input[type=number] { width: 7em; }
.g-stage { position: relative; display: inline-block; max-width: 100%; margin: 8px 0; user-select: none;
  touch-action: none; }
.g-stage img { display: block; width: min(100%, 900px); height: auto; }
.g-box { position: absolute; border: 2px solid #8fb8ff; background: rgba(143, 184, 255, 0.15); cursor: move;
  box-sizing: border-box; }
.g-box:focus-visible { outline: 2px solid #fff; }
.g-compare { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; }
.g-panel h3 { font-size: 13px; margin: 0 0 4px; color: #c8c8cc; }
.g-view { position: relative; overflow: hidden; background: #0e1015; aspect-ratio: 4 / 3; cursor: grab;
  touch-action: none; }
.g-view img { position: absolute; left: 0; top: 0; width: 100%; transform-origin: 0 0; image-rendering: pixelated; }
.g-badge { position: absolute; right: 6px; top: 6px; z-index: 2; background: #b3261e; color: #fff; font-weight: 600;
  font-size: 12px; padding: 2px 8px; border-radius: 4px; pointer-events: none; }
.g-downloads { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-top: 8px; }
.g-downloads a { color: #8fb8ff; }
.g-history { list-style: none; padding: 0; display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 10px; }
.g-history li { position: relative; background: #1d2029; border: 1px solid #2c3140; border-radius: 6px; padding: 6px; }
.g-history img { display: block; width: 100%; aspect-ratio: 4 / 3; object-fit: contain; background: #0e1015; }
.g-actions { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
"""

GENERATE_HTML = r"""
<div class="s-screen" id="screen-generate" hidden>
  <div class="o-head">
    <button class="s-link" id="genBack" type="button">&larr; Back</button>
    <h1 id="genTitle" tabindex="-1">Generate a higher magnification</h1>
  </div>
  <p class="g-synthetic">Generated images are <strong>synthetic</strong>: a model's prediction of what a higher
    magnification could look like, not a capture of the specimen. They are stored apart from your data and never
    used for analysis, labels or exports.</p>
  <div class="s-error" id="genError" role="alert"></div>
  <div class="s-panel" id="genNotInstalled" hidden>
    <h2>Generation not installed</h2>
    <p class="s-hint" id="genNotInstalledText"></p>
  </div>
  <div class="s-panel" id="genImport" hidden>
    <h2>Import an image</h2>
    <div class="g-row">
      <label>Taken at <select id="genImportMag">
        <option value="">(from the file name)</option><option value="5">5x</option>
        <option value="10">10x</option><option value="20">20x</option></select></label>
      <label class="s-btn">Choose a file…<input type="file" id="genImportFile" hidden
        accept=".bmp,.tif,.tiff,.jpg,.jpeg,.png"></label>
      <span class="s-hint" id="genImportStatus" aria-live="polite"></span>
    </div>
    <ul class="s-list" id="genImportList"></ul>
  </div>
  <div class="g-warning" id="genWarning" role="status" hidden></div>
  <div class="s-panel" id="genSetup" hidden>
    <h2 id="genInputName"></h2>
    <div class="g-row">
      <label>Target <select id="genTo"></select></label>
      <label>Model <select id="genModel"></select></label>
    </div>
    <p class="s-hint" id="genModelInfo"></p>
    <p class="s-hint">Drag the box (or use the arrow keys on it) to choose the field of view. It is the area one
      higher-magnification capture covers, and always stays inside the image.</p>
    <div class="g-stage" id="genStage">
      <img id="genSource" alt="input image">
      <div class="g-box" id="genBox" tabindex="0" role="group" aria-label="field of view box"></div>
    </div>
    <div class="g-row">
      <label>x <input type="number" id="genX" min="0" step="1"></label>
      <label>y <input type="number" id="genY" min="0" step="1"></label>
      <span class="s-hint" id="genBoxSize"></span>
      <button class="s-btn primary" id="genStart" type="button">Generate</button>
    </div>
  </div>
  <div class="s-panel" id="genProgress" hidden>
    <progress id="genBar" max="1" value="0"></progress>
    <span id="genProgressText" aria-live="polite"></span>
    <button class="s-btn" id="genCancel" type="button">Cancel</button>
  </div>
  <div class="s-panel" id="genResult" hidden>
    <h2>Result <span class="s-hint">(scroll to zoom, drag to pan; all panels move together. Views are JPEG at
      full resolution; downloads are lossless.)</span></h2>
    <div class="g-compare" id="genCompare"></div>
    <div class="g-downloads" id="genDownloads"></div>
  </div>
  <div class="s-panel">
    <h2>Past generations</h2>
    <ul class="g-history" id="genHistory"></ul>
  </div>
</div>
"""

GENERATE_JS = r"""
// ---- Generate page (GAN-FR41-47) -------------------------------------------
SCREENS.push("generate");
const gen = { input: null, models: [], options: [], box: { x: 0, y: 0, w: 0, h: 0 }, frame: [5120, 3840],
  job: null, poll: null, pollId: 0, fits: false, view: { s: 1, x: 0, y: 0 }, back: null };
const GEN_THUMB = 1600;
const GEN_PREVIEW_WIDTH = 320;

function genEl(id) { return document.getElementById(id); }
function genError(text) { genEl("genError").textContent = text || ""; }

async function genLoadModels() {
  const r = await fetchJson("/api/generate/models");
  if (r.status === 503 || !r.ok) {
    genEl("genNotInstalled").hidden = false;
    genEl("genNotInstalledText").textContent = (r.body && r.body.error) || "Generation is not available.";
    return false;
  }
  genEl("genNotInstalled").hidden = true;
  gen.models = r.body.models;
  gen.frame = r.body.frame;           // the server's camera frame: the box the page draws is the box it checks
  return true;
}

// Every (target, model, mode) this input can use: direct models trained for from->to, or a
// x2 model trained for both hops of a x4 transition (GAN-FR43).
function genOptions(fromMag) {
  const has = (m, a, b) => m.transitions.some(t => t[0] === a && t[1] === b);
  const out = [];
  for (const m of gen.models) {
    for (const t of m.transitions) {
      if (t[0] === fromMag && t[1] / t[0] === m.scale) out.push({ to: t[1], model: m, mode: "direct" });
    }
    if (m.scale === 2 && has(m, fromMag, fromMag * 2) && has(m, fromMag * 2, fromMag * 4)) {
      out.push({ to: fromMag * 4, model: m, mode: "chain" });
    }
  }
  return out;
}

function genModelLabel(o) {
  const tags = [o.model.layers.join("+")];
  if (o.mode === "chain") tags.push("x2 twice");
  if (o.model.fast) tags.push("fast");
  return o.model.model_id + " (" + tags.join(", ") + ")";
}

function genFillTargets() {
  const to = genEl("genTo");
  to.innerHTML = "";
  gen.options = genOptions(gen.input.mag);
  const targets = [...new Set(gen.options.map(o => o.to))].sort((a, b) => a - b);
  for (const t of targets) to.appendChild(el("option", { value: String(t), text: gen.input.mag + "x → " + t + "x" }));
  if (!targets.length) {
    genError("No installed model for " + gen.input.mag + "x→…");
    gen.fits = false;
    genEl("genStart").disabled = true;
    return;
  }
  to.onchange = genFillModels;
  genFillModels();
}

function genFillModels() {
  const to = Number(genEl("genTo").value);
  const select = genEl("genModel");
  select.innerHTML = "";
  gen.options.filter(o => o.to === to).forEach((o, i) =>
    select.appendChild(el("option", { value: String(gen.options.indexOf(o)), text: genModelLabel(o) })));
  select.onchange = genModelChanged;
  genModelChanged();
}

function genModelChanged() {
  const o = gen.options[Number(genEl("genModel").value)];
  if (!o) return;
  const metrics = Object.entries(o.model.metrics || {}).map(([k, v]) => k + " " + v).join(", ");
  genEl("genModelInfo").textContent = "Layers " + o.model.layers.join(", ")
    + (metrics ? " · held-out: " + metrics : " · no held-out metrics recorded");
  const ratio = o.to / gen.input.mag;
  gen.box.w = Math.floor(gen.frame[0] / ratio);
  gen.box.h = Math.floor(gen.frame[1] / ratio);
  const fits = gen.input.width >= gen.box.w && gen.input.height >= gen.box.h;
  gen.fits = fits;
  genEl("genStart").disabled = !fits || !!gen.poll;
  genEl("genBoxSize").textContent = fits
    ? "box " + gen.box.w + "×" + gen.box.h + " px → output " + gen.box.w * ratio + "×" + gen.box.h * ratio + " px"
    : "This image (" + gen.input.width + "×" + gen.input.height + ") is smaller than one "
      + gen.box.w + "×" + gen.box.h + " field of view; it cannot be used for this target.";
  genMoveBox(gen.box.x, gen.box.y);
}

function genMoveBox(x, y) {
  const maxX = Math.max(0, gen.input.width - gen.box.w), maxY = Math.max(0, gen.input.height - gen.box.h);
  gen.box.x = Math.min(maxX, Math.max(0, Math.round(x) || 0));
  gen.box.y = Math.min(maxY, Math.max(0, Math.round(y) || 0));
  genEl("genX").value = gen.box.x; genEl("genX").max = maxX;
  genEl("genY").value = gen.box.y; genEl("genY").max = maxY;
  const img = genEl("genSource");
  const k = img.clientWidth / gen.input.width || 0;
  const box = genEl("genBox");
  box.style.left = gen.box.x * k + "px"; box.style.top = gen.box.y * k + "px";
  box.style.width = Math.min(gen.box.w, gen.input.width) * k + "px";
  box.style.height = Math.min(gen.box.h, gen.input.height) * k + "px";
}

function genWireBox() {
  const box = genEl("genBox"), img = genEl("genSource");
  let drag = null;
  box.onpointerdown = e => {
    drag = { px: e.clientX, py: e.clientY, x: gen.box.x, y: gen.box.y };
    box.setPointerCapture(e.pointerId);
  };
  box.onpointermove = e => {
    if (!drag) return;
    const k = gen.input.width / img.clientWidth;
    genMoveBox(drag.x + (e.clientX - drag.px) * k, drag.y + (e.clientY - drag.py) * k);
  };
  box.onpointerup = box.onpointercancel = () => { drag = null; };
  box.onkeydown = e => {
    const step = e.shiftKey ? 256 : 32;
    const moves = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    if (!moves[e.key]) return;
    e.preventDefault();
    genMoveBox(gen.box.x + moves[e.key][0], gen.box.y + moves[e.key][1]);
  };
  genEl("genX").onchange = () => genMoveBox(Number(genEl("genX").value), gen.box.y);
  genEl("genY").onchange = () => genMoveBox(gen.box.x, Number(genEl("genY").value));
  img.onload = () => genMoveBox(gen.box.x, gen.box.y);
  window.addEventListener("resize", () => { if (gen.input && gen.input.width) genMoveBox(gen.box.x, gen.box.y); });
}

function genGroup() { return (gen.input && gen.input.object) || "_imports"; }

function genLeave() { genStopPoll(); gen.input = null; gen.back(); }

async function genShowInput(input) {
  gen.input = input;
  genEl("genSetup").hidden = false;
  genEl("genResult").hidden = true;
  genEl("genInputName").textContent = input.label + " · " + input.mag + "x · " + input.width + "×"
    + input.height + " px";
  const warning = genEl("genWarning");
  warning.hidden = !input.warning;
  warning.textContent = input.warning || "";
  genEl("genSource").src = input.src;
  gen.box.x = Math.floor(input.width / 2); gen.box.y = Math.floor(input.height / 2);
  genFillTargets();
  genMoveBox(gen.box.x - gen.box.w / 2, gen.box.y - gen.box.h / 2);
  await genLoadHistory();
}

// Entry points: an object's image, or the import panel (GAN-FR41 a/b).
async function openGenerate(source) {
  showScreen("generate");
  genError("");
  genEl("genWarning").hidden = true;
  genEl("genSetup").hidden = true;
  genEl("genResult").hidden = true;
  genEl("genProgress").hidden = true;
  genEl("genImport").hidden = !!source;
  genEl("genHistory").innerHTML = "";
  gen.back = source ? () => openObject(source.object) : showSetup;
  genEl("genBack").onclick = genLeave;
  genEl("genTitle").focus();
  if (!(await genLoadModels())) { genEl("genImport").hidden = true; return; }
  if (source) {
    await genShowInput({ object: source.object, path: source.path, mag: source.mag, width: source.width,
      height: source.height, label: source.object + " / " + source.name,
      src: "/images/raw?object=" + encodeURIComponent(source.object) + "&path=" + encodeURIComponent(source.path) });
  } else {
    gen.input = null;
    await genListImports();
  }
}

async function genListImports() {
  const list = genEl("genImportList");
  list.innerHTML = "";
  const r = await fetchJson("/api/generate/imports");
  if (!r.ok) return;
  for (const item of r.body.imports) {
    const btn = el("button", { class: "s-link", type: "button",
      text: item.original_name + " · " + item.mag + "x · " + (item.created_at || "").slice(0, 10) });
    btn.onclick = () => genUseImport(item);
    list.appendChild(el("li", {}, btn));
  }
}

function genUseImport(item, warning) {
  return genShowInput({ import_id: item.import_id, object: null, mag: item.mag, width: item.width,
    height: item.height, label: "Imported: " + (item.original_name || "file"),
    warning: warning || (item.conversion ? "Converted (" + item.conversion + "): the model was trained on 8-bit grayscale images." : null),
    src: "/images/generated?id=" + encodeURIComponent(item.import_id) + "&kind=input&width=" + GEN_THUMB });
}

async function genImportFile(file) {
  const status = genEl("genImportStatus");
  status.textContent = "Uploading " + file.name + "…";
  genError("");
  const mag = genEl("genImportMag").value;
  const url = "/api/generate/import?filename=" + encodeURIComponent(file.name) + (mag ? "&mag=" + mag : "");
  const r = await fetchJson(url, { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file });
  if (!r.ok) {
    status.textContent = "";
    genError((r.body && r.body.error) || "The import failed.");
    return;
  }
  status.textContent = "Imported.";
  await genListImports();
  await genUseImport({ ...r.body, original_name: file.name }, r.body.warning);
}

async function genStart() {
  const o = gen.options[Number(genEl("genModel").value)];
  if (!o) return;
  genError("");
  const source = gen.input.import_id ? { import_id: gen.input.import_id } : { object: gen.input.object, path: gen.input.path };
  const r = await fetchJson("/api/generate/start", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ source, from_mag: gen.input.mag, to_mag: o.to, model_id: o.model.model_id, mode: o.mode,
      box: { x: gen.box.x, y: gen.box.y } }) });
  if (!r.ok) {
    genError((r.body && r.body.error) || "Could not start the generation.");
    if (r.status === 409 && r.body && r.body.job_id) genFollow(r.body.job_id);
    return;
  }
  genFollow(r.body.job_id);
}

// A poll loop stops when its id is no longer current, even if a request was in flight (review C3).
function genStopPoll() { gen.pollId++; if (gen.poll) { clearTimeout(gen.poll); } gen.poll = null; }

function genFmt(seconds) {
  if (seconds === null || seconds === undefined) return "…";
  const s = Math.round(seconds);
  return s >= 60 ? Math.floor(s / 60) + " min " + (s % 60) + " s" : s + " s";
}

function genFollow(jobId) {
  genStopPoll();
  const myPoll = gen.pollId;
  gen.job = jobId;
  genEl("genProgress").hidden = false;
  genEl("genStart").disabled = true;
  genEl("genCancel").disabled = false;
  genEl("genCancel").onclick = async () => {
    genEl("genCancel").disabled = true;
    await fetchJson("/api/generate/cancel", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ job_id: jobId }) });
  };
  const tick = async () => {
    const r = await fetchJson("/api/generate/status?job_id=" + encodeURIComponent(jobId));
    if (myPoll !== gen.pollId) return;
    if (!r.ok) { genError((r.body && r.body.error) || "Lost track of the generation."); genFinished(); return; }
    const s = r.body;
    genEl("genBar").max = Math.max(1, s.tiles_total);
    genEl("genBar").value = s.tiles_done;
    genEl("genProgressText").textContent = "tiles " + s.tiles_done + " / " + (s.tiles_total || "?")
      + " · elapsed " + genFmt(s.elapsed_s) + (s.state === "running" ? " · about " + genFmt(s.eta_s) + " left" : "");
    if (s.state === "running") { gen.poll = setTimeout(tick, 700); return; }
    genFinished();
    if (s.state === "done") { await genShowResult(s.generation_id, genGroup()); await genLoadHistory(); }
    else if (s.state === "cancelled") genEl("genProgressText").textContent = "Cancelled.";
    else genError("The generation failed: " + (s.error || "unknown error"));
  };
  tick();
}

function genFinished() {
  genStopPoll();
  genEl("genCancel").disabled = true;
  genEl("genStart").disabled = !gen.fits;
}

// Native resolution (full=1) so zooming shows the model's real pixels, not a downscaled copy
// (review C2); the views are JPEG, the downloads are lossless.
function genImageUrl(id, kind, width) {
  return "/images/generated?id=" + encodeURIComponent(id) + "&kind=" + kind + (width ? "&width=" + width : "&full=1");
}

// Input region, bicubic and GAN output side by side; one zoom/pan state drives all three (GAN-FR46).
async function genShowResult(id, group) {
  const r = await fetchJson("/api/generate/list?object=" + encodeURIComponent(group));
  const meta = r.ok ? r.body.generations.find(g => g.id === id) : null;
  const compare = genEl("genCompare");
  compare.innerHTML = "";
  gen.view = { s: 1, x: 0, y: 0 };
  const panels = [["input", "Input region (" + (meta ? meta.from_mag : "?") + "x)", false],
    ["bicubic", "Bicubic (baseline)", false], ["output", "GAN output (" + (meta ? meta.to_mag : "?") + "x)", true]];
  for (const [kind, title, isGan] of panels) {
    const img = el("img", { src: genImageUrl(id, kind), alt: title, draggable: "false" });
    const view = el("div", { class: "g-view" }, img);
    if (isGan) view.appendChild(el("span", { class: "g-badge", text: "GAN-generated · synthetic" }));
    compare.appendChild(el("div", { class: "g-panel" }, el("h3", { text: title }), view));
    genWireView(view);
  }
  genApplyView();
  const dl = genEl("genDownloads");
  dl.innerHTML = "";
  const link = (fmt, clean, text) => el("a", { href: "/api/generate/download?id=" + encodeURIComponent(id)
    + "&format=" + fmt + "&clean=" + clean, text: text, download: "" });
  dl.appendChild(el("span", { text: "Download (labelled “GAN-generated”):" }));
  dl.appendChild(link("tif", "0", "TIFF"));
  dl.appendChild(link("png", "0", "PNG"));
  const clean = el("details", {}, el("summary", { text: "Clean copy (no burned-in label; still marked synthetic in its metadata)" }),
    link("tif", "1", "TIFF"), el("span", { text: " " }), link("png", "1", "PNG"));
  dl.appendChild(clean);
  if (meta) {
    dl.appendChild(el("span", { class: "s-hint", text: meta.model_id + " · box " + meta.box.x + "," + meta.box.y
      + " · " + meta.mode + (meta.conversion ? " · input converted (" + meta.conversion + ")" : "") }));
  }
  genEl("genResult").hidden = false;
}

function genApplyView() {
  for (const img of document.querySelectorAll("#genCompare .g-view img")) {
    img.style.transform = "translate(" + gen.view.x + "px," + gen.view.y + "px) scale(" + gen.view.s + ")";
  }
}

function genWireView(view) {
  let drag = null;
  view.onwheel = e => {
    e.preventDefault();
    const rect = view.getBoundingClientRect();
    const cx = e.clientX - rect.left, cy = e.clientY - rect.top;
    const s = Math.min(32, Math.max(1, gen.view.s * (e.deltaY < 0 ? 1.25 : 0.8)));
    gen.view.x = cx - (cx - gen.view.x) * s / gen.view.s;
    gen.view.y = cy - (cy - gen.view.y) * s / gen.view.s;
    gen.view.s = s;
    if (s === 1) { gen.view.x = 0; gen.view.y = 0; }
    genApplyView();
  };
  view.onpointerdown = e => { drag = { px: e.clientX, py: e.clientY, x: gen.view.x, y: gen.view.y };
    view.setPointerCapture(e.pointerId); };
  view.onpointermove = e => {
    if (!drag) return;
    gen.view.x = drag.x + e.clientX - drag.px; gen.view.y = drag.y + e.clientY - drag.py;
    genApplyView();
  };
  view.onpointerup = view.onpointercancel = () => { drag = null; };
}

function genHistoryItem(g, onChange) {
  const img = el("img", { src: genImageUrl(g.id, "preview", GEN_PREVIEW_WIDTH), alt: "generated preview",
    loading: "lazy" });
  const view = el("button", { class: "s-btn", type: "button", text: "View" });
  view.onclick = async () => {
    // Always switch to the Generate screen (review C1); from another page, show only the result.
    const onPage = !genEl("screen-generate").hidden && gen.input && genGroup() === g.group;
    if (!onPage) {
      genStopPoll();
      showScreen("generate");
      genError("");
      for (const id of ["genSetup", "genImport", "genProgress", "genWarning", "genNotInstalled"]) genEl(id).hidden = true;
      gen.input = null;
      gen.back = g.object ? () => openObject(g.object) : showSetup;
      genEl("genBack").onclick = genLeave;
      genEl("genHistory").innerHTML = "";
    }
    await genShowResult(g.id, g.group);
    genEl("genResult").scrollIntoView();
  };
  const del = el("button", { class: "s-btn danger", type: "button" });
  twoStep(del, "Delete", async () => {
    const r = await fetchJson("/api/generate/delete", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: g.id }) });
    if (r.ok) onChange(); else genError((r.body && r.body.error) || "Could not delete.");
  });
  const download = el("a", { href: "/api/generate/download?id=" + encodeURIComponent(g.id) + "&format=tif&clean=0",
    text: "Download", download: "" });
  return el("li", {}, el("span", { class: "g-badge", text: "GAN" }), img,
    el("div", { class: "o-meta", text: g.from_mag + "x→" + g.to_mag + "x · " + g.model_id }),
    el("div", { class: "o-meta", text: "box " + g.box.x + "," + g.box.y + " · " + (g.created_at || "").replace("T", " ").slice(0, 16) }),
    el("div", { class: "g-actions" }, view, download, del));
}

async function genLoadHistory() {
  const list = genEl("genHistory");
  list.innerHTML = "";
  if (!gen.input) return;
  const r = await fetchJson("/api/generate/list?object=" + encodeURIComponent(genGroup()));
  if (!r.ok) return;
  if (!r.body.generations.length) list.appendChild(el("li", { class: "s-empty", text: "None yet." }));
  for (const g of r.body.generations) list.appendChild(genHistoryItem(g, genLoadHistory));
}

// Object page: a Generate button on each image below the top level, and the object's history (GAN-FR47).
const genBaseObjectCard = objectCard;
objectCard = function (view, level, index) {
  const card = genBaseObjectCard(view, level, index);
  const image = level.images[index];
  if (level.magnification < 40 && image.width) {
    const btn = el("button", { class: "s-btn local-only", type: "button", text: "Generate…" });
    btn.onclick = () => openGenerate({ object: view.name, path: image.path, name: image.name,
      mag: level.magnification, width: image.width, height: image.height });
    card.appendChild(btn);
  }
  return card;
};

const genBaseRenderObject = renderObject;
renderObject = function (view) {
  genBaseRenderObject(view);
  const old = genEl("objectGenerations");
  if (old) old.remove();
  const section = el("section", { class: "o-level local-only", id: "objectGenerations" });
  genEl("objectLevels").after(section);
  const load = async () => {
    const r = await fetchJson("/api/generate/list?object=" + encodeURIComponent(view.name));
    section.innerHTML = "";
    if (!r.ok || !r.body.generations.length) return;
    section.appendChild(el("h2", { text: "Generated images (synthetic) · " + r.body.generations.length }));
    const list = el("ul", { class: "g-history" });
    for (const g of r.body.generations) list.appendChild(genHistoryItem(g, load));
    section.appendChild(list);
  };
  load();
};

function genWire() {
  genWireBox();
  genEl("genStart").onclick = genStart;
  genEl("genImportFile").onchange = e => { if (e.target.files[0]) genImportFile(e.target.files[0]); e.target.value = ""; };
  const entry = el("button", { class: "s-btn local-only", id: "genFromFileBtn", type: "button", text: "Generate from a file…" });
  entry.onclick = () => openGenerate(null);
  genEl("newObjectBtn").after(entry);
}
genWire();
"""
