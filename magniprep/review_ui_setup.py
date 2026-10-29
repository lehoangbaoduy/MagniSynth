"""Landing-flow UI for the review app (spec MAGNI-DOM-008/009, Units S and T).

Kept apart from review_app.py (whose page is one big non-raw string) so the
CSS/HTML/JS here are raw strings with no escape surprises. review_app splices
them in: SETUP_CSS before </style>, SETUP_HTML before the workspace markup,
SETUP_JS before the app's final startup call.

Screens: setup (choose folders + structure check) -> confirm (how many
DISTINCT objects) -> running (spinner + progress) -> workspace (per-object
tabs over the existing review cards). Every server-supplied string reaches
the page through textContent, never innerHTML.
"""
from magniprep.review_ui_object import NEW_OBJECT_HTML

SETUP_CSS = r"""
  [hidden] { display: none !important; }
  .s-screen { max-width: 1180px; margin: 0 auto; }
  .s-screen h1 { font-size: 1.35rem; letter-spacing: -0.01em; margin: 0 0 .35rem; }
  .s-lede { color: #9a9ca3; font-size: .9rem; margin: 0 0 1.25rem; max-width: 68ch; line-height: 1.5; }
  .s-grid { display: grid; grid-template-columns: minmax(260px, 340px) 1fr; gap: 1.25rem; align-items: start; }
  .s-grid > div { min-width: 0; }
  @media (max-width: 820px) { .s-grid { grid-template-columns: minmax(0, 1fr); } }
  .s-panel { background: #1c1e23; border: 1px solid #2c2f36; border-radius: 10px; padding: 1rem 1.1rem; }
  .s-panel + .s-panel { margin-top: 1rem; }
  .s-panel h2 { font-size: .72rem; text-transform: uppercase; letter-spacing: .09em; color: #8d90a0;
    margin: 0 0 .75rem; font-weight: 600; }
  .s-btn { background: #24262c; border: 1px solid #3a3d44; color: #d6d6da; padding: .4rem .85rem;
    border-radius: 6px; cursor: pointer; font: inherit; font-size: .85rem; }
  .s-btn:hover:not(:disabled) { background: #2c2f37; border-color: #4a4e58; }
  .s-btn:focus-visible, .s-link:focus-visible, .tab:focus-visible { outline: 2px solid #7f9bff; outline-offset: 2px; }
  .s-btn.primary { background: #3a5bd0; border-color: #3a5bd0; color: #fff; }
  .s-btn.primary:hover:not(:disabled) { background: #4a6be0; }
  .s-btn:disabled { opacity: .45; cursor: default; }
  .s-link { background: none; border: 0; color: #8fa6ff; cursor: pointer; padding: 0; font: inherit; }
  .s-link:hover { text-decoration: underline; }
  .s-actions { display: flex; gap: .6rem; align-items: center; flex-wrap: wrap; margin-top: 1rem; }
  .s-hint { color: #9a9ca3; font-size: .82rem; }
  .s-error { color: #f2a08b; font-size: .85rem; }

  .s-crumbs { display: flex; flex-wrap: wrap; gap: .25rem; align-items: center; font-size: .85rem; margin-bottom: .7rem; }
  .s-crumbs .sep { color: #5d6070; }
  .s-list { list-style: none; margin: 0; padding: 0; border: 1px solid #2c2f36; border-radius: 8px;
    max-height: 320px; overflow-y: auto; }
  .s-list li { display: flex; align-items: center; gap: .6rem; padding: .45rem .7rem; border-bottom: 1px solid #262930; }
  .s-list li:last-child { border-bottom: 0; }
  .s-list .name { flex: 1; min-width: 0; overflow-wrap: anywhere; text-align: left; }
  .s-empty { color: #7d8090; font-size: .85rem; padding: .8rem .2rem; }
  .s-tag { font-size: .68rem; padding: .05rem .45rem; border-radius: 999px; white-space: nowrap; }
  .s-tag.object { background: #1e3a30; color: #7fd6a6; }
  .s-tag.done { background: #263049; color: #9db4ff; }

  .s-chosen { list-style: none; margin: 0; padding: 0; display: grid; gap: .6rem; }
  .s-chip { border: 1px solid #2f323a; border-radius: 8px; background: #181a1f; }
  .s-chip.error { border-color: #6b3a32; }
  .s-chip-head { display: flex; align-items: center; gap: .6rem; padding: .55rem .75rem; flex-wrap: wrap; }
  .s-chip-head .name { font-weight: 600; flex: 1; min-width: 8rem; overflow-wrap: anywhere; }
  .s-status { font-size: .78rem; padding: .1rem .55rem; border-radius: 999px; white-space: nowrap; }
  .s-status.ok { background: #1e3a30; color: #7fd6a6; }
  .s-status.warn { background: #402f1e; color: #e0b878; }
  .s-status.bad { background: #40241e; color: #f2a08b; }
  .s-status.wait { background: #24262c; color: #9a9ca3; }
  .s-chip-body { padding: .2rem .9rem .85rem; border-top: 1px solid #262930; }
  .s-problems { list-style: none; margin: .7rem 0 .2rem; padding: 0; display: grid; gap: .35rem; font-size: .84rem; }
  .s-problems li { padding-left: .9rem; position: relative; line-height: 1.4; }
  .s-problems li::before { content: ""; position: absolute; left: 0; top: .5em; width: .45rem; height: .45rem; border-radius: 50%; }
  .s-problems .error::before { background: #e5745c; }
  .s-problems .warning::before { background: #d8b04f; }
  .s-problems .info::before { background: #6f86d6; }

  .s-tree { list-style: none; margin: .5rem 0 0; padding: 0; font: .82rem/1.55 ui-monospace, SFMono-Regular, Menlo, monospace; }
  .s-tree ul { list-style: none; margin: 0; padding-left: 1.15rem; border-left: 1px solid #30333b; margin-left: .35rem; }
  .s-tree li { padding: 0; }
  .s-node { display: flex; gap: .55rem; align-items: baseline; flex-wrap: wrap; }
  .s-node .label { overflow-wrap: anywhere; }
  .s-node .role { font: .68rem system-ui, sans-serif; letter-spacing: .03em; padding: 0 .4rem; border-radius: 4px; }
  .s-node.dir > .label::after { content: "/"; color: #6a6e7c; }
  .role-low_mag > .label { color: #f0c674; }
  .role-low_mag > .role { background: #3f3420; color: #f0c674; }
  .role-high_mag > .label { color: #8fb8ff; }
  .role-high_mag > .role { background: #22314f; color: #8fb8ff; }
  .role-excluded > .label { color: #7d8090; text-decoration: line-through; }
  .role-excluded > .role { background: #2a2c33; color: #8d90a0; }
  .role-ignored > .label { color: #6f7280; font-style: italic; }
  .role-ignored > .role { background: #24262c; color: #8d90a0; }
  .s-legend { display: flex; flex-wrap: wrap; gap: .5rem .9rem; margin-top: .85rem; font-size: .76rem; color: #9a9ca3; }
  .s-legend span::before { content: ""; display: inline-block; width: .6rem; height: .6rem; border-radius: 2px;
    margin-right: .35rem; vertical-align: -1px; background: var(--c); }

  .s-big { font-size: 3.2rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1; color: #f0f0f2; }
  .s-count { display: flex; align-items: baseline; gap: .8rem; margin: .4rem 0 1rem; flex-wrap: wrap; }
  .s-count .unit { font-size: 1.05rem; color: #b9bbc4; }
  .s-rows { list-style: none; margin: 0; padding: 0; display: grid; gap: 0; border: 1px solid #2c2f36; border-radius: 8px; }
  .s-rows li { display: flex; gap: .8rem; align-items: center; padding: .6rem .8rem; border-bottom: 1px solid #262930; flex-wrap: wrap; }
  .s-rows li:last-child { border-bottom: 0; }
  .s-rows .name { flex: 1; min-width: 8rem; font-weight: 600; overflow-wrap: anywhere; }
  .s-rows label { font-size: .82rem; color: #b9bbc4; display: flex; gap: .4rem; align-items: center; }

  .s-run-head { display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem; }
  .spinner { width: 2rem; height: 2rem; border-radius: 50%; border: 3px solid #2c2f36; border-top-color: #7f9bff;
    animation: s-spin .9s linear infinite; flex: none; }
  .spinner.stopped { animation: none; border-top-color: #2c2f36; }
  @keyframes s-spin { to { transform: rotate(360deg); } }
  @media (prefers-reduced-motion: reduce) { .spinner { animation-duration: 3s; } }
  .s-bar { height: .5rem; border-radius: 999px; background: #262930; overflow: hidden; margin: .4rem 0 1rem; }
  .s-bar > div { height: 100%; background: #3a5bd0; transition: width .4s ease; }
  .s-state { font-size: .78rem; padding: .1rem .55rem; border-radius: 999px; }
  .s-state.queued { background: #24262c; color: #9a9ca3; }
  .s-state.running { background: #263049; color: #9db4ff; }
  .s-state.done, .s-state.reused { background: #1e3a30; color: #7fd6a6; }
  .s-state.failed { background: #40241e; color: #f2a08b; }

  .tabs { display: flex; gap: .35rem; flex-wrap: wrap; align-items: end; border-bottom: 1px solid #2c2f36;
    margin: 0 0 1rem; padding: 0; }
  .tab { background: #1a1c21; border: 1px solid #2c2f36; border-bottom: 0; border-radius: 8px 8px 0 0; color: #b9bbc4;
    padding: .5rem 1rem; cursor: pointer; font: inherit; font-size: .88rem; position: relative; top: 1px; }
  .tab:hover { background: #22252b; }
  .tab[aria-selected="true"] { background: #14161a; color: #fff; border-color: #3a5bd0; border-bottom: 1px solid #14161a;
    font-weight: 600; }
  .tab .count { color: #8d90a0; font-size: .75rem; margin-left: .4rem; font-weight: 400; }
  .workspace-bar { display: flex; gap: .75rem; align-items: center; margin-bottom: .75rem; flex-wrap: wrap; }
  .workspace-bar h1 { margin: 0; flex: 1; }
  /* Hosted mode (see magniprep.hosted) disables the routes behind these buttons, and
     only lets visitors open already-analysed folders inside the data root. */
  .hosted #reprocessBtn, .hosted #resetBtn, .hosted .local-only { display: none; }
  .hosted-only { display: none; }
  .hosted .hosted-only { display: block; }
  /* Sign out only exists when the passphrase gate is active. */
  #signOut { display: none; }
  .gated #signOut { display: inline-block; }
"""

SETUP_HTML = r"""
<div class="s-screen" id="screen-setup" hidden>
  <h1>Choose folders</h1>
  <p class="s-lede">Pick the object folders you want to analyse. Each folder must hold one lowest-magnification
    image and the higher-magnification images beside it, laid out like the example. You can add as many folders
    as you like.</p>
  <div class="s-grid">
    <div>
      <div class="s-panel">
        <h2>Expected folder layout</h2>
        <ul class="s-tree" id="expectedTree"></ul>
        <div class="s-legend">
          <span style="--c:#f0c674">lowest magnification</span>
          <span style="--c:#8fb8ff">higher magnification</span>
          <span style="--c:#7d8090">excluded (“!” in name)</span>
        </div>
      </div>
    </div>
    <div>
      <div class="s-panel">
        <h2>Browse folders</h2>
        <p class="s-hint">Click a folder's name to open it, or "Add" to choose it.<span class="local-only"> Not just
          below the data root -- click a breadcrumb to step up and browse anywhere else on disk.</span></p>
        <p class="s-hint hosted-only">On this shared site you can create objects and upload their images
          (New object…), view any object's images (Open), and open results that are already analysed. New analyses
          are run on the owner's machine.</p>
        <div class="s-crumbs" id="crumbs"></div>
        <button class="s-btn" id="newObjectBtn" type="button" hidden>New object…</button>
        <!--new-object-form-->
        <ul class="s-list" id="browseList"></ul>
        <div class="s-error" id="browseError"></div>
      </div>
      <div class="s-panel">
        <h2>Chosen folders</h2>
        <div class="s-empty" id="chosenEmpty">Nothing chosen yet. Use “Add” beside a folder above.</div>
        <ul class="s-chosen" id="chosenList"></ul>
        <div class="s-actions">
          <button class="s-btn primary" id="runBtn" type="button" disabled>Run analysis</button>
          <span class="s-hint" id="runHint"></span>
          <button class="s-link" id="backToResults" type="button" hidden>Back to results</button>
        </div>
      </div>
    </div>
  </div>
</div>

<div class="s-screen" id="screen-confirm" hidden>
  <h1>Ready to analyse</h1>
  <div class="s-count"><span class="s-big" id="confirmCount">0</span><span class="unit" id="confirmUnit"></span></div>
  <p class="s-lede" id="confirmLede"></p>
  <ul class="s-rows" id="confirmRows"></ul>
  <div class="s-actions">
    <button class="s-btn primary" id="startBtn" type="button">Start analysis</button>
    <button class="s-btn" id="confirmBack" type="button">Back to folders</button>
    <span class="s-error" id="confirmError"></span>
  </div>
</div>

<div class="s-screen" id="screen-running" hidden>
  <div class="s-run-head">
    <div class="spinner" id="runSpinner" role="status" aria-label="Analysis running"></div>
    <div>
      <h1 id="runTitle">Analysing…</h1>
      <div class="s-hint" id="runSub"></div>
    </div>
  </div>
  <div class="s-bar" aria-hidden="true"><div id="runBar" style="width:0%"></div></div>
  <ul class="s-rows" id="runRows"></ul>
  <div class="s-actions">
    <button class="s-btn primary" id="runContinue" type="button" hidden>Open results</button>
    <button class="s-btn" id="runBack" type="button" hidden>Back to folders</button>
  </div>
</div>
"""

# The New object form (upload feature) lives in the Browse panel.
SETUP_HTML = SETUP_HTML.replace("<!--new-object-form-->", NEW_OBJECT_HTML)

SETUP_JS = r"""
// ---- Unit S: folder selection, structure check, analysis run --------------
const SCREENS = ["setup", "confirm", "running", "workspace", "object"];
const BROWSE_STATE_LABELS = { incomplete: "incomplete", awaiting_analysis: "awaiting analysis",
  analysed: "analysed", new_images: "new images awaiting analysis" };
const RUN_POLL_MS = 1000;
const ROLE_LABELS = { low_mag: "lowest magnification", high_mag: "higher magnification",
  excluded: "excluded", ignored: "ignored" };
const EXPECTED_TREE = [
  { name: "5x.bmp", kind: "file", role: "low_mag", note: "", children: [] },
  { name: "10x images", kind: "dir", role: "high_mag", note: "", children: [
    { name: "10x_1.bmp", kind: "file", role: "high_mag", note: "", children: [] },
    { name: "10x_2.bmp", kind: "file", role: "high_mag", note: "", children: [] },
    { name: "… more", kind: "more", role: "ignored", note: "", children: [] } ] },
  { name: "20x images", kind: "dir", role: "high_mag", note: "", children: [
    { name: "20x_1.bmp", kind: "file", role: "high_mag", note: "", children: [] },
    { name: "… more", kind: "more", role: "ignored", note: "", children: [] } ] },
];
const setup = { chosen: [], reports: {}, listing: null, rerun: new Set(), expanded: new Set(), pollTimer: null,
  sessionObjects: [], rootName: "" };

function el(tag, props, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node[k] = v;
    else node.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) node.appendChild(kid);
  return node;
}

function showScreen(name) {
  for (const s of SCREENS) document.getElementById("screen-" + s).hidden = s !== name;
}

function renderTreeNodes(nodes) {
  const ul = el("ul", {});
  for (const n of nodes) {
    const row = el("div", { class: "s-node " + n.kind + " role-" + n.role },
      el("span", { class: "label", text: n.name }));
    if (n.kind !== "more") {
      row.appendChild(el("span", { class: "role", text: n.note && n.role === "ignored" ? n.note : ROLE_LABELS[n.role] }));
      if (n.note && n.role !== "ignored") row.appendChild(el("span", { class: "s-hint", text: n.note }));
    }
    const li = el("li", {}, row);
    if (n.children && n.children.length) li.appendChild(renderTreeNodes(n.children));
    ul.appendChild(li);
  }
  return ul;
}

function fillTree(container, nodes) {
  container.innerHTML = "";
  container.appendChild(el("li", {}, el("div", { class: "s-node dir" }, el("span", { class: "label", text: "object folder" })),
    renderTreeNodes(nodes)));
}

async function fetchJson(url, options) {
  const res = await fetch(url, options);
  let body = null;
  try { body = await res.json(); } catch (e) { body = null; }
  return { ok: res.ok, status: res.status, body: body };
}

// ---- browsing -------------------------------------------------------------
async function browse(path) {
  const err = document.getElementById("browseError");
  err.textContent = "";
  const r = await fetchJson("/api/browse?path=" + encodeURIComponent(path));
  if (!r.ok) { err.textContent = (r.body && r.body.error) || "Could not open that folder."; return; }
  setup.listing = r.body;
  renderBrowser();
}

function renderBrowser() {
  const listing = setup.listing;
  const crumbs = document.getElementById("crumbs");
  crumbs.innerHTML = "";
  // "Data root" is a fixed shortcut back to the starting folder -- separate
  // from the breadcrumb trail below, which is always the folder's real,
  // absolute path so it reads the same whether you're inside the data root
  // or have stepped out above it (same browsing experience either way).
  crumbs.appendChild(el("button", { class: "s-link", type: "button", text: "Data root " + (setup.rootName ? "(" + setup.rootName + ")" : ""),
    onclick: () => browse("") }));
  for (const c of listing.breadcrumbs) {
    crumbs.appendChild(el("span", { class: "sep", text: "/" }));
    crumbs.appendChild(el("button", { class: "s-link", type: "button", text: c.name, onclick: () => browse(c.path) }));
  }
  // New objects are created directly under the data root only (upload_features_PRD §5.3).
  document.getElementById("newObjectBtn").hidden = !listing.is_data_root;
  const list = document.getElementById("browseList");
  list.innerHTML = "";
  if (!listing.entries.length) list.appendChild(el("li", { class: "s-empty", text: "No sub-folders here." }));
  for (const entry of listing.entries) {
    const added = setup.chosen.includes(entry.path);
    // An object's name opens it, like its "Open" button: an empty new object has no
    // sub-folders to browse into. Any other folder's name browses into it.
    const li = el("li", {},
      el("button", { class: "s-link name", type: "button", text: entry.name, onclick: () => entry.object_name ? openObject(entry.object_name) : browse(entry.path) }));
    if (entry.looks_like_object) li.appendChild(el("span", { class: "s-tag object", text: "looks like an object" }));
    // The state tag (when present) already says whether results exist; showing both contradicted
    // itself ("already analysed" next to "new images awaiting analysis").
    if (entry.processed && !entry.state) li.appendChild(el("span", { class: "s-tag done", text: "already analysed" }));
    if (entry.state) li.appendChild(el("span", { class: "s-tag state-" + entry.state,
      text: BROWSE_STATE_LABELS[entry.state] || entry.state }));
    if (entry.object_name) {
      li.appendChild(el("button", { class: "s-btn", type: "button", text: "Open",
        "aria-label": "Open " + entry.name, onclick: () => openObject(entry.object_name) }));
    }
    if (entry.is_data_root) {
      // This IS the configured data root -- there is no name for "the whole
      // root" as a single object, so offer navigation (its name above),
      // never an "Add" that would just dead-end on that same folder.
      li.appendChild(el("span", { class: "s-hint", text: "this is the data root — open it to see its folders" }));
    } else {
      li.appendChild(el("button", { class: "s-btn", type: "button", text: added ? "Added" : "Add",
        disabled: added ? "disabled" : null, onclick: () => addFolder(entry.path) }));
    }
    list.appendChild(li);
  }
  if (listing.truncated) list.appendChild(el("li", { class: "s-empty", text: "List shortened — open a sub-folder to see more." }));
}

// ---- chosen folders + structure check ------------------------------------------
// Browse always hands back an absolute path (browse_any / /api/browse), so
// every chosen selector is inspected the same way, in-root or not -- one
// request shape, not a client-side branch on what kind of path it is.
async function _addSelector(path) {
  if (setup.chosen.includes(path)) return;
  setup.chosen = setup.chosen.concat([path]);
  renderChosen();
  renderBrowser();
  const r = await fetchJson("/api/inspect-path", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path: path }),
  });
  setup.reports[path] = r.ok ? r.body : { error: (r.body && r.body.error) || "Could not check this folder." };
  if (r.ok && !r.body.ok) setup.expanded.add(path);
  renderChosen();
}

async function addFolder(path) {
  await _addSelector(path);
}

function removeFolder(path) {
  setup.chosen = setup.chosen.filter(p => p !== path);
  delete setup.reports[path];
  setup.rerun.delete(path);
  renderChosen();
  renderBrowser();
}

function chipStatus(report) {
  if (!report) return { cls: "wait", text: "checking…" };
  if (report.error) return { cls: "bad", text: "cannot check" };
  if (!report.ok) return { cls: "bad", text: "layout doesn't match" };
  if (report.problems.some(p => p.severity === "warning")) return { cls: "warn", text: "usable, with warnings" };
  return { cls: "ok", text: "layout OK" };
}

function chipBody(path, report) {
  const body = el("div", { class: "s-chip-body" });
  if (report.error) { body.appendChild(el("div", { class: "s-error", text: report.error })); return body; }
  if (report.problems.length) {
    const ul = el("ul", { class: "s-problems" });
    for (const p of report.problems) ul.appendChild(el("li", { class: p.severity, text: p.message }));
    body.appendChild(ul);
  }
  body.appendChild(el("div", { class: "s-hint", text: "What we found in this folder:" }));
  const tree = el("ul", { class: "s-tree" });
  fillTree(tree, report.tree);
  body.appendChild(tree);
  if (!report.ok) body.appendChild(el("div", { class: "s-hint", text: "Compare with the expected layout on the left." }));
  return body;
}

function renderChosen() {
  const list = document.getElementById("chosenList");
  list.innerHTML = "";
  document.getElementById("chosenEmpty").hidden = setup.chosen.length > 0;
  for (const path of setup.chosen) {
    const report = setup.reports[path];
    const st = chipStatus(report);
    const open = setup.expanded.has(path);
    const label = report && !report.error ? report.name : path;
    const head = el("div", { class: "s-chip-head" }, el("span", { class: "name", text: label }));
    if (report && report.external) head.appendChild(el("span", { class: "s-hint", text: path }));
    head.appendChild(el("span", { class: "s-status " + st.cls, text: st.text }));
    if (report && !report.error) {
      head.appendChild(el("button", { class: "s-link", type: "button", text: open ? "Hide details" : "Show what we found",
        onclick: () => { open ? setup.expanded.delete(path) : setup.expanded.add(path); renderChosen(); } }));
    }
    head.appendChild(el("button", { class: "s-link", type: "button", text: "Remove", onclick: () => removeFolder(path) }));
    const chip = el("li", { class: "s-chip" + (report && (report.error || !report.ok) ? " error" : "") }, head);
    if (report && (open || report.error)) chip.appendChild(chipBody(path, report));
    list.appendChild(chip);
  }
  updateRunButton();
}

function invalidChosen() {
  return setup.chosen.filter(p => { const r = setup.reports[p]; return !r || r.error || !r.ok; });
}

function updateRunButton() {
  const btn = document.getElementById("runBtn");
  const bad = invalidChosen();
  btn.disabled = setup.chosen.length === 0 || bad.length > 0;
  const hint = document.getElementById("runHint");
  if (!setup.chosen.length) hint.textContent = "Choose at least one folder.";
  else if (bad.length) hint.textContent = bad.length + " folder(s) don't match the expected layout yet — fix or remove them.";
  else hint.textContent = "";
}

// ---- confirm ---------------------------------------------------------------
function distinctObjects() {
  // The server needs the SELECTOR that produced each report (always an
  // absolute path now, from Browse) to find the folder again in /api/run --
  // the display name alone is not enough to re-locate an external object
  // (its name is just its own basename, with no path info).
  const seen = new Map();
  for (const selector of setup.chosen) {
    const r = setup.reports[selector];
    if (r && r.ok && !seen.has(r.name)) seen.set(r.name, Object.assign({ selector }, r));
  }
  return Array.from(seen.values());
}

async function refreshReports() {
  // "already analysed" can change while the user is on this screen (e.g. after a run).
  await Promise.all(setup.chosen.map(async path => {
    const r = await fetchJson("/api/inspect-path", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ path: path }),
    });
    if (r.ok) setup.reports[path] = r.body;
  }));
}

async function showConfirm() {
  await refreshReports();
  const objects = distinctObjects();
  const hosted = document.body.classList.contains("hosted");
  // An analysed object with new images is analysed again locally, only for the new
  // images (UP-FR25); the hosted app only opens its results (UP-FR26).
  const grows = o => o.already_processed && (o.new_count || 0) > 0 && !hosted;
  const fresh = objects.filter(o => !o.already_processed || grows(o)).length;
  document.getElementById("confirmCount").textContent = String(objects.length);
  document.getElementById("confirmUnit").textContent = "distinct object" + (objects.length === 1 ? "" : "s") + " will be analysed";
  document.getElementById("confirmLede").textContent = fresh
    ? fresh + " to analyse — the algorithm will run for these, which can take a few minutes each. For objects analysed before, only their new images are analysed; their existing results and reviews are kept."
    : "All of these were analysed before, so their existing results are reused and your reviews are kept.";
  document.getElementById("confirmError").textContent = "";
  const rows = document.getElementById("confirmRows");
  rows.innerHTML = "";
  for (const o of objects) {
    const newImages = (o.new_count || 0) > 0;
    const label = !o.already_processed ? "new"
      : grows(o) ? o.new_count + " new image(s) — only these are analysed, existing results kept"
      : newImages ? "already analysed — opens its results; " + o.new_count + " new image(s) await the owner's machine"
      : "already analysed — reuse";
    const li = el("li", {}, el("span", { class: "name", text: o.name }),
      el("span", { class: "s-state " + (o.already_processed && !grows(o) ? "reused" : "queued"), text: label }));
    if (o.already_processed) {
      const box = el("input", { type: "checkbox", id: "rerun-" + o.name });
      box.checked = setup.rerun.has(o.name);
      box.onchange = () => { box.checked ? setup.rerun.add(o.name) : setup.rerun.delete(o.name); };
      li.appendChild(el("label", { for: "rerun-" + o.name, class: "local-only" }, box, el("span", { text: "Re-run (old results are backed up)" })));
    }
    rows.appendChild(li);
  }
  showScreen("confirm");
}

async function startRun() {
  const btn = document.getElementById("startBtn");
  btn.disabled = true;
  const chosen = distinctObjects();
  const objects = chosen.map(o => o.selector);
  const rerun = chosen.filter(o => setup.rerun.has(o.name)).map(o => o.selector);
  const r = await fetchJson("/api/run", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ objects: objects, rerun: rerun }) });
  btn.disabled = false;
  setup.rerun.clear();  // a ticked re-run applies to one run only
  setup.listing = null; // browse tags ("already analysed") are stale after a run
  if (!r.ok) {
    document.getElementById("confirmError").textContent = (r.body && r.body.error) || "Could not start the analysis.";
    return;
  }
  showRunning(r.body);
  pollRun();
}

// ---- running ---------------------------------------------------------------
const STATE_TEXT = { queued: "waiting", running: "running", done: "done", reused: "reused", failed: "failed" };

function showRunning(status) {
  showScreen("running");
  renderRun(status);
}

function renderRun(status) {
  const running = status.state === "running";
  document.getElementById("runSpinner").classList.toggle("stopped", !running);
  const step = Math.min(status.completed + (running ? 1 : 0), status.total);
  document.getElementById("runTitle").textContent = running
    ? "Analysing " + (status.current || "…")
    : status.state === "failed" ? "Analysis failed" : "Analysis finished";
  document.getElementById("runSub").textContent = (running ? "Object " + step + " of " + status.total + " · " : "")
    + status.elapsed_seconds.toFixed(0) + " s elapsed";
  const pct = status.total ? Math.round(100 * status.completed / status.total) : 0;
  document.getElementById("runBar").style.width = pct + "%";
  const rows = document.getElementById("runRows");
  rows.innerHTML = "";
  for (const o of status.objects) {
    const li = el("li", {}, el("span", { class: "name", text: o.name }),
      el("span", { class: "s-state " + o.state, text: STATE_TEXT[o.state] || o.state }));
    if (o.error) li.appendChild(el("span", { class: "s-error", text: o.error }));
    rows.appendChild(li);
  }
  const anyDone = status.objects.some(o => o.state === "done" || o.state === "reused");
  const anyFailed = status.objects.some(o => o.state === "failed");
  document.getElementById("runContinue").hidden = running || !anyDone;
  document.getElementById("runBack").hidden = running || !anyFailed;
}

function pollRun() {
  clearTimeout(setup.pollTimer);
  setup.pollTimer = setTimeout(async () => {
    try {
      const r = await fetchJson("/api/run/status");
      if (!r.ok) { pollRun(); return; }
      renderRun(r.body);
      if (r.body.state === "running") { pollRun(); return; }
      const anyFailed = r.body.objects.some(o => o.state === "failed");
      if (!anyFailed) await openWorkspaceFromSession();
    } catch (e) {
      pollRun();  // a dropped request must not freeze the progress screen
    }
  }, RUN_POLL_MS);
}

// ---- entry -------------------------------------------------------------------
async function openWorkspaceFromSession() {
  const r = await fetchJson("/api/session");
  if (r.ok && r.body.objects.length) { setup.sessionObjects = r.body.objects; await enterWorkspace(r.body.objects); }
}

function showSetup() {
  showScreen("setup");
  document.getElementById("backToResults").hidden = !setup.sessionObjects.length;
  renderChosen();
  if (!setup.listing) browse("");
}

async function signOut() {
  await fetch("/api/logout", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
  location.reload();
}

async function startApp() {
  fillTree(document.getElementById("expectedTree"), EXPECTED_TREE);
  document.getElementById("signOut").onclick = signOut;
  document.getElementById("runBtn").onclick = showConfirm;
  document.getElementById("confirmBack").onclick = showSetup;
  document.getElementById("startBtn").onclick = startRun;
  document.getElementById("runContinue").onclick = openWorkspaceFromSession;
  document.getElementById("runBack").onclick = showSetup;
  document.getElementById("backToResults").onclick = () => enterWorkspace(setup.sessionObjects);
  const r = await fetchJson("/api/session");
  if (r.ok) {
    document.body.classList.toggle("hosted", Boolean(r.body.hosted));
    document.body.classList.toggle("gated", Boolean(r.body.gated));
    setup.rootName = r.body.input_root;
    setup.sessionObjects = r.body.objects;
    if (r.body.run.state === "running") { showRunning(r.body.run); pollRun(); return; }
    // Hosted visitors always start by choosing folders; the objects left over from
    // another visitor's choice are not theirs to be dropped into.
    if (r.body.objects.length && !r.body.hosted) { await enterWorkspace(r.body.objects); return; }
  }
  showSetup();
}
"""
