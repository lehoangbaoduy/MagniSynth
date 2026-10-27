# Object Folders, Image Upload and Raw-Image Viewing — PRD

**Status:** All open questions resolved with the stakeholder (2026-10-27; §13.1, §14). Ready for implementation approval. Phase 6 includes two checks on the live Fly app: a throttled upload and a memory load test (§9.3, UP-NFR2).
**Author:** Claude Code, in collaboration with the stakeholder (Duy Le), after a repository review and two rounds of structured Q&A.
**Scope:** Let review-app users (local and hosted) create new object folders, upload raw microscope images into them, add images to existing objects, manage (delete / exclude) images that have not been analysed yet, and view the raw images of any object before and after analysis. Analysis itself stays on the owner's machine; this PRD also covers the round trip of uploads to that machine and results back.
**Related documents:** [magnification_images_prep_plan.md](./magnification_images_prep_plan.md) (pipeline PRD), [magnification_images_prep_progress.md](./magnification_images_prep_progress.md) (implementation log), [../hosting_runbook.md](../hosting_runbook.md) (Fly.io deployment).

Section 13 separates stakeholder decisions, repository facts, and the author's recommendations (which the stakeholder can veto). Nothing is assumed silently.

---

## 1. Problem

Today the review app's landing screen ("Choose folders", [review_ui_setup.py](../../magniprep/review_ui_setup.py)) can only **choose existing folders** that someone already put on disk:

- **Locally**, the operator must copy images onto the file system by hand, in the layout the pipeline understands, before the app can see them.
- **On the hosted app** (`magnisynth-review.fly.dev`), visitors cannot add data at all. Raw images reach the Fly volume only through the owner's `flyctl ssh console` tar pipe ([hosting_runbook.md](../hosting_runbook.md) §2.4), and "Run analysis" only opens objects that already have results ([hosted.py](../../magniprep/hosted.py) `hosted_run_violation`).
- **In both modes, nobody can look at an object's raw images** unless they are already part of an analysed pair. The setup screen shows a folder's structure check (names and roles), never the pictures. The review cards (`/images/crop|high|low`) are keyed by a manifest `pair_key`, so an object with no results has nothing viewable.

Collaborators who capture new specimens therefore depend on the owner for every step. They cannot check that their uploads are the right files before analysis is requested.

## 2. Goals and non-goals

### Goals
1. A signed-in user can **create a new object** and **upload** its images through the app, locally and on the hosted app.
2. The app **lays out uploaded files in the structure the pipeline expects**, so a new object passes the structure check by construction.
3. Any user can **view the raw images** of any object under the data root (thumbnails plus a full-resolution viewer), whether or not it has been analysed.
4. Users can **add images to an analysed object**, and **delete or mark-excluded** images that no analysis result refers to yet. None of these actions can break existing results, reviews or labels.
5. Every object shows **where it is in its lifecycle**: incomplete, awaiting analysis, analysed, or new images since analysis.
6. The owner has a **safe round trip**: pull new uploads from the volume, analyse **only what is new**, and push results back without overwriting anyone's hosted review work.

### Non-goals
- Running the pipeline on the hosted machine (stakeholder decision: hosted is upload/view only).
- Per-user accounts or per-user permissions. The shared passphrase stays the only hosted access control.
- Editing, cropping, converting or otherwise changing image content in the app.
- Restoring deleted items from the UI (the owner restores from trash by hand, §6.6).
- Changing how the existing Honeybee/Hydrilla objects are laid out, or the tolerant discovery rules for folders created by hand (plan §12 decision #11 still applies to them).
- Full re-analysis of an object from the app on the hosted side. The existing local "Re-run" checkbox (Unit S) is unchanged and outside this scope.

## 3. Users

| User | Where | Needs |
|---|---|---|
| **Owner / local operator** | Local review app, CLI, Fly CLI | Everything below, plus analysing uploads and publishing results back. |
| **Collaborator (guest)** | Hosted app, after the shared passphrase and a self-declared name | Create objects, upload captures, check them visually, see when results are ready, review as today. |

Both see the same UI. The modes differ only where §7.3 says so.

## 4. Current state (repository evidence)

- **Discovery** ([discovery.py](../../magniprep/discovery.py)): a sample is a folder holding root-level files and/or sub-folders whose names contain `5x|10x|20x|40x`. Files with `!` anywhere in the stem are excluded. Supported extensions are `.bmp .tif .tiff .jpg .jpeg .png`. The CLI's `discover_samples` looks only one level below the data root.
- **Image validation** (`imaging.load_grayscale`): 8-bit, single-channel only. Anything else fails loudly.
- **Structure check** (`folder_browser.inspect_folder`): errors `no_levels`, `single_level`, `empty_level`; warnings `low_level_multiple_images`, `low_mag_not_root_file`, `high_level_root_file`; info `excluded_images`.
- **References to raw images**: every manifest record stores `low_image`, `high_image` and `chain_intermediate_images` as paths relative to the data root. Review decisions and Unit L labels are keyed through them (`review_store.compute_pair_key`). Moving, renaming or deleting a referenced file breaks review cards, labels and dataset export.
- **Re-analysis today is destructive per object**: `pipeline.run_sample` rewrites every manifest of the object. This replaces manual anchors and makes Accepts stale (labels require `reviewed_run_id == record.run_id`). `RunManager` only backs manifests up.
- **HTTP layer** ([review_app.py](../../magniprep/review_app.py)): stdlib `ThreadingHTTPServer`. Every POST must be `application/json` with a body of at most `MAX_BODY_BYTES = 10_000`. A Host/Origin guard applies to all modes, and hosted mode adds a passphrase session (`passphrase_gate`). One in-process `write_lock` serialises writes.
- **Hosted deployment** ([deploy/](../../deploy/)): `shared-cpu-1x`, 512 MB, 4 GB volume at `/data` (~1.8 GB used), auto-stop when idle. [backup_fly.sh](../backup_fly.sh) pulls only `reviews/` and `output/`. **After this feature, uploaded raw images exist only on the volume**, so the backup must cover them (UP-FR40).
- **Latent naming collision** ([cropper.py](../../magniprep/cropper.py) `crop_filename`): crop files are named from the high-mag *stem* only. Two images in one folder with the same stem and different extensions (`20x_30.jpg`, `20x_30.bmp`) would overwrite each other's crop. The real data happens to avoid this (`20x_30.bpm.bmp` vs `20x_30.jpg`), but uploads would make it likely (UP-FR14).

---

## 5. Concepts

### 5.1 Object state (derived, never stored)

An object's state is computed on every request from the file system plus `output/`. No state file can drift.

| State | Condition | Shown as |
|---|---|---|
| `incomplete` | The structure check reports at least one error (e.g. only one magnification so far). | "Incomplete: <first problem>" |
| `awaiting_analysis` | The structure is OK and no `manifest.json` exists under `output/<object>/`. | "Awaiting analysis" |
| `analysed` | Manifests exist, and every non-excluded image is referenced by a manifest record. | "Analysed" |
| `new_images` | Manifests exist, and N images (excluded ones included) are not referenced by any record. | "Analysed · N new images awaiting analysis" |

### 5.2 Locked images

An image is **locked** when any manifest record of its object refers to it, in any of `low_image`, `high_image`, `chain_intermediate_images`, or a level-scoped `excluded_input`/`error` record. Locked images cannot be deleted, renamed, or have their exclusion changed. Every other image is **unlocked**. That includes images newly added to an analysed object, until they are analysed.

### 5.3 Guided layout (what the app writes)

```
<data root>/
└── <Object name>/
    ├── <L>x.<ext>              # exactly one overview image at the lowest level L (default 5x)
    ├── 10x images/             # one folder per higher level, created on first upload
    │   ├── <original name>.<ext>
    │   └── !<original name>.<ext>   # marked excluded (§6.5)
    ├── 20x images/
    └── 40x images/
```

The app only creates **top-level** objects directly under the data root, so the CLI (`discover_samples`, one level deep) and the hosted confinement (`browse_within`) both see them. When images are added to an existing hand-made object, the app writes into the folder that already holds that level, whatever it is called (e.g. Hydrilla's `10x/`). It never renames existing folders.

---

## 6. Functional requirements

### 6.1 Viewing (any object)

- **UP-FR1** — Each folder in the Browse list (Choose folders screen) gets an **Open** action. It shows an **object page** for any object under the data root, whether or not it is analysed. Locally, objects registered from outside the data root (Unit S follow-up, `object_paths`) can be opened **read-only**.
- **UP-FR2** — The object page shows the object's state (§5.1), the existing structure-check report and tree, and one section per magnification level. Each section is a grid of thumbnails with file name, file size, pixel dimensions, and badges: *overview*, *excluded*, *analysed (locked)*, *new*.
- **UP-FR3** — Clicking a thumbnail opens the existing full-resolution modal viewer (Unit R image viewer: fit / 100%, Left/Right to step through the level, Esc to close), fed by a new raw-image route (§8).
- **UP-FR4** — Thumbnails are served from a cache (§9.2), so listing a 41-image level does not decode 41 full captures on every visit. Thumbnails for new uploads are made at upload time; for existing images, on first view.
- **UP-FR5** — The Browse list also shows each object's state tag (§5.1) next to the existing "looks like an object" and "already analysed" tags.

### 6.2 Creating an object

- **UP-FR6** — At the data root, the Browse panel shows **New object**. The user enters a name and the overview magnification (5x default; 10x and 20x also allowed). The app creates the empty folder and opens its object page, in state `incomplete`.
- **UP-FR7** — Object-name rules: 1–80 characters from `A–Z a–z 0–9`, space, and `- _ . ( ) ,`. It must not start with a space or `.`, or end with a space or `.`. It must not be unique only by letter case among existing top-level folders. All existing names (`Honeybee worker leg - composite`, `Hydrilla Verticillata Leaf`) satisfy these rules.
- **UP-FR8** — Creation is refused if `output/<name>/` already exists, for example stale results of an object deleted by hand. Otherwise the new object would show someone else's results.

### 6.3 Uploading

- **UP-FR9** — The object page has an **overview slot** (exactly one image) and, per level, **Add images** (file picker with multi-select, plus drag-and-drop). **Add level** creates a section for a missing higher magnification (only levels above the overview level).
- **UP-FR10** — Files upload **one per request**, with a per-file progress bar, an overall queue, and per-file success or error. A failed file does not stop the rest of the queue. Leaving the page warns while uploads are in flight.
- **UP-FR11** — The overview is stored as `<L>x<ext>` at the object root, with the extension lower-cased. Images at higher levels keep their original file name (needed for the capture-order hint, `discovery.extract_order_hint`), sanitised by UP-FR12.
- **UP-FR12** — File-name rules: the base name only (any path separator is refused, not stripped); at most 120 characters; same character set as UP-FR7 plus `!`; an extension in `SUPPORTED_EXTENSIONS`; not starting with `.`; no `Zone.Identifier`.
- **UP-FR13** — Every upload is validated **before it becomes visible** in the object folder:
  1. The declared size is at most `max_upload_bytes`.
  2. A header-only read of the pixel dimensions (Pillow, already a dependency) shows at most `max_upload_pixels`. This stops "decompression bombs" before a full decode.
  3. A full decode with `imaging.load_grayscale` succeeds. The rule is the same as the pipeline's: 8-bit single-channel or reject, with the loader's message shown to the user. Nothing is converted.
  4. The file goes in only with an atomic rename from a temporary file on the same volume, so a reader (Browse, the pull script, a running analysis) never sees a partial file.
- **UP-FR14** — Upload is refused with a clear message when the target folder already holds a file with the same name, or the same stem with any extension, compared case-insensitively. This prevents silent replacement and the crop-file collision noted in §4. To replace an image, the user deletes the unlocked one first.
- **UP-FR15** — A second overview upload is refused while the overview slot is filled. An overview cannot be added to an analysed object (it is locked).
- **UP-FR16** — Mismatched resolution: if an upload's pixel dimensions differ from those already in the object, the upload is accepted with a warning. The structure check then reports a new **error** `mixed_resolution`, which blocks analysis. Reason: chaining and crop size assume every level shares one sensor resolution (plan §12, `chaining.py` docstring), so mixed sizes would yield silently wrong crops. *(Author's recommendation; see §13.3.)*
- **UP-FR17** — Free-space guard: an upload is refused (HTTP 507) when `free space − bytes of in-flight uploads − this upload < storage_reserve_bytes`. The page shows free space and the per-file limit.
- **UP-FR18** — Uploading to an analysed object is allowed (stakeholder decision). The new images are unlocked and turn the object into `new_images`. Existing records, crops, decisions and labels are untouched.

### 6.4 Deleting

- **UP-FR19** — **Delete image** is offered only for unlocked images. It moves the file into trash (§6.6) and drops its cached thumbnail.
- **UP-FR20** — **Delete object** is offered only when the object has no results (`incomplete` or `awaiting_analysis`). It uses the existing two-step confirm pattern (Unit R "Reset all": click, then "Click again to confirm" within 5 s, no modal). The whole folder moves to trash.
- **UP-FR21** — Deleting a level's last image leaves an empty level folder. Discovery already ignores empty folders. The page shows it as "empty" and the level can be filled again.

### 6.5 Marking excluded

- **UP-FR22** — **Mark excluded** and **Unmark** use the existing convention: the app renames `name.ext` to `!name.ext`, and back again by removing that leading `!`. Only unlocked images qualify. Unmark is refused if the restored name would collide (UP-FR14). Excluded images still show (greyed, with a badge) so the user can see what will be skipped.

### 6.6 Trash and audit

- **UP-FR23** — Trash lives **outside the data root**, so discovery never sees it, at `<trash_root>/<UTC timestamp>__<object>/<path inside object>`. Restoring is a manual, documented owner step in the runbook.
- **UP-FR23a** — Trash is **purged after a set time** (stakeholder decision). Entries older than `trash_retention_days` are deleted for good. The default is 30 days (stakeholder-confirmed), configurable on the command line.
  - Age is taken from the entry's own timestamp prefix, not from file modification times, which `tar` restores can change.
  - The purge sweep runs at app start and then hourly while the app is up. The hosted machine auto-stops, so the start-up sweep is what guarantees the purge happens.
  - Each purged entry adds an audit line with `action: "purge_trash"` and `actor: "system"`.
  - The object page tells users how long deleted items stay recoverable.
- **UP-FR24** — Every mutation (create object, upload, delete image or object, mark or unmark excluded) appends one line to `reviews/upload_log.jsonl`. Fields: `at` (UTC), `actor` (`human` locally, `guest:<name>` on hosted, exactly like decisions), `action`, `object`, `path`, `bytes`, `sha256` (uploads), `trash_path` (deletes), `result` (`ok` or the refusal reason). The object page shows "uploaded by <actor>, <date>" per image from this log.

### 6.7 Analysis hand-off

- **UP-FR25** — **Locally**, a `awaiting_analysis` or `new_images` object can be chosen and run with the existing Run analysis flow.
  - `awaiting_analysis` runs the normal full pipeline.
  - `new_images` runs the **incremental** mode (§6.8) automatically. No "Re-run" tick is needed, and nothing existing is rewritten.
- **UP-FR26** — **Hosted**, choosing an `awaiting_analysis` object is still refused (unchanged rule). The message now says "Awaiting analysis on the owner's machine — you can view its images" and links to the object page. A `new_images` object opens its existing results as today, with a banner "N new images awaiting analysis".
- **UP-FR27** — An object that is queued or running in `RunManager` refuses every mutation (HTTP 409, "analysis in progress").

### 6.8 Incremental analysis (stakeholder decision)

- **UP-FR28** — New pipeline entry point (e.g. `pipeline.run_sample_incremental`). It analyses only the **unlocked, non-excluded images** of an object that already has results:
  - For each new image at level H, it resolves pairs against every lower level present (adjacent and skip-level, same rules as `run_sample`). It uses **all** images at those lower levels, existing and new, as candidates.
  - New images at a lower level act as candidates for new higher-level images only.
  - **No record is created or changed for an existing high-mag image.** Its pair identity `(sample, low_mag, high_mag, high_image)` already has a record, and `pair_key` excludes `low_image`.
  - New excluded images get `excluded_input` records, using the same level-scoped fan-out rule as `run_sample`.
- **UP-FR29** — New records are **appended** to each pair directory's `manifest.json` and `manifest_summary.csv`. Directories for new pair kinds (e.g. a newly added `40x images/` level) are created. Every existing record is written back unchanged: same values, same order. A run-scoped debug log `debug_log_<run_id>.jsonl` holds only the new records.
- **UP-FR30** — After appending, layout suggestions are refreshed for the object with the existing `refresh_layout` logic. It touches only `layout_x`, `layout_y` and `layout_agreeing_tiles`, never status, crops, anchors or decisions.
- **UP-FR31** — Running incremental mode on an object with no new images is a no-op: it reports so and exits 0.
- **UP-FR32** — Accepted limitation (stakeholder): existing pairs do not reconsider a newly added parent image. For example, a new 10x frame is not tried for 20x tiles that were already analysed. The object page states this next to the "new images" banner.
- **UP-FR33** — CLI additions: `--sample NAME` (repeatable; analyse only these objects) and `--incremental` (requires `--sample`, uses UP-FR28). Without `--sample`, the CLI behaves exactly as today. The runbook must warn that the bare CLI re-runs **every** object and rewrites its manifests.

### 6.9 Owner round trip (hosted ⇄ local)

- **UP-FR34** — `python -m magniprep.object_status OUTPUT_ROOT INPUT_ROOT [--json]` lists every object with its state, new and unlocked image counts, and the paths of unreferenced images. It is read-only and used by the scripts below and by the app.
- **UP-FR35** — `plan/pull_uploads_fly.sh [app]`:
  1. Runs `object_status --json` on the volume (over `flyctl ssh console`).
  2. Pulls the raw folders of every `awaiting_analysis` / `new_images` object into the local data root.
  3. For `new_images` objects, also pulls their current `output/<object>/`. This includes manual anchors made on the hosted app, which incremental mode must append to rather than replace.
  4. Records a **sync snapshot** (SHA-256 of every pulled `manifest.json`) under a local, git-ignored `.sync/` folder.
- **UP-FR36** — The owner then analyses locally with `--sample … [--incremental]` or with the local app.
- **UP-FR37** — `plan/push_results_fly.sh [app]` uploads `output/<object>/` for the analysed objects, **never `reviews/`**. For each object it calls a remote `python -m magniprep.sync_apply`, which:
  1. Checks that the volume's current manifests still match the sync snapshot. A manifest absent at pull time must still be absent.
  2. If any differ (for example a guest applied a manual anchor on the volume in the meantime), **refuses that object** and tells the owner to pull and re-run it.
  3. Otherwise extracts atomically while holding the cross-process lock (UP-NFR6), and fixes ownership (`chown magni:magni`).
- **UP-FR38** — The scripts work around the known Fly auto-stop-during-SSH problem documented in the runbook (§2.4a) in a documented way, and print a summary of objects pulled, pushed and refused.
- **UP-FR39** — Re-pulling an object already pulled replaces only its raw files that changed, and never deletes local files.
- **UP-FR40** — `plan/backup_fly.sh` is extended to back up **only objects updated through the app since the last successful backup** (stakeholder decision). After this feature, those raw captures exist **only** on the volume.
  1. It reads the volume's `reviews/upload_log.jsonl`. It always backs up the whole log.
  2. It selects every object with an `ok` mutation (`create_object`, `upload`, `delete_image`, `exclude`, `unexclude`) newer than the local marker `$BACKUP_DIR/.last_raw_backup`. On the first run, the selection is every object the app has ever touched.
  3. It copies the **current** folder of each selected object into the dated backup under `magnification images/`. Objects deleted to trash are skipped and named in the summary.
  4. It moves the marker forward only after every selected object was copied and checked to be non-empty. A partial run is retried in full next time.
  - Hand-placed objects such as Honeybee and Hydrilla are never part of this backup; they already exist on the owner's machine.
  - Because each run holds only what changed, restoring an object means taking its **latest** copy across the dated backups. The runbook documents this, including a one-line command that lists the newest copy per object.
- **UP-FR41** — **Publication notice.** Analysed and reviewed upload objects are included in future `export_dataset` releases automatically (stakeholder decision). No exporter change is needed, because it already reads every manifest under `output/`. So that uploaders know before they upload:
  - The upload panel and the New object form show a short, permanent notice: "Images you upload may be published in the project's public dataset."
  - The audit log keeps who uploaded what, but the export stays as it is today and **does not** include uploader names (`export_dataset` already omits reviewer identities and notes).
  - The dataset license is out of scope for this PRD (stakeholder: handled separately).

---

## 7. Non-functional requirements

- **UP-NFR1 — Never break existing results.** No action in this feature may change any existing manifest record, crop, review decision or Unit L label, other than appending new records and refreshing layout fields. This is enforced by the lock rule (§5.2) and incremental mode, and tested explicitly (§11).
- **UP-NFR2 — Bounded memory on a 512 MB machine.**
  - Upload bodies are streamed to disk in chunks, never read whole.
  - At most `max_concurrent_decodes` (default 2) full image decodes run at once, behind a semaphore. The semaphore covers **every** decode in the app: upload validation, thumbnailing, the new raw-image route, **and the existing `/images/crop|high|low` routes**. The runbook measured about 100 MB at peak for one high-mag decode, and today those routes have no such limit.
  - A 5120×3840 8-bit capture decodes to about 20 MB.
  - **Machine size (§14 Q2, stakeholder accepted the recommendation):** stay at 512 MB, and decide with measurements instead of guessing.
    - Phase 6 runs a load test on the deployed app: three browsers uploading 20 MB captures while two others open review cards and object pages.
    - It then checks `flyctl logs` for out-of-memory kills.
    - Any OOM kill, then or later in normal use, means moving to 1 GB.
    - Price at current Fly rates for `shared-cpu-1x` in `iad`, running all month: 512 MB is $3.69, 1 GB is $6.70, so +$3.01 at most. With auto-stop, the machine only bills while running.
- **UP-NFR3 — Upload size.** `max_upload_bytes` defaults to 64 MB per file; `max_upload_pixels` defaults to 50 MP (the real captures are 19.7 MP). Fly sets no body-size limit that would lower this (§9.3).
- **UP-NFR3a — Keep uploads flowing (Fly idle timeout, §9.3).** The Fly proxy closes a connection when no data flows for a while: documented as 60 s, reported as about 30 s on some hops. Therefore:
  - The server reads the request body continuously as it arrives. It never waits on the write lock, the decode semaphore or the free-space check **while body bytes are still pending**. Free space is checked from `Content-Length` before reading starts. The decode semaphore is taken only after the whole body is on disk.
  - Validation, the thumbnail and the atomic rename after the body has arrived must finish within 20 s. A queued decode that cannot start within that time answers 503 with `Retry-After`, rather than leaving the connection silent. The client retries automatically, once.
  - The client sends one file at a time per browser tab, so a slow link does not split its bandwidth over several stalled streams.
- **UP-NFR4 — Storage.** Extend the Fly volume to **10 GB** (stakeholder decision; $1.50/month at $0.15 per GB-month, up from $0.60 for 4 GB) and keep `storage_reserve_bytes` (default 1 GB) free at all times. That leaves room for roughly 350 more 20 MB captures beyond today's ~1.8 GB of data, counting trash until it is purged.
- **UP-NFR5 — Determinism.** Incremental analysis of the same inputs gives byte-identical new records (registration and RANSAC are already seeded).
- **UP-NFR6 — Cross-process write safety.** The app's in-process `write_lock` does not cover the CLI, `refresh_layout` or `sync_apply`. Add an advisory **file lock** (`fcntl.flock` on `<output_root>/.write.lock`). It is held by every app write route (existing and new), by incremental and full analysis while writing manifests, by `refresh_layout`, and by `sync_apply`.
- **UP-NFR7 — No hidden defaults** (pipeline NFR7). Every limit above lives in one typed config (e.g. `UploadConfig`) with documented defaults, and can be set from the review-app command line. Hosted values are set in the Dockerfile `CMD`.
- **UP-NFR8 — Accessibility and layout.** Keyboard-operable upload and delete controls, visible focus, and screen-reader text for progress and state badges. Usable at 360 px wide without horizontal page scroll, as already tested in Unit T.
- **UP-NFR9 — Module size** (pipeline NFR4). New logic goes into small single-purpose modules (e.g. `object_store.py` for names, state, locks, trash and audit; `uploads.py` for streaming and validation; `thumbnails.py`), not into `review_app.py`, which is already 2,221 lines.

### 7.3 Local vs hosted differences

| Capability | Local app | Hosted app |
|---|---|---|
| View objects under data root | Yes | Yes |
| View external objects (outside data root) | Yes, read-only | No (browsing stays confined) |
| Create / upload / delete / exclude | Yes, under the data root only | Yes, under the data root only |
| Analyse new objects | Yes (Run; incremental for `new_images`) | No — "awaiting analysis on the owner's machine" |
| Actor recorded | `human` | `guest:<name>` |

---

## 8. Interface (HTTP)

All new routes go through the existing guards: Host check; for POST also the Origin check; passphrase session in hosted mode; `_write_actor` for mutations (401 without identity). Every path a client supplies is resolved with the existing `folder_browser.confine` against the data root, which refuses `..`, absolute paths outside the root, symlinks leading out, and NUL bytes.

| Route | Purpose | Notes |
|---|---|---|
| `GET /api/object?name=` | Object page data: state, structure report, levels, images (name, size, dims, excluded, locked, new, uploader), limits, free space | Read-only |
| `GET /images/raw?object=&path=[&width=N\|&full=1]` | Raw image as JPEG | `width ≤ 320` comes from the thumbnail cache; `full=1` for the viewer; same 64–8192 validation as `/images/*` |
| `POST /api/object/create` | `{name, overview_mag}` | JSON |
| `POST /api/upload?object=&level=&role=overview\|image&filename=` | Body = raw file bytes | `Content-Type: application/octet-stream` (not a CORS "simple" type, so a cross-site form cannot send it without a preflight); exact `Content-Length` required; streamed |
| `POST /api/object/delete-image` | `{object, path}` | JSON; unlocked only |
| `POST /api/object/exclude` | `{object, path, excluded}` | JSON; unlocked only |
| `POST /api/object/delete` | `{object, confirm_name}` | JSON; only without results |

Errors use the app's existing conventions: 400 malformed, 401 no identity, 403 guard, 404 unknown object or path, 409 conflict (name taken, locked image, analysis running), 413 too large, 415 unsupported image, 507 not enough storage. JSON errors carry a human-readable `error` message without server paths.

`/api/upload`, `/api/object/*` mutations and the existing write routes share one lock (in-process plus file lock), with a narrow scope: the upload stream and its decode/validation run **outside** the lock. Only the final checks (name free, object not locked or running) and the atomic rename run inside it, so a slow upload never blocks reviewers.

## 9. Storage layout

### 9.1 Paths

| Item | Default | Configurable |
|---|---|---|
| Objects | `<input_root>/<Object>/` | — |
| Upload temp files | `<cache_root>/incoming/` (must be on the same file system as `input_root`) | `--cache-root` |
| Thumbnail cache | `<cache_root>/thumbs/<sha256(object/path, size, mtime)>.jpg` | `--cache-root` |
| Trash | `<trash_root>/` | `--trash-root` |
| Audit log | `<decisions dir>/upload_log.jsonl` (next to `review_decisions.jsonl`) | follows `--decisions-path` |

`cache_root` and `trash_root` default to siblings of `output/` (`cache/`, `trash/`). On Fly that is `/data/cache` and `/data/trash`. Both are added to `.gitignore` and `.dockerignore`. Neither may lie inside `input_root`; the app refuses to start if one does.

### 9.2 Thumbnails

Long side 320 px, JPEG quality 85. Cache entries are keyed by content identity, so a replaced file gets a new key. The cache is disposable and may be deleted at any time.

### 9.3 Fly.io upload limits (researched 2026-10-27; §14 Q8)

Fly's documentation states no limit on request body size or total request duration. What is known:

- **Body size:** no documented limit. A Fly staff member said that is not a limit and that request bodies are streamed; only apps using the `fly-replay` header get some buffering ([community thread, Sept 2023](https://community.fly.io/t/documentation-for-request-body-size-limit/15649)). A separate thread reports `fly-replay` buffers at most about 10 MB per request. This app does not use `fly-replay`.
- **Idle timeout:** a connection with no data sent or received for **60 s** is closed. The [`fly.toml` reference](https://fly.io/docs/reference/configuration/) documents `http_options.idle_timeout` to change it. However, a recent report says stalled streams were still reset after **about 30 s** on edge hops, even with `idle_timeout = 600`, with no staff reply yet ([community thread](https://community.fly.io/t/fly-proxy-resets-a-stalled-http-stream-after-30s-on-edge-and-flycast-hops-http-options-idle-timeout-has-no-effect/28755)).
- **Long uploads that keep flowing work:** a 164 MB upload to `iad` took 148 s and completed ([community thread, Apr 2024](https://community.fly.io/t/file-upload-time-out/19337)). A failure at 30 s in that thread came from the user's Gunicorn worker timeout, not from Fly.

**Consequences for this design:**
- Keep 64 MB per file.
- Never let an upload connection go silent (UP-NFR3a).
- Do not rely on `idle_timeout`, since the reported 30 s reset says it may not hold.
- The stdlib server has no 30 s worker timeout of its own, so the Gunicorn failure mode does not apply.
- These are forum statements, not guarantees. Phase 6 must confirm them with a real 64 MB upload from a slow (throttled) connection to the deployed app.

---

## 10. Edge cases

| Case | Handling |
|---|---|
| Two users create the same object name at once | The second gets 409 (the name check is inside the lock). |
| Two users upload the same file name to one folder | The second gets 409 (UP-FR14); its temp file is removed. |
| Upload interrupted (tab closed, network drop, machine auto-stops) | The temp file is incomplete, never renamed, and cleared at startup plus hourly (older than 1 h). Nothing partial is visible. |
| Fly machine auto-stops mid-upload | HTTP traffic keeps it running; if it stops anyway, as above. Sessions are in memory, so the user signs in again (existing behaviour). |
| 16-bit, RGB or corrupt file | 415 with `load_grayscale`'s message; nothing written. |
| Huge-dimension file (decompression bomb) | Refused at the header check (UP-FR13 step 2), before decoding. |
| Same stem, different extension | Refused (UP-FR14). |
| A higher level exists only as root-level files in a hand-made object (warning `high_level_root_file`) | Upload to that level is refused with an explanation; the owner fixes the layout by hand. |
| Upload into an object while it is being analysed locally | 409 (UP-FR27). |
| Delete or exclude a locked image | Not offered in the UI; the server returns 409 if called anyway. |
| Delete an object with results | Not offered; 409. |
| `output/<name>` exists without a data folder | Create refused (UP-FR8). |
| Hosted guest deletes another guest's unanalysed upload | Allowed (one shared role); recorded in the audit log and recoverable from trash. |
| Disk nearly full | 507 before any byte is written (UP-FR17). |
| New object with images of different resolution | `mixed_resolution` error blocks analysis (UP-FR16). |
| Push while a guest edited that object's manifests | `sync_apply` refuses that object (UP-FR37). |
| Pull while a guest is uploading | The pull sees only fully renamed files; the in-progress file arrives on the next pull. |
| Folder or file names with HTML or script content | Rendered with `textContent` only (existing rule in the `review_app.py` security notes); names are also restricted by UP-FR7/12. |
| Excluded image that analysis already recorded (`excluded_input` record) | Locked (§5.2); cannot be unmarked. |
| Object analysed incrementally twice with no new images | No-op (UP-FR31). |
| Upload connection stalls (no bytes for ~30–60 s) | Fly closes it; the temp file is discarded as for any interrupted upload, and the client shows "upload interrupted — retry". |
| Several uploads queue for the decode semaphore | After 20 s without a slot, 503 with `Retry-After`; the client retries once (UP-NFR3a). |
| A user restores an object from trash by hand after it was purged | Not possible once purged; the runbook points to the raw-image backups (UP-FR40). |
| Backup run interrupted part-way | The marker is not moved forward; the next run re-copies everything changed since the last complete backup (UP-FR40). |

## 11. Acceptance criteria and tests

Tests are written first, in line with the project's governance (failing test observed with a bare `pytest`, then the change). Fixtures are synthetic (`tmp_path`, `synthetic_ground_truth`); real-data checks run on a scratch copy only, never on the live `output/` or `reviews/`.

1. **Viewing:** opening Honeybee shows 1 + 15 + 41 thumbnails (counts per discovery, `!` files badged excluded), the viewer opens at full resolution, and a second visit decodes no full image (cache hit).
2. **Create and upload:** a new object built from synthetic 8-bit images passes `inspect_folder` with `ok: true`, appears as `awaiting_analysis`, and its files are laid out per §5.3.
3. **Validation:** 16-bit, RGB, corrupt, oversized (bytes), oversized (pixels), bad extension, path separator, same-stem and duplicate-name uploads are each refused with the stated status code, and leave no file in the object folder.
4. **Locks:** delete, exclude or unmark of a referenced image is refused at the API level, and the manifests are byte-identical afterwards.
5. **Trash and audit:** every delete moves the item under `trash_root`, and every mutation adds exactly one audit line with the right actor (`human` / `guest:<name>`).
6. **Incremental:** given an analysed synthetic object with a manual-anchor record and an Accept decision, adding images and running incremental mode:
   - leaves every existing record byte-identical, except refreshed layout fields;
   - appends the new records with a correct status;
   - keeps the Unit L label set the same, plus any new labels;
   - a second run is a no-op.
7. **Free-space guard:** with `shutil.disk_usage` patched, an upload that would breach the reserve gets 507.
8. **Concurrency:** two simultaneous uploads with the same name → exactly one succeeds. An upload during a `RunManager` run of that object → 409. File-lock tests use the same `threading.Event` handshake as the existing `write_lock` test (no sleeps).
9. **Hosted:** signed out → 401 on every new route. Signed in → can create, upload and view; Run on an `awaiting_analysis` object is refused with the new message. A path outside the data root → 400/404.
10. **Sync:** `sync_apply` refuses an object whose volume manifest changed since the snapshot and applies one that did not. Tested locally against a scratch "volume" folder.
11. **UI:** `node --check` on the page script stays green. Playwright on a scratch copy, local and hosted with a passphrase: create object → upload (progress shown) → thumbnails → viewer → mark excluded → delete → state badges → Run (local) → results tab. Also checked at 360 px wide.
12. **Trash purge:** with the clock injected, an entry one day past `trash_retention_days` is deleted and audit-logged as `purge_trash`; an entry one day short is kept; a manually restored object is unaffected.
13. **Backup selection:** given an audit log and a marker time, the selection is exactly the objects with `ok` mutations after the marker. The marker does not advance when one copy fails. Tested with a stubbed `flyctl`.
14. **Flow and timeouts:** an upload whose decode cannot get a semaphore slot within 20 s gets 503 + `Retry-After`. Body reading never waits on the write lock: a test holds the lock while a body streams in, and the server must keep reading.
15. **Publication notice:** the notice text is present on the New object form and the upload panel (page-script assertion).
16. **Real-data check (scratch copy):** copy Hydrilla's images into a new object through the UI, analyse it locally, and compare its manifests with the original object's (same boxes). Then add one 20x image to a scratch Honeybee copy, run incrementally, and confirm the existing records are untouched.

## 12. Phasing (by dependency)

1. **Object model:** `object_store` (names, state, locks, trash, audit log), config, `object_status` CLI. No UI. *Verify:* items 4 and 5, the state-derivation tests, and the real Honeybee/Hydrilla states.
2. **Viewing:** `/api/object`, `/images/raw`, thumbnail cache, object page (read-only), Browse Open action and state tags. Useful alone: viewing the current pictures, low risk. *Verify:* item 1, plus the viewing part of item 11.
3. **Create / upload / delete / exclude:** routes, streaming upload, validation, guard, file lock, UI builder. *Verify:* items 2, 3, 7, 8, 9.
4. **Incremental analysis:** pipeline entry point, CLI `--sample` / `--incremental`, local Run integration. *Verify:* items 6 and 12.
5. **Round trip:** `pull_uploads_fly.sh`, `push_results_fly.sh`, `sync_apply`, backup extension, runbook update. *Verify:* item 10, then one real round trip on a test object.
6. **Hosted rollout:**
   1. Extend the volume to 10 GB (`flyctl volumes extend`), set the hosted command-line values, deploy.
   2. Smoke test from another network per runbook §2.5, plus an upload.
   3. Upload 64 MB from a throttled connection (§9.3).
   4. Run the memory load test (UP-NFR2); move to 1 GB only on an out-of-memory kill.
   5. Run the first raw-image backup (UP-FR40).

Docs, as part of each phase: progress-doc entries, runbook §§1–5 updates (uploads, trash, sync, backup), and the hosted UI text ("New analyses are run on the owner's machine").

## 13. Decisions

### 13.1 Stakeholder decisions (Q&A, 2026-10-27)
1. The hosted app stays **upload/view only**; analysis runs on the owner's machine.
2. **Any signed-in user** may create, upload, delete and exclude (one shared role).
3. **Guided object builder**: the app imposes the expected layout for new objects.
4. Management actions: **delete images, delete objects, add to analysed objects, mark excluded (`!`)**.
5. **Soft delete only, and only for items with no results** (trash, restorable by the owner). Analysed objects allow add and mark-excluded, not delete.
6. **Both local and hosted** apps get the feature.
7. **Grow the volume** and refuse uploads below a free-space reserve.
8. The PRD covers the **round trip**: scripts plus pending-status badges.
9. Re-analysis after adding images is **incremental (new images only)**; existing records, anchors and decisions are untouched. Accepted limitation: existing pairs do not reconsider new parent images.
10. Fly volume grows to **10 GB**.
11. Raw-image backups copy **only objects updated since the last backup**.
12. Trash is **purged after 30 days**.
13. The **"awaiting analysis" badge is enough** notification for the owner; no other channel.
14. **40x cannot be an overview level** (overview: 5x, 10x or 20x).
15. Upload objects are **included in dataset releases automatically** once analysed and reviewed.
16. Fly upload handling follows the researched recommendations (§9.3, UP-NFR3a): 64 MB per file, keep connections flowing, 20 s post-upload budget with 503 + `Retry-After`, and confirmation in phase 6.
17. Machine memory follows the recommendation: stay at 512 MB, load-test in phase 6, and move to 1 GB on any out-of-memory kill (UP-NFR2).
18. The dataset license is out of scope for this PRD; the stakeholder handles it separately.

### 13.2 Repository facts this design relies on
- Manifests and decisions reference raw images by path (§4). Hence the lock rule.
- `run_sample` rewrites an object's manifests. Hence incremental mode.
- `cropper.crop_filename` collides on equal stems. Hence UP-FR14.
- The hosted machine has 512 MB and a 4 GB volume with ~1.8 GB used. Hence UP-NFR2–4.
- `backup_fly.sh` does not back up raw images. Hence UP-FR40.

### 13.3 Author's recommendations (open to veto)
- How locks apply under decision 5: images **added** to an analysed object stay deletable and excludable until they are analysed. "No results" is judged per image (§5.2), not per object. This follows the decision's intent of protecting what results refer to.
- `mixed_resolution` as a **blocking** error, not a warning (UP-FR16).
- Same-stem refusal (UP-FR14); top-level objects only (§5.3); overview stored as `<L>x<ext>`.
- Exclusion marked by a **leading** `!` (`!name.ext`). The repo's existing files carry it mid-name (`10x_!1.bmp`); discovery accepts both.
- Limits: 64 MB/file, 50 MP, 1 GB reserve, 2 concurrent decodes, 320 px thumbnails.
- Header check with Pillow before the OpenCV decode.
- A cross-process file lock (UP-NFR6), which also closes the existing documented gap where `refresh_layout` and `/api/run` run without the app's lock.
- The publication notice for uploaders (UP-FR41).
- Incremental raw-image backups keyed on the audit log (UP-FR40).
- Single-file upload requests with a raw body instead of `multipart/form-data`: simpler on the stdlib server (no `cgi` module since Python 3.13) and easy to stream.

## 14. Open questions

### Answered (2026-10-27)

| # | Question | Answer | Where |
|---|---|---|---|
| 1 | Volume size | 10 GB | UP-NFR4 |
| 2 | Machine memory | Unsure → measure first, stay at 512 MB, 1 GB on an OOM kill | UP-NFR2 |
| 3 | Raw-image backup scope | Only objects updated since the last backup | UP-FR40 |
| 4 | Trash retention | Purge after a set time (30 days default) | UP-FR23a |
| 5 | Owner notification | The badge is enough | §13.1 #13 |
| 6 | 40x overview | No | UP-FR6 |
| 7 | Uploads in dataset releases | Yes, automatically | UP-FR41 |
| 8 | Fly upload limits | Researched: no documented size limit; 60 s (reported ~30 s) idle timeout | §9.3, UP-NFR3a |

### Follow-up round (2026-10-27)

| # | Question | Answer |
|---|---|---|
| 1 | 30-day trash retention | Confirmed |
| 2 | Dataset license | Out of scope for this PRD; handled separately |
| 3 | Fly behaviour per §9.3 | Accepted as correct; the phase 6 checks stay as routine confirmation |
| — | Q8 / Q2 handling | Use the recommendations (§13.1 decisions 16–17) |

### Still open

None.

## 15. Risks

- **Untrusted image parsing on a public endpoint.** Any passphrase holder can upload files that OpenCV and libtiff will decode. The header check, size caps, decode semaphore and up-to-date pinned libraries reduce the risk but do not remove it.
- **A shared role means a shared blast radius.** Any guest can delete any unanalysed upload. Trash plus the audit log make this recoverable, not preventable.
- **Hosted edits racing with the round trip.** The snapshot check in `sync_apply` refuses conflicting pushes, but it can still cost the owner a re-pull and re-run.
- **Incremental mode's limitation** (UP-FR32) can leave an existing tile paired with a worse parent than a newly added frame. Visible on the object page; a full re-run (existing local behaviour, with backup) remains possible but loses anchors.
- **Publishing collaborators' images.** Releases include upload objects automatically (decision 15). A collaborator could upload images they are not entitled to publish. The notice (UP-FR41) and the owner's review before each release are the only checks.
- **Incremental backups need the whole chain.** Restoring needs the newest copy of each object across dated backups. Deleting old backup folders can lose the only copy of an object that has not changed since (UP-FR40).
- **Fly proxy behaviour is not formally documented** (§9.3). A stricter idle timeout than reported would hit slow connections first.
- **Docs that need updating** (hosting runbook §0 and §§2–5, the setup screen's hosted hint text). Until they are updated they describe the hosted app as read-only for data.
