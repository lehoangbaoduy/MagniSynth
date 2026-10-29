# Object Folders, Image Upload and Raw-Image Viewing — Implementation Plan & Progress

**This document is updated continuously as work proceeds.** It reflects current, accurate status.
Spec: [upload_features_PRD.md](./upload_features_PRD.md). Process: [upload_features_master_prompt.md](./upload_features_master_prompt.md).
Pipeline history (Units A–U) stays in [magnification_images_prep_progress.md](./magnification_images_prep_progress.md).

---

## Status at a glance

Legend: `[x]` done and verified · `[~]` partly done (what remains is noted) · `[ ]` not started.

| Phase (PRD §12) | Unit / spec | Status |
|---|---|---|
| 0 — Environment, data, baseline | — | [x] **Done** |
| 1 — Object model | UP-1 / MAGNI-DOM-009 | [x] **Done** (workflow run 3 completed) |
| 2 — Viewing | UP-2 / MAGNI-DOM-010 | [x] **Done** (workflow run 4 completed) |
| 3 — Create / upload / delete / exclude | UP-3 / MAGNI-DOM-011 | [x] **Done** (workflow run 5 completed) |
| 4 — Incremental analysis | UP-4 / MAGNI-DOM-012 | [x] Done |
| 5 — Round trip (pull / push / backup) | UP-5 / MAGNI-DOM-013 | [x] Done |
| 6 — Hosted rollout | UP-6 | [x] Done — deployed 2026-10-28 (release v5), live checks passed; the confirm-screen fix `0d9a6f5` went live 2026-10-29 as release v6 (6.8); the Browse follow-up (MAGNI-DOM-014) as release v7 the same day |

Each unit goes through the harness-os pipeline: Constitution → Specification → Test Suite (RED observed by the gate) → Generate Code → Code Review (QA/QC plus security), then trace and record.

**Open actions:** none. PR #1 (the feature) and PR #2 (the Browse follow-up) are merged into `main`; the hook-permission change is committed (`1090a52`).

---

## Exit criteria (Definition of Done)

The feature is complete when **all** of the following are checked:
- [x] 1. Every PRD §11 acceptance item (1–16) passes (item 9 checked live on 2026-10-28).
- [x] 2. Every PRD §10 edge-case row has a test or a recorded verification (all 24; auto-stop during an upload checked live).
- [x] 3. Every PRD §2 goal is demonstrated end to end in a Playwright run on a scratch copy (local and hosted mode): see "End-to-end acceptance run" below.
- [x] 4. **UP-NFR1** is shown byte-for-byte: after the full flow (upload → incremental analysis → push), every pre-existing manifest record, crop, decision and Unit L label is unchanged, apart from appended records and refreshed layout fields: see "End-to-end acceptance run" below.
- [x] 5. The full suite passes (baseline 741 passed, 1 skipped; now **1252 passed, 1 skipped**); SAST (bandit) and SCA (pip-audit) show no unaddressed HIGH findings (re-checked 2026-10-28: bandit no HIGH in `magniprep/`, no MEDIUM+ in the phase 4–6 modules; pip-audit clean). *Re-check after every phase.*
- [x] 6. Docs are updated: hosting runbook, setup-screen hosted hint, and a pointer in the main progress log.

### §11 acceptance items
- [x] 1. Viewing (phase 2): thumbnails, viewer, cache hit. Covered by tests and Playwright.
- [x] 2. Create & upload layout (phase 3).
- [x] 3. Upload validation refusals (phase 3).
- [x] 4. Locks (phases 1 + 3).
- [x] 5. Trash & audit (phases 1 + 3).
- [x] 6. Incremental invariants (phase 4).
- [x] 7. Free-space guard (phase 3).
- [x] 8. Concurrency (phase 3).
- [x] 9. Hosted create/upload: done locally in phase 3 (tests + Playwright) and live in phase 6 (6.3).
- [x] 10. Sync snapshot (phase 5).
- [x] 11. UI / Playwright (phases 2, 3).
- [x] 12. Trash purge (phases 1 + 3).
- [x] 13. Backup selection (phase 5).
- [x] 14. Flow & timeouts (phases 2 + 3).
- [x] 15. Publication notice (phase 3).
- [x] 16. Real-data check (phase 4).

### §10 edge cases (each is required)
- [x] Two users create the same object name (3): concurrent create test → exactly one 201.
- [x] Two users upload the same file name (3): concurrent upload test → one 409, temp file removed.
- [x] Upload interrupted (3): short body → no visible file; the incoming sweep removes temp files older than 1 h.
- [x] Fly auto-stop mid-upload (3 / 6): handled as an interrupted upload (tests). Live: a 47.6 MB upload at 256 KiB/s (191 s) completed; HTTP traffic keeps the machine running, so auto-stop does not cut an active upload.
- [x] 16-bit / RGB / corrupt file (3): 415 tests.
- [x] Decompression bomb (2 + 3): the header-only refusal exists and is tested for viewing (`read_dimensions`, 413 on display). Upload refusal is phase 3.
- [x] Same stem, different extension (1 + 3): the rule `find_stem_collision` is done; the 409 at the API, and checking across all images of the level, are phase 3.
- [x] Higher level only as root files (3): upload refused with an explanation.
- [x] Upload while analysing (3): 409 while RunManager has the object queued or running.
- [x] Delete/exclude a locked image (1 + 3): the rule is done; the 409 at the API (manifests byte-identical) is phase 3.
- [x] Delete an object with results (1 + 3): 409.
- [x] `output/<name>` exists without a data folder (1 + 3): create refused (`output_exists` is done).
- [x] Guest deletes another guest's upload (3): allowed; audit line with the actor; item in trash.
- [x] Disk nearly full (3): patched `disk_usage` → 507 before reading.
- [x] Mixed resolution (3): a `mixed_resolution` structure error blocks Run.
- [x] Push while a guest edited (5): `sync_apply` refuses that object (unit + script tests; volume unchanged, snapshot kept).
- [x] Pull while uploading (3 + 5): only fully renamed files are visible (in-progress uploads live in `cache/incoming`, outside the object folder that is packed).
- [x] HTML/script in names (1 + 2): the rules reject such names, and the object page and Browse use `textContent` only (page-script assertion + security review). The builder UI keeps this in phase 3.
- [x] Excluded image already recorded (1): locked by its `excluded_input` reference (test).
- [x] Incremental twice, nothing new (4): no-op test (no file changes; the CLI says "no new images" and exits 0).
- [x] Upload connection stalls (3): per-read timeout plus an overall minimum-rate deadline: server-side read timeout → temp file discarded.
- [x] Decode semaphore queue (2): 20 s wait → 503 + Retry-After, on every image route and the manual-anchor and reprocess actions (tests).
- [x] Restore after purge (5): documented in the runbook (§4): trash within 30 days, otherwise the newest backup copy (one-line listing, tested).
- [x] Backup run interrupted (5): test that the marker does not advance (failed raw copy, failed `reviews/` transfer).

---

## Phase 0 — Environment, data, baseline
- [x] `uv` 0.13.6 installed to `~/.local/bin` (stakeholder-approved). `.venv/` is Python 3.12.16 (matches `deploy/Dockerfile`) with exact pins from `requirements-dev.txt`, plus `pip install -e .`. `~/.local/bin/pytest` links to `.venv/bin/pytest`, so a bare `pytest` is gate-observable.
- [x] Data pulled read-only from Fly (`magnisynth-review`; machine started for the transfer; nothing written to the volume):
  - raw images → repo `magnification images/` (gitignored): 86 files, 1,344,003,057 bytes, matching the volume's byte total exactly;
  - `output/` + `reviews/` → `~/magnisynth-data/snapshot-2026-10-27/`.
- [x] **That snapshot is a backup** (stakeholder decision). Its raw images are a real copy, not a link. It is read-only (`chmod -R a-w`), with `SHA256SUMS` over 243 files. Real-data checks copy from it into the session scratchpad and never use it directly.
- [x] Baseline recorded: **741 passed, 1 skipped** (the skip is `test_export_dataset`'s optional Hugging Face `datasets` import).
- [x] Harness gate repaired with the stakeholder: database baseline reconciled, daemon mount recreated, hooks made executable.
  - [x] Hook mode change committed (`1090a52`, 2026-10-27).
- Notes:
  - The live decisions log on Fly has 243 lines vs 213 in the git-tracked `reviews/review_decisions.jsonl` (left untouched).
  - There is an unexplained `/data/.image-cache/` on the Fly volume (2026-10-13; nothing in the code refers to it). Not touched; it won't collide with `/data/cache`.

## Phase 1 — Object model (Unit UP-1, spec MAGNI-DOM-009)
Pure, file-system-level logic with no HTTP or UI.
- [x] 1.1 Config: `magniprep/upload_config.py`, `tests/test_upload_config.py`. UP-NFR7: every limit in one typed config.
- [x] 1.2 Names: `magniprep/object_names.py`, `tests/test_object_names.py`. UP-FR7, 11, 12, 14; Windows-reserved names.
- [x] 1.3 State & locks: `magniprep/object_state.py`, `tests/test_object_state.py`. §5.1 states, §5.2 lock rule (fail-safe), listing, UP-FR8.
- [x] 1.4 Trash & purge: `magniprep/object_trash.py`, `tests/test_object_trash.py`. UP-FR23, 23a.
- [x] 1.5 Audit log: `magniprep/upload_audit.py`, `tests/test_upload_audit.py`. UP-FR24.
- [x] 1.6 Status CLI: `magniprep/object_status.py`, `tests/test_object_status.py`. UP-FR34.
- [x] 1.7 Ignore files: `.gitignore`, `.dockerignore` (trash/, cache/, .sync/).
- [x] Verify: 186 unit tests; real Honeybee/Hydrilla states on a scratch copy (both `analysed`, all images locked).
- [x] Code + security review; all in-scope findings fixed test-first (decision 42).

## Phase 2 — Viewing (Unit UP-2, spec MAGNI-DOM-010)
- [x] 2.0 Dependency fix, **pulled forward from 3.0**: `requirements.txt` pillow 12.3.0 → 13.0.0 (38 CVEs); pip-audit clean.
- [x] 2.0b Image header, **pulled forward from 3.2**: `magniprep/image_header.py`, `tests/test_image_header.py`. Header only; decompression-bomb refusal; parsers restricted to BMP/TIFF/JPEG/PNG.
- [x] 2.1 Decode limiter: `magniprep/decode_limiter.py`, `tests/test_decode_limiter.py`.
- [x] 2.2 Thumbnails: `magniprep/thumbnails.py`, `tests/test_thumbnails.py`. Cache, prune, pixel guard, write-failure tolerance.
- [x] 2.3 Routes: `magniprep/object_routes.py`; `magniprep/review_app.py`; `tests/test_object_view.py`, `tests/test_object_view_endpoints.py`.
  - `GET /api/object` and `GET /images/raw` (thumbnail or full only).
  - The limiter wraps **every** decode, including the existing `/images/*` routes and the manual-anchor and reprocess actions.
  - `--cache-root` / `--trash-root`, refused inside the data root.
- [x] 2.4 Object page UI: `magniprep/review_ui_object.py`, `magniprep/review_ui_setup.py`. Open button, state tags, grid, badges, viewer, focus, placeholder on failure.
- [x] Verify: Playwright on a scratch copy (local): object page, viewer, Esc focus, 360 px, browse tags.
  - Hosted viewing is covered by HTTP tests (401 without a session; 200 with one). A hosted Playwright pass is folded into phase 3's hosted run.
- [x] Code + security review; all MEDIUM and the in-scope LOW findings fixed test-first (decision 82).

## Phase 3 — Create / upload / delete / exclude (Unit UP-3, spec MAGNI-DOM-011)
- [x] ~~3.0 Dependency fix~~: done in 2.0.
- [x] 3.1 File lock: `magniprep/file_lock.py`, `tests/test_file_lock.py`. UP-NFR6.
- [x] ~~3.2 Image header~~: done in 2.0b.
- [x] 3.3 Upload pipeline: `magniprep/uploads.py`, `tests/test_uploads.py`. UP-FR13–17, UP-NFR3/3a: stream to `incoming/`, sha256, validation, atomic place, in-flight space accounting, read timeout.
- [x] 3.4 Object actions: `magniprep/object_actions.py`, `tests/test_object_actions.py`. UP-FR6, 8, 15, 18–22, 27. Also, from the UP-1 review:
  - un-exclude: collision check and rename under the lock;
  - refuse mutations while an analysis runs;
  - same-stem check across all images of the level;
  - case-insensitive create conflict;
  - validate the guest name before logging;
  - cap the audit log size.
- [x] 3.5 Structure check: `magniprep/folder_browser.py`, `tests/test_folder_browser.py`. UP-FR16 `mixed_resolution`.
- [x] 3.6 Routes & sweeps (sweeps live in `magniprep/maintenance.py`): `magniprep/object_routes.py`, `magniprep/review_app.py`, `magniprep/hosted.py`, `magniprep/run_manager.py`; `tests/test_object_mutation_endpoints.py`.
  - POST routes (§8);
  - the file lock on the existing write routes;
  - purge + incoming sweep + thumbnail prune (startup + hourly);
  - UP-FR26, UP-FR27.
- [x] 3.7 Builder UI: `magniprep/review_ui_object.py`, `magniprep/review_ui_setup.py`. UP-FR6, 9, 10, 20 (two-step delete), 22, UP-FR41 notice.
- [x] 3.8 Security tests: `tests/test_upload_fuzz.py` (Hypothesis; add to `requirements-dev.txt`), `tests/test_upload_dast.py`.
- [x] Verify: §11 items 2–5, 7–9, 11, 14, 15 covered by tests; Playwright local + hosted; bandit and pip-audit clean.
- [x] Code + security review; all HIGH/MEDIUM and the in-scope LOW findings fixed test-first (decision 142).

## Phase 4 — Incremental analysis (Unit UP-4, spec MAGNI-DOM-012)
- [x] 4.1 Incremental runner: `magniprep/incremental.py`, `tests/test_incremental.py`. UP-FR28–32, UP-NFR1, UP-NFR5. `pipeline.run_sample` now writes under the file lock (UP-NFR6).
- [x] 4.2 CLI: `magniprep/cli.py`, `tests/test_cli.py`. UP-FR33 `--sample`, `--incremental`. The runbook warning about the bare CLI is phase 5 (5.4).
- [x] 4.3 Local Run: `magniprep/run_manager.py`, `tests/test_run_manager.py`. UP-FR25 (`new_images` → incremental automatically); never on the hosted app.
- [x] Verify: §11 items 6 and 16 (real-data scratch check).
- [x] UP-FR32 note on the object page next to the "new images" banner: already present since phase 3 ("Images that were already analysed are not re-checked against the new ones.").

## Phase 5 — Round trip (Unit UP-5, spec MAGNI-DOM-013)
- [x] 5.1 Sync snapshot + apply: `magniprep/sync_apply.py`, `tests/test_sync_apply.py`. UP-FR35 step 4, UP-FR37.
- [x] 5.2 Backup selection: `magniprep/backup_select.py`, `tests/test_backup_select.py`. UP-FR40.
- [x] 5.3 Scripts: `plan/pull_uploads_fly.sh`, `plan/push_results_fly.sh`, `plan/backup_fly.sh` (+ shared `plan/fly_sync_common.sh`); `tests/test_sync_scripts.py` (stubbed `flyctl`). UP-FR35–40.
- [x] 5.4 Runbook: `plan/hosting_runbook.md`. §0, §1, §3 (CLI warning, UP-FR33), §4 (raw backups, restore, purge), §5 (publication), new §6 (round trip, auto-stop keepalive).
- [x] Verify: §11 items 10 and 13.
- [x] Live run against Fly: done after the phase 6 deploy (6.6: live pull and push through `sync_apply`).

## Phase 6 — Hosted rollout (Unit UP-6) — **requires stakeholder go-ahead**
- [x] 0. Pre-deploy backup of the live `reviews/` + `output/` (read-only tar): `~/magnisynth-backups/pre-phase6-20261027-195703` (247 decision lines, 6 manifests, 452 MB). Raw images on the volume were unchanged (no uploads existed) and match the local copy.
- [x] 6.1 `deploy/Dockerfile` CMD flags (`--cache-root /data/cache --trash-root /data/trash`); `fly.toml` `initial_size = "10gb"`; `tests/test_deploy_config.py`.
- [x] 6.2 `flyctl volumes extend` to 10 GB (2026-10-27, no restart; `/data` now 9.8 G, 7.6 G free). Fly reports scheduled daily volume snapshots, retention 5.
- [x] 6.3 Deployed 2026-10-28 as release v5 (the stakeholder allowed the command after the auto-mode classifier first refused it). The app runs with `--cache-root /data/cache --trash-root /data/trash`. Smoke test from outside Fly with `plan/smoke_upload_fly.py`: all checks passed (signed-out 401s, guest sign-in, create, uploads, object page, thumbnail, delete).
- [x] 6.4 Throttled large upload (§9.3): a 47.6 MB image (the 50-megapixel cap makes 64 MB impossible for an 8-bit image) at 256 KiB/s finished in 191 s through Fly's proxy (201). Also passed on the local container.
- [x] 6.5 Memory load test (UP-NFR2):
  - Live: uploads + 6 parallel full-size views of the largest images, all served (slowest 6.1 s). The app's peak RSS was 178 MB and the machine did not restart.
  - Local Docker at `--memory 512m`: 191 MB peak, no OOM kill.
  - **Decision: stay at 512 MB.**
- [x] 6.6 First live raw-image backup (`plan/backup_fly.sh`): `reviews/` + `output/` arrived through the checked transfer. The smoke-test object (created and deleted) was skipped with the WARNING. The marker is set to `2026-10-28T00:19:12.077217+00:00`, at `~/magnisynth-backups/20261027-201948`.
  - A live `pull_uploads_fly.sh` ran the machine's `sync_apply status` (nothing to pull); `push_results_fly.sh` reported nothing to push.
  - The smoke-test object was later removed from `/data/trash` over SSH (51 MB freed); its change-log lines stay (append-only).
- [x] 6.7 v6 preparation (2026-10-29):
  - Backup `~/magnisynth-backups/20261029-120309` (247 decision lines, 6 manifests). It includes the raw copy of Hydrilla Verticillata Leaf after a guest's 40x upload. The marker is `2026-10-29T16:00:26.386966+00:00`.
  - Hosted wording check: the deploy image built from `0d9a6f5`, run in hosted mode on a scratch copy of that backup behind a local TLS front, so the browser sends an `https://` Origin as on Fly. The confirm screen for Hydrilla (analysed, 1 new image) reads "already analysed — opens its results; 1 new image(s) await the owner's machine". Release v5 still shows "already analysed — reuse" there.
  - Full suite: 1252 passed, 1 skipped.
- [x] 6.8 Deployed 2026-10-29 as release v6 (`flyctl deploy --config deploy/fly.toml --dockerfile deploy/Dockerfile .`, allowed by the stakeholder after the auto-mode classifier refused it). The machine was idle beforehand.
  - Smoke test (`plan/smoke_upload_fly.py`): all checks passed (signed-out 401s, guest sign-in, create, uploads, object page, thumbnail, a 47.6 MB throttled upload in 191 s, 6 parallel full-size views with the slowest at 6.6 s, delete). No OOM or restart in the logs. One proxy "could not wake up machine" timeout came at the start; the retried request worked.
  - Live confirm screen: Hydrilla reads "already analysed — opens its results; 1 new image(s) await the owner's machine"; Honeybee (no new images) "already analysed — reuse". Analysis was not started.
  - The smoke-test object was removed from `/data/trash` over SSH afterwards (51 MB).

---

## Progress log

(Newest last. Each unit records spec/run ids, RED/GREEN, review findings and design decisions.)

### Unit UP-1 — Object model
Status: **Done** (2026-10-27; workflow run 3 completed).

**Harness infrastructure, resolved with the stakeholder.** Three independent faults stopped the gate from observing test runs:
1. **Recreated harness database.** It had no MagniSynth config baseline; the stakeholder ran `bash ~/projects/harness_os/bin/harness reconcile-config ~/projects/MagniSynth`. The wrapper itself had lost its execute bit.
2. **Empty projects mount in `harness_gate_daemon`.** `/workspaces` was an empty tmpfs, because the bind mount failed at container start. Fixed by `docker compose up -d --force-recreate --no-deps harness_gate_daemon`, run by the stakeholder; the auto-mode classifier refused it for Claude as a shared resource.
3. **Hook scripts not executable.** `.claude/hooks/*.sh` were committed as mode `100644`, so Claude Code could not run `enforce-gate.sh`; hook errors are non-blocking, so this failed silently. A `chmod +x` by Claude was reverted by the now-active `post-bash-revert.sh` (correct anti-tamper behaviour). The stakeholder ran `chmod +x` and staged the files. The mode change was committed in `1090a52`.

After those fixes the gate observed RED (6 collection errors) and advanced run 3 to *implement*.

**Implementation:**
- `magniprep/upload_config.py`, `object_names.py`, `object_state.py`, `object_trash.py`, `upload_audit.py`, `object_status.py`; `.gitignore` / `.dockerignore` gain `trash/`, `cache/`, `.sync/`.
- Implemented directly rather than via the suggested `orch-add-feature` skill (decision id 14, rationale recorded).
- **147 new tests pass; full suite 888 passed, 1 skipped** (baseline 741 + 147).

**Real-data check (scratch copy of the backup's `output/`):** `object_status` reports both real objects `analysed`, with every image locked. Counts per level match the pipeline log exactly: Honeybee 1 × 5x, 11 + 4 excluded × 10x, 41 × 20x; Hydrilla 1 / 6 / 22.

**Security tooling:**
- bandit on the six new modules: no findings.
- pip-audit on `requirements*.txt`: **38 known vulnerabilities, all in `pillow 12.3.0`, fixed in 13.0.0.** Pillow is not imported by `magniprep` today, but Phase 3 will use it to read headers of untrusted uploads (UP-FR13). So **upgrading the pin to `pillow>=13.0.0` is now step 3.0 of Phase 3**, with a scikit-image compatibility check.

**Code review** (code-reviewer as the required gate, plus security-reviewer, run in parallel): **no CRITICAL or HIGH findings.** All MEDIUM/LOW findings in this unit's scope were fixed test-first: 39 regression tests, with RED observed by the gate before the fix.

| Finding | Fix |
|---|---|
| Lock fail-safe gaps: an empty `[]` / `{}` / wrong-shaped manifest left images unlocked; `RecursionError` from a deeply nested file escaped | All of these now raise `ManifestUnreadableError`, which locks every image |
| `output/<name>/` existing without manifests (analysis in progress or interrupted) left images unlocked | Every image is locked, and the problem is stated |
| Object names not confined in `object_status` | `""`, `.`, `..`, absolute, NUL and symlink-out names → `ObjectNotFoundError`, via `folder_browser.confine`; hand-made names are not forced through the upload allow-list |
| Unreferenced extra lowest-level images stayed "new" forever | Lowest-level images never count as new: they have nothing to pair with |
| `object_status` CLI aborted on one bad folder (probe: a symlink out of the root) | Per-object isolation: an `error` row instead; folders resolving outside the root are skipped |
| `quote()` never encodes `_`, so object `a__2` was logged as `a` on purge (confirmed by probe) | `_` encoded explicitly as `%5F` |
| Same-second trash race; a folder move could nest inside an existing entry | Entry reserved atomically with `mkdir`; a folder replaces the empty reservation with one `rename`; a file frees it first (a racing `mkdir` makes the rename fail loudly) |
| Purge: naive `now` and negative retention not checked; one failing entry aborted the run | Guards added; per-entry `OSError` is isolated and audit-logged as `failed: …` |
| Torn last audit line glued onto the next entry; non-UTF-8 crashed the read | Append starts on a fresh line; read uses `errors="replace"` |
| Windows device names (`CON`, `nul.bmp`, …) accepted | Rejected in both validators (data is pulled to Windows machines) |

**Deferred to Phase 3 (routes), each now an explicit task there:**
- un-exclude must check for a collision and rename atomically under the lock (otherwise it can overwrite a retake);
- refuse mutations while an analysis runs;
- check same-stem collisions across **all** images of the magnification, including a root-level file of that level, not just the target folder;
- case-insensitive name conflict on create;
- guest-name validation before it reaches the audit log;
- audit-log size cap.

**Final state:**
- 186 unit tests; full suite **927 passed, 1 skipped** (observed by the gate); bandit clean; the real-data check still shows both objects `analysed`.
- Module sizes are 62–197 lines.
- Harness workflow run 3 **completed**: decisions 14 (implement), 42 (review), 43 (finalize); trace edges 1–3.
- **Process slip, recorded honestly:** one test run was piped through `tail`. The gate recorded the pipe's exit code (0), closing the gate while 7 tests were failing. The next edit was correctly refused, and a bare re-run recorded the genuine RED. That trap is already documented in the main progress log; tests are always run bare now.

- Constitution read (`get_constitution`, v1.0.0).
- Spec `MAGNI-DOM-009` registered (id 4, domain). It includes the `ObjectLifecycle` state machine. Domain-spec transitions accept only `from`/`to`, so event names live in this doc and in the PRD.
- Workflow `new-feature` run 3: spec → risk done (assessment id 3: **medium**, `gated-path`; required gates `spec, tests, review:code`).
- `generate_tests` enumerated 20 lifecycle cases (7 valid, 13 invalid), all encoded in `tests/test_object_state.py::TestLifecycleTable`. Each valid transition is also produced by real file-system changes (`TestDerivedTransitions`).
- Tests written:
  - `tests/test_upload_config.py`
  - `tests/test_object_names.py`
  - `tests/test_object_state.py`
  - `tests/test_object_trash.py`
  - `tests/test_upload_audit.py`
  - `tests/test_object_status.py`
- Bare `pytest` runs (one per file set, then the whole suite) both failed as expected with `ModuleNotFoundError` for all six new modules.
- **Blocker:** the gate recorded neither run, and `workflow_status` stays at `establish_red_phase`. Read-only inspection of the harness database (`harness_postgres`) shows it was recreated on 2026-10-27 15:46 UTC and is shared with another project:
  - `test_runs` is empty, so no MagniSynth test run was recorded;
  - `config_checksums` is empty, so nothing exists for gated writes to verify against (CONST-CORE-004).
  - The project therefore needs a human `harness init` / `harness reconcile-config` against the new database, and possibly a session restart so `.claude/hooks/enforce-gate.sh` loads.
  - No implementation code has been written, and no gate was bypassed.

### Unit UP-2 — Viewing
Status: **Done** (2026-10-27; workflow run 4 completed; decisions 56 implement, 82 review, 83 finalize; trace edges 4–7).

- **Pipeline:** spec `MAGNI-DOM-010` (id 5, depends on `MAGNI-DOM-009`); workflow run 4. Risk assessment id 4: medium, `gated-path`.
  - RED was observed twice. The first run happened before I polled the workflow into its tests stage, so the RED had to be repeated.
  - Implement decision id 56.
- **Step 2.0 (pulled forward from Phase 3):** Pillow pin 12.3.0 → **13.0.0**, because the new header reader uses Pillow. scikit-image 0.26 imports fine, and pip-audit reports **no known vulnerabilities**.
- **New modules:**
  - `magniprep/decode_limiter.py`: shared semaphore; `DecodeBusyError` carries a Retry-After value.
  - `magniprep/image_header.py`: Pillow header only; decompression-bomb headers raise `ImageTooLargeError`.
  - `magniprep/thumbnails.py`: cache under `<cache_root>/thumbs/`, keyed by sha256 of path, size, mtime and size limit; atomic writes; a cache hit needs no decode slot.
  - `magniprep/object_routes.py`: `object_view`, `raw_image_path` (serves only paths the object itself lists), `annotate_browse_states`.
  - `magniprep/review_ui_object.py`: the object page; `textContent` only.
- **Edits:**
  - `review_app.py`:
    - `GET /api/object` and `GET /images/raw`;
    - **the limiter now also wraps the existing `/images/crop|high|low` decodes**, answering 503 + `Retry-After` when busy;
    - `/api/browse` entries carry `state` and `object_name`;
    - `run_server` takes `upload_config`, `cache_root`, `trash_root` (defaults are siblings of `output/`) and refuses a side folder inside the data root; CLI flags `--cache-root` and `--trash-root`.
  - `review_ui_setup.py`: `object` screen, Open button and state tag.
  - `object_state.py`: `list_image_paths`.
  - `upload_config.py`: `ensure_outside_data_root`.
- **Tests:** 53 new; full suite **980 passed, 1 skipped**. bandit: one LOW false positive in pre-existing code (the env-var *name* `MAGNIPREP_PASSPHRASE`).
- **Playwright** (local server on a scratch copy of the backup; real images linked read-only; screenshots in `.playwright-mcp/up2-*.png`):
  - Browse shows an "analysed" state tag and Open button for both real objects.
  - The Honeybee object page shows real thumbnails, 5120×3840 px, 18.8 MB each, and the overview/excluded/analysed badges. The 10x level lists 15 images (11 + 4 excluded, dimmed).
  - Clicking a thumbnail opens the native 5120×3840 capture, with the level's 15 images as tabs.
  - Esc closes the viewer and returns focus to the thumbnail.
  - At 360 px there is no horizontal overflow (scroll width 345 = client width).
  - Back returns to the setup screen.
  - The only console error is a pre-existing favicon 404.
- **UX wart noted:** Browse shows both "already analysed" (existing tag) and "analysed" (new state tag) for analysed objects.
- **Code review** (code-reviewer + security-reviewer in parallel; the security reviewer ran live DAST probes on local and hosted servers): **no CRITICAL or HIGH findings.**
  - Traversal probes never left the data root: encoded `..`, NUL, absolute paths, symlinked object/subfolder/file, cross-object paths, double encoding.
  - Hosted routes answer 401 without a session and 403 for a foreign Host.
  - Fixed test-first (17 regression tests, RED observed by the gate):

  | Finding | Fix |
  |---|---|
  | MEDIUM: decode memory not bounded (the full array lived on through JPEG encode and socket write) | Encode inside the limiter slot; the array is freed before the write |
  | MEDIUM: manual-anchor preview/apply and reprocess decoded outside the limiter | Wrapped; 503 + Retry-After when busy |
  | MEDIUM: no pixel guard before decoding (an oversized file already on disk could allocate ~1 GB on the 512 MB machine) | `read_dimensions(max_upload_pixels)` before every live decode and thumbnail; 413 |
  | LOW: arbitrary raw widths decoded uncached | Raw route serves the thumbnail (default) or `full=1` only, else 400 |
  | LOW: thumbnail cache never pruned; a failed cache write gave 404 | `prune_thumbnails` (`thumbnail_retention_days` = 30, at startup; hourly sweep with phase 3); the image is still served |
  | LOW: a symlink inside an object could serve another object's file (and the registry-parent concern) | Raw serving confined to the object's own folder |
  | LOW: header reads not confined; browse state lookups uncapped | Confined; state only for the first 100 object entries (all remain openable) |
  | Defence in depth | Pillow parsers restricted to BMP/TIFF/JPEG/PNG |
  | UI | Label-in-name for Open; focus moves to the object heading; duplicate "already analysed" tag removed; one "new images awaiting analysis" wording; thumbnail retries once, then shows a placeholder |
  | Found while fixing | A non-latin-1 character ("≤") in an HTTP reason phrase crashed the response; replaced with `<=` |

  - Accepted, not fixed: duplicate folder scan in `object_view` (minor); the pre-existing absolute data-root path in hosted `/api/browse` (information only).
  - Re-verified in Playwright on the real-data copy: deduplicated tags, label-in-name, focus on the heading, and all 29 Hydrilla thumbnails loaded on a cold cache (no placeholders). Full suite **997 passed, 1 skipped**.


### Unit UP-3 — Create / upload / delete / exclude
Status: **Done** (2026-10-27; workflow run 5 completed; decisions 108 implement, 142 review, 143 finalize; trace edges 8–10).

- **Pipeline:** spec `MAGNI-DOM-011` (id 6; includes the `UploadLifecycle` state machine); workflow run 5. Risk id 5: medium, `gated-path`. A security review is still run, because guests write files. RED was observed after the tests stage was entered.
- **New modules:**
  - `file_lock.py`: `flock` on `<output_root>/.write.lock`, with a timeout.
  - `uploads.py`:
    - `check_length` (400/413, ASCII digits only);
    - `SpaceGuard` (counts in-flight uploads; 507);
    - `receive` (streamed into `cache/incoming/*.part` with sha256; short body → 400, stall → 408; the temp file is always removed);
    - `validate_image` (header pixel check → 413, then `load_grayscale` in a decode slot → 415 with a plain message);
    - `place` (`os.link`, so it never overwrites → 409);
    - `sweep_incoming`.
  - `object_actions.py`: `create_object`, `upload_image`, `delete_image`, `delete_object`, `set_excluded`, all behind `_preflight` (top-level object only; not busy; change log not full).
  - `maintenance.py`: purge, incoming sweep and thumbnail prune, run at startup and every `maintenance_interval_seconds`; one failing sweep never kills the thread.
- **Edits:**
  - `folder_browser.py`: `mixed_resolution` error (header reads; excluded images ignored).
  - `hosted.py`: UP-FR26 wording.
  - `run_manager.py`: `is_busy`.
  - `upload_config.py`: `upload_read_timeout_seconds` = 30, `audit_log_max_bytes` = 50 MiB, `maintenance_interval_seconds` = 3600.
  - `review_app.py`:
    - `POST /api/upload` (octet-stream, socket read timeout, never behind `write_lock`);
    - `POST /api/object/{create,delete,delete-image,exclude}`;
    - **the existing write routes now also take the cross-process file lock** (503 on timeout);
    - `SpaceGuard` and the maintenance thread are started in `run_server`.
  - `review_ui_object.py` / `review_ui_setup.py`:
    - New object form and upload panel, both with the publication notice;
    - sequential XHR uploads with progress, plus drag-and-drop;
    - two-step Delete and Delete object;
    - Mark/Unmark excluded, only on unlocked images;
    - a `beforeunload` warning;
    - the hosted hint rewritten.
  - `requirements-dev.txt`: `hypothesis==6.170.12`.
- **Deferred UP-1 review items, all done:**
  - un-exclude checks for a collision and creates the new name without overwriting (hard link + unlink);
  - mutations are refused while an analysis runs;
  - same-stem check across all images of the level, root files included;
  - case-insensitive create conflict;
  - change-log size cap;
  - the guest name was already validated by `passphrase_gate.clean_identity` before reaching the log.
- **Tests:** 188 new or changed in this phase: file lock (cross-process), uploads, object actions, maintenance, HTTP endpoints, DAST probes, Hypothesis fuzzing, mixed resolution, config. Full suite **1117 passed, 1 skipped**.
  - Two older expectations changed on purpose: the Phase 2 fixture now uses one resolution, and the hosted refusal wording now also mentions the owner's machine.
- **Code + security review** (parallel; the security reviewer ran live DAST against hosted mode): code review verdict WARNING (1 HIGH, 4 MEDIUM, 6 LOW); security review 0 CRITICAL/HIGH, 3 MEDIUM, 3 LOW. Traversal, auth, CSRF, bombs, XSS and leaks were all clean. Fixed test-first:

  | Finding | Fix |
  |---|---|
  | HIGH: an overview could be added to an analysed object | Refused once results exist (re-checked under the lock) |
  | MEDIUM: `/api/run` was not atomic with the busy check | `run_manager.start` runs under the write lock |
  | MEDIUM: slowloris | Overall minimum-rate deadline (16 KiB/s, ≥ 60 s; 408) plus a 60 s per-request socket timeout on every connection |
  | MEDIUM: a guest could fill the change log, trash or disk | Hosted per-client-address `WriteBudget` (300 changes, 2 GiB per hour; 429 + Retry-After); max 4 concurrent uploads (503); trash cap 2 GiB (507) |
  | MEDIUM: the maintenance thread was never stopped; the purge was unlocked | Stopped on `server.shutdown()`; the purge takes the write lock and skips a round if busy |
  | LOW: a symlinked level folder could be written through | Never written through; containment re-checked |
  | LOW: exclude was two steps | One atomic `os.rename` under the lock |
  | LOW: a failed audit write left a placed file | The upload is rolled back |
  | LOW: maintainability | `_locked` simplified; `INCOMING_DIR` is a single constant |

  - Accepted, not fixed: `overview_mag` is not stored at create (the level is chosen at overview upload); free-text guest names (JSON-escaped, `guest:` prefix); content/extension mismatch (harmless); `review_app.py` growth (pre-existing debt).
  - The CLI and `sync_apply` taking the file lock are scheduled in phases 4–5.
  - New module `magniprep/rate_limit.py`; new config fields `upload_min_rate_bytes_per_second`, `max_concurrent_uploads`, `max_changes_per_hour`, `max_upload_bytes_per_hour`, `trash_max_bytes`. Full suite **1135 passed, 1 skipped**.
- **Playwright** (scratch server on an *empty* scratch data root, so the real images are never touched; screenshot `.playwright-mcp/up3-builder.png`):
  - Local: create "Test Wasp (left), v1" → overview upload stored as `5x.bmp` → the form switches itself to "images at 10x" → two 10x uploads succeed while a 16-bit PNG is refused with "only 8-bit images are accepted…" → state "Awaiting analysis".
  - Local, continued: Mark excluded renames to `!10x_2.bmp` with Unmark offered → two-step Delete ("Click again to confirm") → the file lands in a timestamped trash entry; the change log has one attributed line per action; no temp files are left.
  - Hosted (passphrase): the guest sees the new hint and New object…; the guest's upload shows "uploaded by guest:Ana".

### Unit UP-4 — Incremental analysis
- **Harness:** spec `MAGNI-DOM-012`, workflow run 6, risk medium. RED observed (`magniprep.incremental` missing), then GREEN on the full suite. Implement decision id 149.
- **Code:**
  - `magniprep/incremental.py` (new): `run_sample_incremental`.
    - Only unreferenced images are analysed: new images above the lowest level are paired with every lower level, with all images there (old and new) as candidates; new `!` images get `excluded_input`.
    - Registration runs unlocked. Under `output_write_lock`, the references are re-read (nothing is ever duplicated), every merged manifest is computed, then all are written.
    - Layout fields are refreshed for the object (UP-FR30); a pair folder is rewritten only if something changed.
    - The debug log `output/<object>/debug_log_<run_id>.jsonl` holds only the new records.
    - No results → `ValueError`; unreadable results → `ManifestUnreadableError`; nothing new → `[]` with no write.
  - `pipeline.py`: `run_sample` split into `load_sample_images`, `level_scoped_record`, `resolve_or_error` and `records_for_pair` (same records, same order). Its manifest writes take the file lock. Load-error reasons now use data-root-relative paths.
  - `manifest.py`: `write_manifest_json` is atomic (temp file + `os.replace`), for every writer.
  - `cli.py`: `--sample` (repeatable; unknown name → exit 2), `--incremental` (needs `--sample`, exit 2 otherwise), `--run-id` validated (it becomes a file name), per-object isolation.
  - `run_manager.py`: `new_images` objects run the incremental runner instead of being reused; an explicit Re-run still uses the full runner (with backup). `analyse_new_images=False` on the hosted app.
- **Tests:** 29 new (incremental 15, CLI 8, RunManager 6) plus 1 hosted. Full suite **1164 passed, 1 skipped**.
- **Code + security review** (parallel, then a code-reviewer re-check of the fixes: no blocking findings). Fixed test-first:

  | Finding | Fix |
  |---|---|
  | HIGH (security): a guest could upload into an analysed object and then Run it, so the hosted machine analysed it (CPU/OOM) | Hosted `RunManager(analyse_new_images=False)`: such objects are only opened (UP-FR26); test via the hosted HTTP route |
  | MEDIUM: a same-stem image would overwrite an existing crop (crop names use the stem) | The new image gets an `error` record asking to rename it; nothing is analysed or written for it |
  | MEDIUM: absolute server paths in load-error reasons, shown to hosted visitors | Data-root-relative reasons |
  | MEDIUM (code): non-atomic manifest writes; partial writes across pair folders | Atomic `write_manifest_json`; all merges computed before the first write |
  | MEDIUM: an external object named like a data-root folder could take that folder's state | Registered external names are never incremental |
  | MEDIUM/LOW: CLI isolation, `--run-id` traversal, `min()` on no levels, `OSError` in the state check | Fixed |

  - Rejected: "a level with only excluded images is dropped" (discovery keeps such levels; a test proves the record lands and a second run is a no-op).
  - Accepted, not fixed:
    - incremental loads every image of the object, like `run_sample` (layout needs them; local only now);
    - an image that failed to load stays locked with its `error` record (same as a full run; the owner fixes files by hand);
    - a brand-new level *below* the existing lowest one is not analysed (documented here; needs a full re-run).
- **Real data (scratch copies only; snapshot and live data untouched):**
  - Honeybee + a copy of `20x-14.tif` as `20x-99.tif`, run with `--sample … --incremental`, took 3 min 47 s. The image showed as `new_images (1 new)`.
    - Records in all three pair folders are identical apart from the layout fields; the 22 manual anchors were kept.
    - No existing crop changed; only two new crops were added.
    - The new records reproduce `20x-14`'s boxes, low image and method exactly.
  - Hydrilla, rebuilt as "Hydrilla rebuilt" through the app's HTTP routes: create → 29 uploads → `awaiting_analysis`. Then the local Run (about 121 s) → `analysed`.
    - Its 50 records match the original's count.
    - All 38 records that are not manual anchors in the original match on crop box, status and low image.
    - The other 12 were manual anchors there.

### Unit UP-5 — Owner round trip
- **Harness:** spec `MAGNI-DOM-013`, workflow run 7, risk medium. RED observed (modules missing), then GREEN on the full suite. Implement decision id 157.
- **Code:**
  - `magniprep/sync_apply.py` (new):
    - **Transfer:** `pack`/`unpack` stream tar files. Only folders and regular files travel (opened with `O_NOFOLLOW`; hard links are sent as content). Each object ends with a `.sync-complete` marker holding its file count and size. `unpack` refuses traversal, links, devices, other objects, a missing or mismatched marker, more than 200,000 entries, and anything that would leave less than 1 GiB free.
    - **Snapshots:** `.sync/snapshots/<quoted name>.json`.
    - **Pull:** `pull_raw` merges without deleting, and a replaced local file goes to `.sync/replaced/`. `pull_output` replaces local results (the old copy goes to `.sync/replaced/`) and records the snapshot of the volume's manifests.
    - **Apply:** `apply_object` checks the results, including crop paths (`output/<object>/…`, never absolute). Under the file lock it restores any results an interrupted apply set aside, answers "already up to date" for a retry, compares against the snapshot (refusing on any difference), then hands the files to the output folder's owner and swaps by rename. Working folder: `<data>/.sync-apply/`.
    - **CLI:** volume-side commands (`status`, `pack-raw`, `pack-output`, `pack-part`, `apply`) and local commands; object names travel as base64.
  - `magniprep/backup_select.py` (new): objects with `ok` mutations after the marker. An object whose latest action is `delete_object` is listed as deleted. The marker is the newest log time, compared as a datetime; entries more than a day in the future are ignored.
  - `plan/fly_sync_common.sh` (settings, `remote`, keepalive), `plan/pull_uploads_fly.sh`, `plan/push_results_fly.sh`, `plan/backup_fly.sh`.
    - The backup's `reviews/` and `output/` now go through the checked transfer.
    - Raw folders are selected from the change log; the marker moves only after every copy.
  - `object_status.py`: `_rows` → `object_rows` (public, reused by `status`).
  - Runbook §0, §1, §3, §4, §5 and new §6.
- **Tests:** 82 new (sync_apply 55, backup_select 13, scripts 14, through a stub `flyctl` that runs each `-C` command with `sh -c` on a scratch volume). Full suite **1246 passed, 1 skipped**.
- **Code + security review** (parallel; both found the same HIGH independently), then a code-reviewer re-check of the fixes: no blocking findings. Fixed test-first:

  | Finding | Fix |
  |---|---|
  | HIGH: a tar stream cut at a member boundary passed as complete (tar treats it as a normal end), so a crashed push could replace good volume results with partial ones | Per-object end marker with count + size; tests for unpack, apply and pull |
  | HIGH (security): a pull accepted folders of objects it did not ask for | `--name-b64` on every unpack; only that object is allowed |
  | MEDIUM: a crash between apply's renames left no results; staging inside `output/` looked like objects | `.sync-apply/` beside `output/`; `_recover` puts set-aside results back first |
  | MEDIUM: a push applied but not acknowledged was refused on retry | "Already up to date" → applied |
  | MEDIUM: merge replaced a differing local raw file without a copy | Kept under `.sync/replaced/<time>/raw/` |
  | MEDIUM: no size or disk limits on transfers | 1 GiB free-space reserve, entry cap, stale staging swept after a day |
  | MEDIUM: the backup's `reviews/` transfer result was unchecked | Checked, like `output/` |
  | LOW: hard links; symlink race in pack; a forged future time; banner before the status JSON; keepalive's leftover `sleep`; raw `tar xf` of volume content in backup | `O_NOFOLLOW` + regular members; 1-day future cutoff; `MAGNI-STATUS` sentinel; trap kills the sleep; checked transfer |

  - Rejected: `>=` for the marker (it would re-copy the newest object every run; timestamps have microseconds).
  - Accepted (documented, with a WARNING in the backup): an object uploaded and deleted between two backups exists only in the trash until it is purged; backing up the whole trash (up to 2 GiB) each run was judged too heavy.
- **Real-data dry run** (scratch copies only; stub `flyctl`, since the volume image lacks `sync_apply` until phase 6):
  - Setup: a "volume" made from the snapshot's Honeybee raw images and results, plus a copy of `20x-14.tif` as `20x-98.tif`.
  - Pull: 3.4 s; the object was detected as `new_images` and its snapshot recorded.
  - Local incremental analysis: 1 min 34 s, 2 new records.
  - Push: 0.9 s, applied.
  - Result: the volume's `output/` is identical to the local one, and the volume's raw images and `reviews/` are byte-for-byte unchanged.

### End-to-end acceptance run (exit criteria 3 and 4), 2026-10-28
On scratch copies of the live data (`~/magnisynth-backups/pre-phase6-…`). Afterwards the scratch data was deleted; screenshots are in `.playwright-mcp/criteria-*.png`.

- **Setup:**
  - "Volume": the deploy image in Docker at 512 MB, in hosted mode with a passphrase.
  - Browser access goes through a local stand-in for Fly's TLS proxy, which presents the `https://` Origin. Chromium does not let Playwright override `Origin` itself.
  - "Owner": the local app on a second copy.
  - Round trip: the real pull/push scripts with the stub `flyctl`.
- **Hosted (guest "Ana"), Playwright:**
  - sign in;
  - New object "Leaf test (copy), v1": the 5x overview, then four 10x images, with progress and thumbnails (goals 1, 2);
  - states incomplete → awaiting analysis (goal 5);
  - the full-size viewer at 5120×3840 (goal 3);
  - mark 10x-3 excluded, and delete 10x-4 with its two-step confirm (goal 4);
  - Run refused with "…awaiting analysis on the owner's machine";
  - on Honeybee (analysed), no Delete on referenced images; upload `20x-97.tif` → "Analysed · new images awaiting analysis" with the UP-FR32 note (goals 4, 5).
- **Round trip (goal 6):**
  - pull: Honeybee got 1 new file plus its results and snapshot; Leaf got 4 files.
  - local Playwright: the states show; Run on both objects → Honeybee is analysed incrementally and Leaf in full (about 3 min 15 s) → results tab: Honeybee 2 new pending pairs next to its existing decisions; Leaf 2 pairs with crops.
  - push: both applied.
  - hosted: Leaf now shows "analysed" and Run opens its results.
- **UP-NFR1 on the volume after the whole flow** (record/compare script):
  - all 151 existing records in 6 manifests are unchanged apart from layout fields (85 layout-refreshed); 2 records were appended;
  - all 143 existing crops are byte-identical, and 4 crops are new;
  - `review_decisions.jsonl` is byte-identical;
  - all 113 Unit L labels are still present.
- **Bug found and fixed (test-first):**
  - The local confirmation screen labelled an object with new images "already analysed — reuse", although the run analyses its new images.
  - Both inspect endpoints now report `new_count`. Locally the screen says "N new image(s) — only these are analysed, existing results kept"; on the hosted app, "already analysed — opens its results; N new image(s) await the owner's machine".
  - Re-checked in the browser on the rebuilt local app.
  - 3 tests in `tests/test_setup_endpoints.py`.
- **Testing slip (no app defect):** a second scripted upload went to 10x because the form had reset its level after the first upload. The stray image was deleted through the UI, which also showed that a new image can be deleted from an analysed object.

### Follow-up: open empty objects from Browse (spec MAGNI-DOM-014), 2026-10-29
Reported on the live app: an empty new object had no **Open** button in Browse, and clicking its name browsed into it ("No sub-folders here"). The only way back to its page (and its **Delete object**) was creating it again.
- **Cause:** Browse gave `object_name` (the Open button and the state tag) only to folders that `discover_sample` recognises. A folder with no overview yet does not qualify.
- **Change:**
  - `object_routes._object_name`: a folder directly under the data root that is empty, or holds only level folders (`5x images` … `40x images`, any case) and no files, is an openable object. Its state is `incomplete`, so Delete object applies. Discovery already recognises a folder holding an overview (or level folders with images). A folder with any file or other sub-folder stays a plain folder, as do nested folders, entries outside the data root and the data root itself. The scan stops at the first entry that disqualifies a folder.
  - Browse: clicking a name with `object_name` opens the object, like Open; any other name still browses into the folder.
  - Same flow: "← Back to folders" re-lists the current folder. Before, it showed the list from before the object page, so a just-created object was missing until a manual refresh.
- **Pipeline:** spec `MAGNI-DOM-014` (id 9, depends on 009 and 010); workflow run 8; risk id 9: medium, `gated-path`. RED observed by the gate (4 failing), then GREEN; the back-button test was RED then GREEN as well.
- **Code review** (code-reviewer): verdict WARNING, 1 HIGH, 2 MEDIUM, 2 LOW.

  | Finding | Resolution |
  |---|---|
  | HIGH: the first rule ("no sub-folders but level folders") also matched files-only folders (e.g. `Notes/` of PDFs, which a guest could then delete) and nested empty folders (a page whose every action is 404) | Fixed test-first (RED 4 failing): top level only, and no files |
  | MEDIUM: an unbounded directory scan per listed entry | `os.scandir`, stopping at the first disqualifying entry |
  | MEDIUM: an object's name now opens it instead of browsing into it | Kept: the same target as its Open button; an object's sub-folders are level folders, with nothing to browse or Add |
  | LOW: the page-script tests check source text | Kept; the behaviour was checked in a real browser, and an HTTP test deletes an empty object that Browse lists |
  | LOW: Back does not await the re-list | Kept (harmless, same pattern as after a delete) |
- **Verify:** 16 new tests; full suite **1268 passed, 1 skipped**. Browser on a scratch local app: create an empty object → back (listed at once, `incomplete`, Open) → click its name → object page → Delete object (two clicks) → gone from the list.
- **Shipped 2026-10-29:** PR #2 merged into `main` (merge commit `faca843`) and deployed as release v7 while the machine was idle.
  - Live check (sign-in plus a read-only `/api/browse`): the empty object `test` that prompted the report is listed with `object_name` and state `incomplete`, so it shows Open; Honeybee (`analysed`) and Hydrilla (`new_images`) are unchanged.
  - Smoke test (`plan/smoke_upload_fly.py`): all checks passed, including the 47.6 MB throttled upload (191 s) and 6 parallel full-size views (slowest 6.0 s).
  - The smoke-test object was removed from `/data/trash` afterwards; the trash is empty and `/data` is at 19 % (7.6 GB free).

---

## Design decisions made during implementation

(Cumulative; one entry per detail the PRD left open.)

1. **Module boundaries (all phases):** the PRD's suggested `object_store.py` is split into `object_names`, `object_state`, `object_trash` and `upload_audit`, each a single responsibility under ~250 lines (UP-NFR9, CONST-ARCH-003). HTTP glue lives in `object_routes.py` and UI in `review_ui_object.py`, so `review_app.py` (already 2,221 lines) only gains route wiring.
2. **Retakes may reuse a clean name (UP-FR14 detail):**
   - `find_stem_collision` ignores files whose name differs only by a leading `!`. Uploading `10x_3.bmp` next to a rejected `!10x_3.bmp` is allowed: that is exactly the retake convention, and the real Honeybee data has `10x_!1.bmp` beside `10x_1.bmp`.
   - The two files cannot collide on crop names, because stems `!10x_3` and `10x_3` differ.
   - The cost is that unmarking `!10x_3.bmp` is then refused while `10x_3.bmp` exists, as UP-FR22 requires.
3. **Only a leading `!` is reversible:** `unexcluded_name` refuses mid-name marks such as `10x_!1.bmp`, which were made by hand, not by the app.
4. **Unreadable results lock everything:** if any manifest of an object cannot be read, every image of that object is treated as locked, and the state is `analysed`, with the problem stated. This is the fail-safe direction for the lock rule.
5. **Trash entry names** are `<UTC %Y%m%dT%H%M%SZ>__<object name, URL-quoted>`, with `__<n>` added when two entries land in the same second. Purging uses "older than" strictly (`age > retention`), touches only entries whose names parse, and unlinks symlinked entries without following them.
6. **New-images counting:** "new" means any image with no manifest reference, excluded images included (PRD §5.1), **except images at the object's lowest level**, which have nothing lower to pair with and so can never be analysed (UP-1 review). The listing marks nothing new or locked before an object's first analysis.
7. **Pillow upgrade pulled forward (UP-2, not UP-3):** the header reader is first used for viewing (UP-FR2 dimensions), so the CVE fix had to land before any Pillow call exists.
8. **Raw image sizes:** `/images/raw` serves only the cached 320 px thumbnail (the default, or any `width ≤ 320`) or the full image (`full=1`). Other widths are refused with 400, because an arbitrary width would be an uncached full decode per request (UP-2 security review). Every live decode is preceded by a header pixel check (413 above `max_upload_pixels`). The cache key includes the long side, so a future size change cannot serve stale thumbnails.
9. **Raw images are served only if listed:** `/images/raw` serves a path only when it is one of the object's own discovered images (`list_image_paths`, no manifest parsing per request); the client never chooses a file system path. Locally, objects chosen from outside the data root resolve through the existing registry (`sample_root`); in hosted mode only the data root is used.
10. **Refusals are not logged.** Only successful changes (and purges) go to the change log; refusals are returned to the caller. Otherwise a guest could fill the capped log with failed attempts and block every change (PRD UP-FR24 mentions refusal reasons; this is the deliberate deviation).
11. **Upload placement rules** (where the PRD left them open):
    - the overview must be below every existing level;
    - images must be above an existing overview;
    - a level present only as root files refuses uploads (fix the layout by hand);
    - hand-made level folders (e.g. `20x/`) are reused, otherwise `<L>x images/` is created.
12. **No-overwrite renames:** placement and un-exclude both create the new name with a hard link, which fails if the name exists, and then remove the old name. Two concurrent uploads of the same name cannot overwrite each other; the loser gets 409.
13. **Incremental "new" matches object state:** an image is analysed incrementally exactly when `object_status` counts it as new (unreferenced, above the lowest level), plus unreferenced `!` images, which get `excluded_input` so they become locked. A second run is therefore always a no-op.
14. **Lock scope for analysis:** registration runs unlocked (it can take minutes, and the review app's writes must not wait for it); only the re-read, merge and write hold the file lock. `run_sample` also locks only its writes.
15. **Hosted Run of a `new_images` object opens it (REUSED)** instead of refusing, matching UP-FR26 ("opens its existing results as today"); the hosted app never analyses.
16. **Same-stem images are refused at analysis time** as well as at upload (phase 3), because hand-placed files bypass the upload check, and crop names are built from the stem alone.
17. **Remote commands carry names as base64.** `flyctl ssh console -C` splits words but is not a shell, and object names contain spaces, commas and parentheses. Every remote command is plain words; the only free-form inputs (names, snapshots) are base64.
18. **Completeness is checked by the receiver, not the exit codes.** `flyctl`'s propagation of remote exit codes is not relied on: the push parses a `RESULT …` line, and every transfer must end with its object's end marker.
19. **Keepalive instead of redeploying for every sync.** An HTTPS request every 20 s keeps an auto-stopping machine up during SSH transfers. The runbook's `auto_stop_machines = "off"` deploy remains the fallback for very large transfers.
20. **Push replaces the object's whole `output/<object>/`,** not single files. Under the snapshot check the volume's copy is exactly what was pulled, so the local folder is a superset (pulled results plus appended analysis).
21. **An empty top-level folder is an `incomplete` object** (MAGNI-DOM-014). Created objects live directly under the data root and start empty, so Browse must offer them for opening and deleting. A folder with any file is left to discovery, so a folder of documents never becomes deletable.
