# Master prompt — Object Folders, Image Upload and Raw-Image Viewing

Adapted on 2026-10-27 from the stakeholder's standard master prompt (first used for another project) to
this feature. The process is unchanged; only the names, sections and "don't miss" list are specific to this feature.

---

I want to implement the **Object Folders, Image Upload and Raw-Image Viewing** feature of MagniSynth (`magniprep`). With it, review-app users (local and hosted on Fly.io) can:

- create object folders;
- upload raw microscope images in the layout the pipeline expects;
- add images to analysed objects;
- delete or mark-excluded images that no result refers to;
- view any object's raw images.

Analysis stays on the owner's machine. New images are analysed **incrementally**, and a safe pull/push round trip carries uploads and results between the Fly volume and the owner's machine.

The full PRD is at `plan/magnification_images_prep_plan/upload_features_PRD.md` — read it in full before doing anything else. It is the source of truth for every requirement below. This prompt sets the *process*, not the spec. The existing pipeline PRD (`magnification_images_prep_plan.md`) and its progress log still govern everything this feature does not change.

## Step 1 — Implementation plan
Create a spec-kit style implementation plan and write it to `plan/magnification_images_prep_plan/upload_features_progress.md`.

- **Phases:** base the phase structure directly on PRD §12 (Phasing). Don't invent a different phase breakdown.
- **Tests:** base test coverage directly on PRD §11 (Acceptance criteria and tests) and the edge-case table in §10. Treat every row of §10 as a required task, not optional polish.
- **Definition of done:** the §11 acceptance items, the goals in §2, and UP-NFR1 ("never break existing results") are what "complete" means. Use them as the plan's exit criteria.
- **File paths:** every step names the exact files it creates or edits (constitution CONST-AI-001).

## Step 2 — Implement the plan
Work through the plan phase by phase. For each step:
1. Implement it.
2. Run a verification loop and confirm the output matches expectations.
3. If it doesn't, debug and iterate before moving on — don't proceed on a failing or unverified step.
4. Record progress in `upload_features_progress.md`, and note every design decision made during implementation. This matters most where the PRD left a detail open: exact module boundaries, JSON field names of new routes, audit-log field details, thumbnail cache keys, exact UI wording.

## Backend work
Before implementing any backend logic, write its execution scripts or tests first (TDD: a failing test observed by a bare `pytest` run, then the code). Run them after every significant change, not just at the end of a phase. This applies especially to:

- **object state derivation** (`incomplete` / `awaiting_analysis` / `analysed` / `new_images`) and the **locked-image rule** (PRD §5.2, including `excluded_input`/`error` references);
- **object-name and file-name validation** and path confinement (UP-FR7, UP-FR12, `folder_browser.confine`);
- **upload validation**: size, header-only pixel check, `load_grayscale`, atomic rename, same-stem refusal, free-space guard (UP-FR13–17);
- **trash, the 30-day purge and the audit log** (UP-FR23–24);
- **incremental analysis invariants**: existing manifest records byte-identical, append-only, no-op on a second run (UP-FR28–31, UP-NFR1);
- the **cross-process file lock** and **`sync_apply`'s snapshot check** (UP-NFR6, UP-FR37);
- **backup selection** from the audit log and its marker semantics (UP-FR40).

Real-data checks run only on scratch copies, never on the live `output/` / `reviews/`, and never on the read-only backup at `~/magnisynth-data/snapshot-2026-10-27/`.

## Frontend / full-stack work
Use the Playwright MCP server for any frontend or full-stack change. Actually look at what's rendering — don't infer correctness from the code alone. This matters in particular for:

- the **object page**: thumbnail grid, badges, state banner, full-resolution viewer (UP-FR1–5);
- the **New object / upload flow**: progress bars, per-file errors, publication notice (UP-FR6–18, UP-FR41);
- the **two-step delete** and mark-excluded controls, including that locked images never offer them;
- **hosted mode** with the passphrase: confinement, "awaiting analysis on the owner's machine";
- the **360 px layout**.

Server-supplied text (file and folder names) must render via `textContent`, never `innerHTML`.

## Harness-os pipeline
Use the harness-os MCP server and follow its pipeline for every unit of work: Constitution → Specification → Test Suite → Generate Code → Code Review. Don't skip stages or generate code before its Test Suite stage exists. Gate mechanics from the progress log apply:

- run tests as a bare `pytest …`: no `cd &&` prefix, no pipe;
- call `workflow_status` right after RED is observed;
- reset the cwd with a standalone `cd` after publishing any Artifact.

## Code review
During the Code Review stage, review the uncommitted changes against both the plan (`upload_features_progress.md`) and the PRD (`upload_features_PRD.md`) with the discipline of an experienced QA/QC engineer. Explicitly check correctness, performance and security before considering the step done — don't just check that it runs.

For security, use these as needed:
- **SAST:** `bandit` over `magniprep/`.
- **SCA:** `pip-audit` over `requirements*.txt`. Run both with `uvx` so they never become project dependencies.
- **Fuzzing:** property-based tests (Hypothesis) on name validation, path confinement and the upload request parser.
- **DAST:** a scripted probe of a running scratch server for path traversal, oversized and stalled bodies, wrong `Content-Type`, foreign `Origin`, missing session and replayed cookies.

## Don't miss these — easy to under-implement in this spec
- **UP-NFR1:** no existing manifest record, crop, decision or Unit L label may change, except appended records and refreshed layout fields. Test it byte-for-byte.
- **The lock rule (§5.2)** counts *every* manifest reference, including `chain_intermediate_images` and level-scoped `excluded_input`/`error` records.
- **The decode semaphore (UP-NFR2)** must also cover the *existing* `/images/crop|high|low` routes, not just the new ones.
- **Upload body reading never waits on a lock or the semaphore (UP-NFR3a, Fly idle timeout):** the free-space check comes from `Content-Length` *before* reading; the semaphore is taken only after the body is on disk; 503 + `Retry-After` after 20 s.
- **Same-stem refusal (UP-FR14)** — otherwise `cropper.crop_filename` silently overwrites crops.
- **Trash and cache live outside the data root,** and the app refuses to start otherwise. Add them to `.gitignore` and `.dockerignore`.
- **Purge age comes from the trash entry's timestamp prefix,** not file times; each purge is audit-logged.
- **The backup marker advances only after a complete, verified run** (UP-FR40).
- **The CLI's bare run (no `--sample`) is unchanged but dangerous;** the runbook must warn about it (UP-FR33).
- **The publication notice (UP-FR41)** appears on both the New object form and the upload panel.
- **Docs:** update the hosting runbook (§0, §§1–5), the setup screen's hosted hint text, and the main progress log's pointer to this feature.
- **Deploying to Fly** (phase 6: volume extend, deploy) is outward-facing. Get explicit stakeholder go-ahead first.

Update `upload_features_progress.md` as you go. It should always reflect current, accurate status, not just a snapshot from when the plan was created.
