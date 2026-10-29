# Hosting the review app for collaborators, and publishing the dataset

Status: **deployed** 2026-10-13 at https://magnisynth-review.fly.dev (app `magnisynth-review`,
volume `magni_data`, region iad), smoke-tested over the public URL.

Goal: a **private, writable** review app that collaborators reach in a browser
after entering a shared passphrase, plus a published dataset.

Items marked **(unverified)** were not confirmed against primary docs; check
them while following the steps.

## Decisions

| Need | Choice | Why |
|---|---|---|
| Run the app | **Fly.io** (one small machine + one volume) | The app keeps state in files (decisions log, manifests, crops that manual anchors rewrite), so it needs a persistent disk. Fly volumes give that. |
| HTTPS + hostname | **`<app>.fly.dev`**, provided by Fly | No domain to buy, certificate handled by Fly. |
| Login | **Shared passphrase, built into the app** | Simple, no third-party account. Weaker than per-user login: see section 0. |
| Dataset | **Hugging Face Datasets** (done, section 5) | Free public storage; 1.8 GB is small. |

**Fly.io is not free.** Prices seen on its pricing page on 2026-10-13 (re-check
before relying on them): no free tier; a new account gets a trial of about 2
machine-hours or 7 days; `shared-cpu-1x` with 256 MB was about $2.19 per 30 days
running, more for 512 MB **(unverified)**; volumes $0.15 per GB-month (4 GB is
$0.60); outbound traffic $0.02 per GB in North America/Europe. With
`auto_stop_machines` the machine only bills while it is running, the volume
bills always. Expect roughly **$1-6 per month** for light demo use.

**Cost control.** Fly's own docs and staff say there is no hard spending cap
(a third-party article describes "Budgets" with email alerts but I could not
confirm that against Fly's docs or dashboard; look for it under Billing, and
do not rely on it). What does work: check
https://fly.io/dashboard/personal/billing now and then; prepaid credits
(Billing page, $25 minimum) are deducted first, and staff say apps are
suspended when they run out while **volumes keep billing**; and
`flyctl apps destroy <app>` stops all charges (after a backup, section 4).
Stopped machines still pay for their root filesystem.

## 0. How access control works, and its limits

Hosted mode (`magniprep/hosted.py`) makes the app safe to expose:

- refuses to start unless a public hostname **and** exactly one way of
  identifying users are configured (passphrase *or* proxy actor header);
- answers only requests addressed to the configured hostname (`<app>.fly.dev`);
- listens on a non-loopback address (`--bind 0.0.0.0`) **only** in passphrase
  mode, because Fly's proxy reaches the machine's own interface. The passphrase
  gate trusts no request header to decide who someone is. Actor-header mode
  still refuses anything but loopback;
- keeps visitors **inside the data root**: the folder picker lists and opens
  only folders under it, and "Run analysis" can only *open objects that are
  already analysed*. It never starts the pipeline and never re-runs;
- disables reset and reprocess (HTTP 403), which wipe or rewrite everyone's
  review state;
- lets signed-in visitors **create objects and upload, delete or exclude
  images** (upload_features_PRD): 8-bit images only, at most 64 MB and 50
  megapixels each, never overwriting a file, never touching an image any result
  refers to ("locked"), each change logged with its author in
  `reviews/upload_log.jsonl`. Deleted items go to `/data/trash` and are purged
  after 30 days. Per visitor address: at most 300 changes and 2 GB of uploads
  per hour; at most 4 uploads at once; uploads stop while less than 1 GB is
  free. Uploads are **never analysed on the hosted app**: they wait for you
  (section 6), and the upload form says uploaded images may be published;
- adds anti-framing and anti-sniffing response headers.

**Passphrase mode** (`magniprep/passphrase_gate.py`): visitors see only a
sign-in page until they enter the passphrase and a name. Then:

- the passphrase must be at least 12 characters (use several random words) and
  is held only as a salted scrypt hash; it comes from the environment (a Fly
  secret), never from a command-line argument or a file in the repo;
- a session is a random server-side token in an `HttpOnly; Secure;
  SameSite=Strict` cookie, valid 12 hours, kept in memory (a restart or an
  auto-stop signs everyone out);
- 5 wrong guesses lock a client out for up to 15 minutes, keyed by the
  `Fly-Client-IP` header. Fly documents it as the client address; whether Fly
  overwrites a client-supplied value is **(unverified)**. If it did not, an
  attacker could dodge the lockout, which is why the length minimum and slow
  hashing matter;
- the name is **self-declared**, so decisions are logged as `guest:<name>`.

Limits to accept knowingly: one shared secret means no per-person revocation
(rotate the passphrase and restart to cut everyone off); and anyone who learns
the passphrase can claim any name. Visitors can still **write** decisions and
manual anchors on the shared data, so keep backups (section 4).

## 1. Layout

The image (`deploy/Dockerfile`) holds only code. Data is on a Fly volume at
`/data`, laid out as on the development machine, because manifests store crop
paths relative to the directory the batch ran in:

```
/data/
  output/                  # pipeline output (manifests + crops), about 450 MB
  magnification images/    # raw captures, about 1.3 GB (+ uploads)
  reviews/                 # review_decisions.jsonl and upload_log.jsonl live here
  cache/                   # thumbnails and in-progress uploads (safe to delete)
  trash/                   # deleted objects/images, purged after 30 days
```

`cache/` and `trash/` must stay **outside** `magnification images/` (the app
refuses to start otherwise); the image's start command passes them with
`--cache-root /data/cache --trash-root /data/trash` (upload rollout, phase 6,
which also extends the volume to 10 GB).

`deploy/fly.toml` asks for a 10 GB volume (the original 4 GB volume was extended
to 10 GB on 2026-10-27 with `flyctl volumes extend <vol-id> -s 10`, no restart
needed; volumes can grow but never shrink), a `shared-cpu-1x` machine with 512 MB
(one high-mag decode peaked near 100 MB in testing, so more RAM helps if
several people browse at once), and auto-stop when idle.

## 2. Deploy (you do the account steps)

1. Create the Fly account and add a card at fly.io (**your** step), then in
   **your own terminal**: `flyctl auth login`. `flyctl` is installed at
   `~/.fly/bin/flyctl`.
2. Pick a unique app name and put it in `deploy/fly.toml`
   (`app = "..."`). The public address becomes `https://<app>.fly.dev`.
3. Create the app and volume, set the passphrase from a hidden prompt so it is
   not stored in shell history:

```bash
cd ~/projects/MagniSynth
flyctl apps create <app>
flyctl volumes create magni_data --size 4 --region iad -a <app>
read -r -s -p "Passphrase (12+ chars): " P; echo
printf 'MAGNIPREP_PASSPHRASE=%s\n' "$P" | flyctl secrets import -a <app> --stage; unset P
flyctl deploy --config deploy/fly.toml --dockerfile deploy/Dockerfile .
```

4. Copy the data onto the volume (about 1.8 GB; took about 9 minutes). Verified:
   the `ssh console` tar pipe works, with three catches. (a) Fly's proxy
   **auto-stops the machine** mid-upload because SSH is not "traffic": deploy a
   copy of `fly.toml` with `auto_stop_machines = "off"`, `flyctl machine start
   <id>`, upload, then deploy the real `fly.toml` again. (b) Files arrive owned
   by your local uid, but the app runs as `magni`: finish with `flyctl ssh
   console -a <app> -C "chown -R magni:magni /data"`. (c) Exclude Windows
   sidecar files:

```bash
tar cf - --exclude='*Zone.Identifier' output "magnification images" reviews \
  | flyctl ssh console -a <app> -C "tar xf - -C /data"
```

   (`reviews/` is small; include it only for the first upload, never overwrite
   the live decisions afterwards.)
5. Smoke test from another network: the URL shows the sign-in page; a wrong
   passphrase is refused; the right one shows **Choose folders** with the
   "already analysed" folders; opening one shows the cards; click Accept once
   and confirm the last line of `reviews/review_decisions.jsonl` has
   `"actor": "guest:<your name>"`.
   For uploads, run `plan/smoke_upload_fly.py` from your own terminal (it asks
   for the passphrase): it checks the routes are closed when signed out,
   creates a test object, uploads to it (including a ~48 MB image throttled to
   256 KiB/s, about 3 minutes, to prove Fly's proxy keeps slow uploads open),
   opens six of the largest images at full size at once, then deletes the
   test object. Afterwards `flyctl machine status` should show no restart.

## 3. Updating

- Code change: `flyctl deploy ...` again; the volume is untouched.
- New pipeline results: analyse locally (the hosted app never runs the
  pipeline) and push them with `plan/push_results_fly.sh` (section 6). Do not
  copy `output/` over the volume by hand: that would replace visitors' manual
  anchors.
- **Careful with the batch CLI.** `python -m magniprep.cli "magnification images" output`
  with no `--sample` re-runs **every** object and **rewrites** its manifests,
  replacing manual anchors. To analyse only some objects use
  `--sample "<object>"` (repeatable); add `--incremental` to only add an
  object's new images to its existing results. Always run it from the repo
  folder with the relative path `output`: crop paths are stored relative to
  where the analysis ran, and the push refuses absolute ones.
- Change or revoke the passphrase: `flyctl secrets set` (via the same hidden
  prompt) restarts the machine and signs everyone out.
- Stop everything: `flyctl apps destroy <app>` removes the app **and its
  volume** (data included). Pull a backup first.

## 4. Backups

Both `reviews/` and `output/` change on the volume (decisions, and manual
anchors that rewrite crops and manifests in place) and none of it is in git.
**Raw images uploaded through the app exist only on the volume.** Run
`plan/backup_fly.sh` regularly, and before exporting the dataset. Fly also
takes **scheduled daily snapshots** of the volume, keeping 5 (shown by
`flyctl volumes show <vol-id>`, seen 2026-10-27); they are a last resort for
the whole volume, not a substitute for the backups below.

Each run writes `~/magnisynth-backups/<date-time>/` with all of `reviews/` and
`output/`, plus `magnification images/<object>/` for **only** the objects
changed through the app (created, uploaded to, image deleted, excluded or
unexcluded) since the last complete backup, according to
`reviews/upload_log.jsonl`. The first run takes every object the app ever
changed. Hand-placed objects (e.g. Honeybee, Hydrilla) are never included:
they are on your machine. Objects deleted to the trash are skipped and named.
`~/magnisynth-backups/.last_raw_backup` records how far the backups reach; it
only moves when every selected object was copied, so an interrupted run is
simply redone next time. Don't delete it unless you want the next backup to
take everything again.

**Restoring an uploaded object.** Because each backup holds only what changed,
use the object's **newest** copy across all dated folders. This lists the
newest copy of every object:

```bash
ls -d ~/magnisynth-backups/*/"magnification images"/*/ | awk -F/ '{print $(NF-1) "\t" $0}' \
  | sort -t$'\t' -k1,1 -k2,2r | awk -F'\t' '!seen[$1]++ {print $2}'
```

Copy that folder back with the same tar pipe as the first upload (section 2,
step 4: auto-stop off, then `chown -R magni:magni`). Deleting old dated folders
can lose the only copy of an object that has not changed since, so keep them,
or first merge the newest copies into one folder.

**Trash and purge.** A deleted image or object stays in `/data/trash/` for 30
days (entries are named `<UTC time>__<object>`), then the app purges it and
logs `purge_trash` by `system`. Within 30 days, restore it by moving it back
over SSH (`mv /data/trash/<entry>/... "/data/magnification images/..."`, then
`chown -R magni:magni`); after that, only the raw-image backups above have it.
An object uploaded **and** deleted between two backups was never backed up: the
backup names it with a WARNING, and its images exist only in the trash until
the purge. Restore it from the trash within 30 days if it is needed.

## 5. Publishing the dataset

Accepting a pair does **not** add it to any dataset; it only appends to the
decisions log. Build the release folder with:

```bash
python -m magniprep.export_dataset output "magnification images" \
  reviews/review_decisions.jsonl ./release --license <your-license-id> --repo-id <you>/magnisynth
```

Uploaded objects are included automatically once analysed and reviewed (the
exporter reads every manifest under `output/`); uploader names stay in
`reviews/upload_log.jsonl` and are never exported.

It joins manifests with the latest decision per pair, copies only the needed
images and crops (never `!`-excluded captures or Windows `Zone.Identifier`
files), adds a `quality_flag` per pair, writes `pairs.jsonl` and a `README.md`
dataset card, and **omits reviewer names and free-text notes**. The license is
yours to choose; the tool refuses to run without one. Pass `--license none` to
publish deliberately unlicensed: the card then states that no license has been
granted and all rights are reserved.

**Audit first.** The dry run on 2026-10-13 flagged 8 of 114 accepted pairs as
`low_correlation`, all manual anchors, 7 of them 5->20. A low score means the
pair cannot be verified by this metric (some regions are nearly featureless),
not that it is wrong. Review those in the app, or ship them flagged.

Upload to Hugging Face Datasets (free public storage is "best-effort"; this is
small), **private first**, verify, then make it public. Command names and
flags were checked with `--help` on `hf` 2.2.0, but not yet run against the Hub:

```bash
pip install huggingface_hub datasets
hf auth login            # run in your OWN terminal and paste the token; never put it in chat or a file
hf repos create <you>/magnisynth --type dataset --private
hf upload <you>/magnisynth ./release . --type dataset     # resumes if interrupted
```

**Verify end to end** (what a stranger would experience):

1. Re-download every file from the Hub and compare SHA-256 with `./release`.
2. `load_dataset("<you>/magnisynth", split="train")` returns 143 rows, not 225
   images. The card's `configs:` block is what guarantees this: without it the
   Hub treats the repo as a plain image folder and drops `pairs.jsonl`.
3. For a few rows, `hf_hub_download` the `crop_path` and `high_image` and
   check the image sizes match the manifest.
4. After making the repo public, repeat 2 and 3 **without a token**.

Making it public (`hf repos settings <you>/magnisynth --type dataset --public`,
or the web UI) is the irreversible step: copies may be cached or indexed even
after deletion.

For a citable DOI, also deposit on Zenodo: 50 GB per record by default (extra
quota can be requested), but a hard limit of **100 files per record**, so zip
`raw/` and `crops/` first (this release has 225 files).

## 6. Uploaded objects: analyse locally and push back

The hosted app only shows uploaded objects as **awaiting analysis** (or
**new images** for an analysed object that got more images). To analyse them:

1. `plan/pull_uploads_fly.sh` - copies each such object's raw images into your
   `magnification images/` (only new or changed files; nothing local is
   deleted) and, for "new images" objects, the volume's current results into
   `output/` (your previous local copy is kept in `.sync/replaced/`). It records
   a snapshot of the volume's manifests in `.sync/snapshots/` and writes nothing
   on the volume.
2. Analyse: Run in the local app (an object with new images is analysed
   incrementally, keeping its anchors), or
   `python -m magniprep.cli "magnification images" output --sample "<object>" [--incremental]`.
   Review locally if you like; decisions stay in your local `reviews/`.
3. `plan/push_results_fly.sh` - sends only `output/<object>/` of pulled and
   analysed objects, never `reviews/`. On the machine each object is applied
   only if its manifests still match the snapshot; if a visitor changed its
   results in the meantime (e.g. a manual anchor), it is **refused** and left
   as it is: pull it again, re-run, push. Objects not analysed yet are skipped.
   Files are handed to the `magni` user. Every transfer ends with a
   completeness marker, so a cut connection never replaces anything; a push
   whose answer was lost is reported "already up to date" when retried.
   The machine stages pushes in `/data/.sync-apply/` (beside `output/`); if a
   push is ever interrupted mid-swap, the next push of that object puts the
   previous results back first.

Both scripts print what was pulled, pushed, refused or failed, and exit
non-zero if anything needs attention. Re-running is always safe.

**Auto-stop during transfers.** SSH does not count as traffic, so Fly can stop
the machine mid-transfer (section 2, step 4). The scripts send an HTTPS request
to `https://<app>.fly.dev/` first (which also starts a stopped machine) and
then every 20 seconds until they finish, which keeps it running; set
`KEEPALIVE=0` to turn that off. For very large transfers, the section 2
`auto_stop_machines = "off"` deploy remains the fallback. Other settings
(flyctl path, local folders, Python) are listed in `plan/fly_sync_common.sh`.

## Published

2026-10-13: `duyle240820/magnisynth` on Hugging Face Datasets, 143 pairs and 225
images, **public, no license, not gated**. Verified privately (token) and then
anonymously: identical file set, SHA-256 of every file (private run) and a
sample (anonymous run), `load_dataset` returns 143 rows, sampled images decode
at the sizes the manifest promises. To restrict access later, `hf repos
settings duyle240820/magnisynth --type dataset --gated manual` makes new
downloads require approval; it cannot recall copies already downloaded.
