"""End-to-end tests of the round-trip scripts (spec MAGNI-DOM-013;
upload_features_PRD UP-FR35-40, §10 sync/backup rows, §11 items 10 and 13).

`flyctl` is replaced by a stub that runs each `ssh console -C` command locally
with `sh -c`, against a scratch folder standing in for the Fly volume; no
network and no real machine are involved.
"""
import base64
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from magniprep.manifest import write_manifest_json
from magniprep.sync_apply import manifest_hashes, read_snapshot, snapshot_path
from tests.sync_fixtures import IMAGES, analyse, audit_line, image, make_object, record, tree

REPO = Path(__file__).resolve().parents[1]

STUB = r"""#!/usr/bin/env bash
set -u
[ "$1 $2" = "ssh console" ] || { echo "stub flyctl: unexpected $*" >&2; exit 64; }
shift 2
cmd=""
while [ $# -gt 0 ]; do
  case "$1" in
    -C) cmd="$2"; shift 2 ;;
    -a) shift 2 ;;
    *) shift ;;
  esac
done
printf '%s\n' "$cmd" >> "$STUB_LOG"
if [ -n "${STUB_FAIL_ON:-}" ] && [[ "$cmd" == *"$STUB_FAIL_ON"* ]]; then
  echo "stub flyctl: connection lost" >&2
  exit 1
fi
exec sh -c "$cmd"
"""


def _b64(name: str) -> str:
    return base64.b64encode(name.encode()).decode()


@pytest.fixture
def fly(tmp_path):
    volume, local, backups = tmp_path / "volume", tmp_path / "local", tmp_path / "backups"
    # Await: uploaded, never analysed. Fresh: analysed, then one more image uploaded.
    # Done: analysed, nothing new (hand-placed, so never in the change log).
    make_object(volume, "Await")
    make_object(volume, "Fresh", extra_10x=1)
    analyse(volume, "Fresh")
    make_object(volume, "Done")
    analyse(volume, "Done")
    (volume / "reviews").mkdir()
    (volume / "reviews" / "review_decisions.jsonl").write_text('{"pair_key": "x", "decision": "accept"}\n')
    (volume / "reviews" / "upload_log.jsonl").write_text("\n".join([
        audit_line("2026-10-20T10:00:00+00:00", "create_object", "Await"),
        audit_line("2026-10-21T10:00:00+00:00", "upload", "Fresh"),
        audit_line("2026-10-21T11:00:00+00:00", "create_object", "Gone"),
        audit_line("2026-10-21T12:00:00+00:00", "delete_object", "Gone"),
    ]) + "\n")
    local.mkdir()
    bindir = tmp_path / "bin"
    bindir.mkdir()
    stub = bindir / "flyctl"
    stub.write_text(STUB)
    stub.chmod(0o755)
    env = dict(
        os.environ, FLYCTL=str(stub), LOCAL_DIR=str(local), PY=sys.executable, REMOTE_PY=sys.executable,
        REMOTE_DATA=str(volume), KEEPALIVE="0", BACKUP_DIR=str(backups), STUB_LOG=str(tmp_path / "flyctl.log"),
        PYTHONPATH=str(REPO),
    )
    return SimpleNamespace(volume=volume, local=local, backups=backups, env=env, log=tmp_path / "flyctl.log",
                           bindir=bindir)


def _run(fly, script, **extra_env):
    return subprocess.run(
        ["bash", str(REPO / "plan" / script), "test-app"], env={**fly.env, **extra_env},
        capture_output=True, text=True, timeout=120,
    )


def _ok(result):
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


class TestPull:
    def test_pulls_awaiting_and_new_image_objects_and_leaves_the_volume_untouched(self, fly):
        volume_before = tree(fly.volume)
        out = _ok(_run(fly, "pull_uploads_fly.sh"))
        assert tree(fly.volume) == volume_before
        for name in ("Await", "Fresh"):
            assert tree(fly.local / IMAGES / name) == tree(fly.volume / IMAGES / name)
        assert not (fly.local / IMAGES / "Done").exists()
        # new_images objects also bring their current results (manual anchors made on the volume)
        assert tree(fly.local / "output" / "Fresh") == tree(fly.volume / "output" / "Fresh")
        assert not (fly.local / "output" / "Await").exists()
        sync = fly.local / ".sync"
        assert read_snapshot(sync, "Fresh")["manifests"] == manifest_hashes(fly.volume / "output", "Fresh")
        assert read_snapshot(sync, "Await")["manifests"] == {}
        assert "Await" in out and "Fresh" in out and "pulled 2" in out

    def test_a_re_pull_replaces_only_changed_raw_files_and_never_deletes_local_ones(self, fly):
        _ok(_run(fly, "pull_uploads_fly.sh"))
        local_obj = fly.local / IMAGES / "Fresh"
        (local_obj / "notes_local_only.txt").write_text("keep me")
        os.utime(local_obj / "5x.bmp", (1_000_000, 1_000_000))
        image(fly.volume / IMAGES / "Fresh" / "10x images" / "10x_2.bmp", 99)  # retaken on the volume
        _ok(_run(fly, "pull_uploads_fly.sh"))
        assert (local_obj / "notes_local_only.txt").read_text() == "keep me"
        assert (local_obj / "5x.bmp").stat().st_mtime == 1_000_000
        assert (local_obj / "10x images" / "10x_2.bmp").read_bytes() == \
            (fly.volume / IMAGES / "Fresh" / "10x images" / "10x_2.bmp").read_bytes()

    def test_a_lost_connection_records_no_snapshot_for_that_object(self, fly):
        result = _run(fly, "pull_uploads_fly.sh", STUB_FAIL_ON=f"pack-output --name-b64 {_b64('Fresh')}")
        assert result.returncode != 0 and "Fresh" in result.stdout
        assert not snapshot_path(fly.local / ".sync", "Fresh").exists()
        assert snapshot_path(fly.local / ".sync", "Await").exists()

    def test_the_keepalive_pings_the_app_url_while_transferring(self, fly):
        curl_log = fly.bindir.parent / "curl.log"
        curl = fly.bindir / "curl"
        curl.write_text(f'#!/usr/bin/env bash\necho "$@" >> {curl_log}\n')
        curl.chmod(0o755)
        _ok(_run(fly, "pull_uploads_fly.sh", KEEPALIVE="1", PATH=f"{fly.bindir}:{os.environ['PATH']}"))
        assert "https://test-app.fly.dev/" in curl_log.read_text()


class TestPush:
    def _pulled_and_analysed(self, fly):
        _ok(_run(fly, "pull_uploads_fly.sh"))
        write_manifest_json([record("Fresh"), record("Fresh", high="10x images/10x_2.bmp")],
                            fly.local / "output" / "Fresh" / "5x_to_10x" / "manifest.json")
        analyse(fly.local, "Await")

    def test_pushes_locally_analysed_results_and_never_touches_reviews(self, fly):
        self._pulled_and_analysed(fly)
        reviews_before = tree(fly.volume / "reviews")
        out = _ok(_run(fly, "push_results_fly.sh"))
        for name in ("Await", "Fresh"):
            assert tree(fly.volume / "output" / name) == tree(fly.local / "output" / name)
            assert not snapshot_path(fly.local / ".sync", name).exists()
        assert tree(fly.volume / "reviews") == reviews_before
        assert "pushed 2" in out

    def test_an_object_changed_on_the_volume_after_the_pull_is_refused(self, fly):
        self._pulled_and_analysed(fly)
        write_manifest_json([record("Fresh", crop_path="output/Fresh/5x_to_10x/crops/anchored.bmp")],
                            fly.volume / "output" / "Fresh" / "5x_to_10x" / "manifest.json")
        fresh_before = tree(fly.volume / "output" / "Fresh")
        result = _run(fly, "push_results_fly.sh")
        assert result.returncode == 1
        assert "refused" in result.stdout and "Fresh" in result.stdout
        assert tree(fly.volume / "output" / "Fresh") == fresh_before
        assert snapshot_path(fly.local / ".sync", "Fresh").exists()  # pull again, then re-run
        assert tree(fly.volume / "output" / "Await") == tree(fly.local / "output" / "Await")  # others still go

    def test_results_with_absolute_crop_paths_are_refused_before_any_upload(self, fly):
        _ok(_run(fly, "pull_uploads_fly.sh"))
        write_manifest_json([record("Fresh", crop_path="/home/owner/output/Fresh/c.bmp")],
                            fly.local / "output" / "Fresh" / "5x_to_10x" / "manifest.json")
        result = _run(fly, "push_results_fly.sh")
        assert result.returncode == 1 and "Fresh" in result.stdout
        assert f"apply --name-b64 {_b64('Fresh')}" not in fly.log.read_text()

    def test_objects_not_yet_analysed_locally_are_skipped(self, fly):
        _ok(_run(fly, "pull_uploads_fly.sh"))
        out = _ok(_run(fly, "push_results_fly.sh"))
        assert "Await" in out and "not analysed" in out
        assert not (fly.volume / "output" / "Await").exists()

    def test_nothing_pulled_means_nothing_to_push(self, fly):
        out = _ok(_run(fly, "push_results_fly.sh"))
        assert "nothing to push" in out


class TestAwkwardNames:
    def test_names_with_spaces_commas_and_parentheses_make_the_round_trip(self, fly):
        name = "Wasp (left), v1"
        make_object(fly.volume, name)
        _ok(_run(fly, "pull_uploads_fly.sh"))
        assert tree(fly.local / IMAGES / name) == tree(fly.volume / IMAGES / name)
        analyse(fly.local, name)
        out = _ok(_run(fly, "push_results_fly.sh"))
        assert f"pushed  {name}" in out
        assert tree(fly.volume / "output" / name) == tree(fly.local / "output" / name)


class TestBackup:
    def _dest(self, fly):
        (dest,) = [p for p in fly.backups.iterdir() if p.is_dir()]
        return dest

    def test_backs_up_only_objects_changed_through_the_app_and_moves_the_marker(self, fly):
        out = _ok(_run(fly, "backup_fly.sh"))
        dest = self._dest(fly)
        assert (dest / "reviews" / "upload_log.jsonl").is_file()
        for name in ("Await", "Fresh"):
            assert tree(dest / IMAGES / name) == tree(fly.volume / IMAGES / name)
        assert not (dest / IMAGES / "Done").exists()  # hand-placed: already on the owner's machine
        assert "Gone" in out and "WARNING" in out  # deleted to trash: skipped, named, and only in the trash
        assert (fly.backups / ".last_raw_backup").read_text().strip() == "2026-10-21T12:00:00+00:00"

    def test_a_second_backup_copies_only_what_changed_since(self, fly):
        _ok(_run(fly, "backup_fly.sh"))
        with (fly.volume / "reviews" / "upload_log.jsonl").open("a") as log:
            log.write(audit_line("2026-10-22T09:00:00+00:00", "upload", "Await") + "\n")
        out = _ok(_run(fly, "backup_fly.sh"))
        assert "copied raw: Await" in out and "copied raw: Fresh" not in out
        assert (fly.backups / ".last_raw_backup").read_text().strip() == "2026-10-22T09:00:00+00:00"

    def test_a_failed_reviews_transfer_fails_the_backup(self, fly):
        result = _run(fly, "backup_fly.sh", STUB_FAIL_ON="pack-part --part reviews")
        assert result.returncode != 0 and "reviews/" in result.stdout
        assert not (fly.backups / ".last_raw_backup").exists()

    def test_an_interrupted_backup_does_not_move_the_marker(self, fly):
        marker = fly.backups / ".last_raw_backup"
        result = _run(fly, "backup_fly.sh", STUB_FAIL_ON=f"pack-raw --name-b64 {_b64('Fresh')}")
        assert result.returncode != 0 and not marker.exists()
        fly.backups.mkdir(exist_ok=True)
        marker.write_text("2026-10-01T00:00:00+00:00\n")
        result = _run(fly, "backup_fly.sh", STUB_FAIL_ON=f"pack-raw --name-b64 {_b64('Fresh')}")
        assert result.returncode != 0 and marker.read_text().strip() == "2026-10-01T00:00:00+00:00"
