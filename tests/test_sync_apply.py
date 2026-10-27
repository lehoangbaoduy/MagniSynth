"""Tests for magniprep.sync_apply (spec MAGNI-DOM-013; upload_features_PRD
UP-FR35-39, UP-NFR6, §11 item 10): the sync snapshot, the tar transfer between
the volume and the owner's machine, and the push-side apply that refuses an
object whose results changed on the volume after the pull."""
import io
import json
import os
import tarfile
import threading
from datetime import datetime, timezone

import pytest

from magniprep.file_lock import output_write_lock
from magniprep.manifest import write_manifest_json
from magniprep.sync_apply import (
    APPLIED,
    COMPLETE_MARKER,
    BUSY,
    REFUSED_CHANGED,
    REFUSED_INVALID,
    SyncError,
    apply_object,
    check_local_results,
    manifest_hashes,
    merge_tree,
    pack,
    pull_output,
    read_snapshot,
    main,
    record_empty_snapshot,
    safe_object_name,
    sync_root,
    unpack,
    write_snapshot,
)
from tests.sync_fixtures import analyse, record, tree


def quote_name(name):
    from urllib.parse import quote
    return quote(name, safe="")

NOW = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc)
NAME = "Wasp (left), v1"


def _tar(entries) -> io.BytesIO:
    """entries: (name, bytes) for files, (name, None) for a dir, (name, ("sym", target)) for a symlink."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            elif isinstance(data, tuple):
                info.type, info.linkname = tarfile.SYMTYPE, data[1]
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


def _packed(root, names) -> io.BytesIO:
    buf = io.BytesIO()
    pack(root, names, buf)
    buf.seek(0)
    return buf


class TestNames:
    @pytest.mark.parametrize("name", ["Honeybee worker leg - composite", NAME, "A"])
    def test_ordinary_object_names_are_safe(self, name):
        assert safe_object_name(name)

    @pytest.mark.parametrize("name", ["", ".", "..", ".hidden", "a/b", "a\\b", "a\tb", "a\nb", "/abs", "a\x00"])
    def test_names_that_could_escape_or_break_a_line_are_not(self, name):
        assert not safe_object_name(name)


class TestSnapshot:
    def test_hashes_cover_every_pair_manifest_of_the_object(self, tmp_path):
        analyse(tmp_path, NAME)
        hashes = manifest_hashes(tmp_path / "output", NAME)
        assert list(hashes) == ["5x_to_10x/manifest.json"] and len(hashes["5x_to_10x/manifest.json"]) == 64

    def test_an_object_without_results_has_no_hashes(self, tmp_path):
        assert manifest_hashes(tmp_path / "output", NAME) == {}

    def test_a_snapshot_round_trips_under_a_file_safe_name(self, tmp_path):
        path = write_snapshot(tmp_path / ".sync", NAME, {"5x_to_10x/manifest.json": "ab" * 32}, NOW)
        assert path.parent == tmp_path / ".sync" / "snapshots" and "/" not in path.name and " " not in path.name
        snap = read_snapshot(tmp_path / ".sync", NAME)
        assert snap["object"] == NAME and snap["manifests"] == {"5x_to_10x/manifest.json": "ab" * 32}

    def test_an_awaiting_object_records_that_the_volume_had_no_results(self, tmp_path):
        record_empty_snapshot(tmp_path / ".sync", NAME, NOW)
        assert read_snapshot(tmp_path / ".sync", NAME)["manifests"] == {}


class TestTransfer:
    def test_pack_then_unpack_reproduces_the_object_folders(self, tmp_path):
        src = tmp_path / "src"
        (src / NAME / "10x images").mkdir(parents=True)
        (src / NAME / "5x.bmp").write_bytes(b"five")
        (src / NAME / "10x images" / "10x_1.bmp").write_bytes(b"ten")
        (src / "Other").mkdir()
        (src / "Other" / "5x.bmp").write_bytes(b"not asked for")
        names = unpack(_packed(src, [NAME]), tmp_path / "staging", {NAME})
        assert names == [NAME]
        assert tree(tmp_path / "staging") == {f"{NAME}/5x.bmp": b"five", f"{NAME}/10x images/10x_1.bmp": b"ten"}

    def test_pack_never_follows_or_includes_symlinks(self, tmp_path):
        src = tmp_path / "src"
        (src / NAME).mkdir(parents=True)
        (tmp_path / "secret.txt").write_text("secret")
        (src / NAME / "leak.bmp").symlink_to(tmp_path / "secret.txt")
        (src / NAME / "5x.bmp").write_bytes(b"five")
        unpack(_packed(src, [NAME]), tmp_path / "staging", {NAME})
        assert tree(tmp_path / "staging") == {f"{NAME}/5x.bmp": b"five"}

    @pytest.mark.parametrize("entries", [
        [("../evil.bmp", b"x")],
        [("/abs/evil.bmp", b"x")],
        [(f"{NAME}/../../evil.bmp", b"x")],
        [(f"{NAME}/link", ("sym", "/etc/passwd"))],
        [("Other/5x.bmp", b"x")],
        [(NAME, b"a file where the object folder should be")],
    ])
    def test_unsafe_or_unexpected_members_are_refused_and_nothing_escapes(self, tmp_path, entries):
        with pytest.raises(SyncError):
            unpack(_tar(entries), tmp_path / "staging", {NAME})
        assert not (tmp_path / "evil.bmp").exists() and not (tmp_path.parent / "evil.bmp").exists()

    def test_a_truncated_stream_is_an_error(self, tmp_path):
        data = _tar([(f"{NAME}/5x.bmp", b"x" * 5000)]).getvalue()[:1500]
        with pytest.raises(SyncError):
            unpack(io.BytesIO(data), tmp_path / "staging", {NAME})


class TestMergeRaw:
    """UP-FR39: a re-pull replaces only changed raw files and never deletes local files."""

    def test_new_and_changed_files_are_copied_and_nothing_is_deleted(self, tmp_path):
        src, dest = tmp_path / "src", tmp_path / "dest"
        for rel, data in {"A/5x.bmp": b"same", "A/10x/new.bmp": b"new", "A/10x/changed.bmp": b"v2"}.items():
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_bytes(data)
        for rel, data in {"A/5x.bmp": b"same", "A/10x/changed.bmp": b"v1", "A/local_only.bmp": b"keep"}.items():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_bytes(data)
        os.utime(dest / "A/5x.bmp", (1_000_000, 1_000_000))
        copied, unchanged = merge_tree(src, dest, keep_dir=tmp_path / "kept")
        assert (copied, unchanged) == (2, 1)
        assert tree(tmp_path / "kept") == {"A/10x/changed.bmp": b"v1"}  # the replaced local copy is kept
        assert tree(dest) == {"A/5x.bmp": b"same", "A/10x/new.bmp": b"new", "A/10x/changed.bmp": b"v2",
                              "A/local_only.bmp": b"keep"}
        assert (dest / "A/5x.bmp").stat().st_mtime == 1_000_000  # untouched, not rewritten


class TestPullOutput:
    def test_the_volume_results_replace_the_local_ones_and_the_old_ones_are_kept_aside(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        analyse(volume, NAME)
        analyse(local, NAME, [record(NAME, high="10x images/10x_9.bmp")])
        local_before = tree(local / "output" / NAME)
        names = pull_output(_packed(volume / "output", [NAME]), local / "output", local / ".sync", NOW)
        assert names == [NAME]
        assert tree(local / "output" / NAME) == tree(volume / "output" / NAME)
        kept = list((local / ".sync" / "replaced").rglob("manifest.json"))
        assert len(kept) == 1 and tree(kept[0].parent.parent) == local_before
        # the snapshot is the VOLUME's state at pull time
        assert read_snapshot(local / ".sync", NAME)["manifests"] == manifest_hashes(volume / "output", NAME)


class TestApply:
    """UP-FR37 / §11 item 10, against a scratch "volume" folder."""

    def _pulled(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        analyse(volume, NAME)
        pull_output(_packed(volume / "output", [NAME]), local / "output", local / ".sync", NOW)
        # the owner analyses locally: one more record appended
        write_manifest_json([record(NAME), record(NAME, high="10x images/10x_2.bmp")],
                            local / "output" / NAME / "5x_to_10x" / "manifest.json")
        return volume, local, read_snapshot(local / ".sync", NAME)["manifests"]

    def test_unchanged_volume_results_are_replaced_by_the_pushed_ones(self, tmp_path):
        volume, local, snap = self._pulled(tmp_path)
        outcome = apply_object(volume / "output", NAME, snap, _packed(local / "output", [NAME]))
        assert outcome.result == APPLIED
        assert tree(volume / "output" / NAME) == tree(local / "output" / NAME)
        assert [p.name for p in (volume / "output").iterdir() if p.name != ".write.lock"] == [NAME]  # no leftovers

    def test_results_changed_on_the_volume_since_the_pull_are_never_overwritten(self, tmp_path):
        volume, local, snap = self._pulled(tmp_path)
        # a guest applied a manual anchor on the volume in the meantime
        write_manifest_json([record(NAME, crop_path=f"output/{NAME}/5x_to_10x/crops/anchored.bmp")],
                            volume / "output" / NAME / "5x_to_10x" / "manifest.json")
        before = tree(volume / "output")
        outcome = apply_object(volume / "output", NAME, snap, _packed(local / "output", [NAME]))
        assert outcome.result == REFUSED_CHANGED and "pull" in outcome.message
        assert tree(volume / "output") == before

    def test_a_manifest_absent_at_pull_time_must_still_be_absent(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        analyse(local, NAME, [record(NAME, high="10x images/10x_2.bmp")])
        analyse(volume, NAME)  # appeared on the volume after an "awaiting analysis" pull
        before = tree(volume / "output")
        outcome = apply_object(volume / "output", NAME, {}, _packed(local / "output", [NAME]))
        assert outcome.result == REFUSED_CHANGED and tree(volume / "output") == before

    def test_an_object_awaiting_analysis_gets_its_first_results(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        (volume / "output").mkdir(parents=True)
        analyse(local, NAME)
        assert apply_object(volume / "output", NAME, {}, _packed(local / "output", [NAME])).result == APPLIED
        assert tree(volume / "output" / NAME) == tree(local / "output" / NAME)

    @pytest.mark.parametrize("crop_path", ["/home/owner/output/X/c.bmp", "output/Other/c.bmp", "output/{n}/../x.bmp"])
    def test_crop_paths_the_app_could_not_find_on_the_volume_are_refused(self, tmp_path, crop_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        (volume / "output").mkdir(parents=True)
        analyse(local, NAME, [record(NAME, crop_path=crop_path.format(n=NAME))])
        outcome = apply_object(volume / "output", NAME, {}, _packed(local / "output", [NAME]))
        assert outcome.result == REFUSED_INVALID and not (volume / "output" / NAME).exists()

    def test_an_archive_without_results_is_refused(self, tmp_path):
        volume = tmp_path / "volume"
        (volume / "output").mkdir(parents=True)
        outcome = apply_object(volume / "output", NAME, {}, _tar([(f"{NAME}/notes.txt", b"x")]))
        assert outcome.result == REFUSED_INVALID and not (volume / "output" / NAME).exists()

    def test_an_unsafe_name_is_refused(self, tmp_path):
        outcome = apply_object(tmp_path / "output", "../x", {}, _tar([]))
        assert outcome.result == REFUSED_INVALID

    def test_a_held_write_lock_reports_busy_and_changes_nothing(self, tmp_path):
        volume, local, snap = self._pulled(tmp_path)
        before = tree(volume / "output")
        held, release = threading.Event(), threading.Event()

        def hold():
            with output_write_lock(volume / "output"):
                held.set()
                release.wait(5)

        thread = threading.Thread(target=hold)
        thread.start()
        assert held.wait(5)
        try:
            outcome = apply_object(volume / "output", NAME, snap, _packed(local / "output", [NAME]), lock_timeout=0.2)
        finally:
            release.set()
            thread.join(5)
        assert outcome.result == BUSY and tree(volume / "output") == before

    def test_files_are_handed_to_the_owner_of_the_output_folder(self, tmp_path, monkeypatch):
        import magniprep.sync_apply as sync_apply
        volume, local, snap = self._pulled(tmp_path)
        chowned = []
        monkeypatch.setattr(sync_apply.os, "geteuid", lambda: 0)
        monkeypatch.setattr(sync_apply.os, "chown", lambda path, uid, gid, **kw: chowned.append((str(path), uid, gid)))
        assert apply_object(volume / "output", NAME, snap, _packed(local / "output", [NAME])).result == APPLIED
        owner = (volume / "output").stat()
        assert chowned and all((uid, gid) == (owner.st_uid, owner.st_gid) for _, uid, gid in chowned)
        assert any(p.endswith("manifest.json") for p, _, _ in chowned)


class TestLocalCheck:
    def test_valid_local_results_pass(self, tmp_path):
        analyse(tmp_path, NAME)
        check_local_results(tmp_path / "output", NAME)

    def test_absolute_crop_paths_from_an_absolute_output_root_are_refused_before_upload(self, tmp_path):
        analyse(tmp_path, NAME, [record(NAME, crop_path=str(tmp_path / "output" / NAME / "c.bmp"))])
        with pytest.raises(SyncError, match="relative"):
            check_local_results(tmp_path / "output", NAME)

    def test_no_results_is_refused(self, tmp_path):
        with pytest.raises(SyncError):
            check_local_results(tmp_path / "output", NAME)

    def test_an_unreadable_manifest_is_refused(self, tmp_path):
        manifest = analyse(tmp_path, NAME)
        manifest.write_text(json.dumps({"not": "a list"}))
        with pytest.raises(SyncError):
            check_local_results(tmp_path / "output", NAME)


def _cut_before_marker(buf: io.BytesIO) -> io.BytesIO:
    """The same stream, ending cleanly at the member boundary before the
    completeness marker: what a crash or a dropped link mid-transfer leaves."""
    data = buf.getvalue()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r") as tar:
        marker = next(m for m in tar.getmembers() if m.name.endswith(COMPLETE_MARKER))
    return io.BytesIO(data[:marker.offset])


class TestCompleteness:
    """Review finding (UP-5): a stream cut at a member boundary must not pass as complete."""

    def _src(self, tmp_path):
        src = tmp_path / "src"
        for rel in ("5x.bmp", "10x images/10x_1.bmp", "10x images/10x_2.bmp"):
            (src / NAME / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / NAME / rel).write_bytes(b"x" * 3000)
        return src

    def test_a_stream_cut_at_a_member_boundary_is_refused(self, tmp_path):
        with pytest.raises(SyncError, match="incomplete"):
            unpack(_cut_before_marker(_packed(self._src(tmp_path), [NAME])), tmp_path / "staging", {NAME})

    def test_a_marker_that_disagrees_with_what_arrived_is_refused(self, tmp_path):
        stream = _tar([(f"{NAME}/5x.bmp", b"x"), (f"{NAME}/{COMPLETE_MARKER}", b'{"files": 2, "bytes": 2}')])
        with pytest.raises(SyncError):
            unpack(stream, tmp_path / "staging", {NAME})

    def test_the_marker_itself_is_not_extracted(self, tmp_path):
        unpack(_packed(self._src(tmp_path), [NAME]), tmp_path / "staging", {NAME})
        assert not list((tmp_path / "staging").rglob(COMPLETE_MARKER))

    def test_a_cut_push_never_replaces_the_volume_results(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        analyse(volume, NAME)
        snap = manifest_hashes(volume / "output", NAME)
        analyse(local, NAME, [record(NAME), record(NAME, high="10x images/10x_2.bmp")])
        before = tree(volume / "output")
        outcome = apply_object(volume / "output", NAME, snap, _cut_before_marker(_packed(local / "output", [NAME])))
        assert outcome.result == REFUSED_INVALID and tree(volume / "output") == before

    def test_a_cut_pull_changes_nothing_locally_and_records_no_snapshot(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        analyse(volume, NAME)
        analyse(local, NAME, [record(NAME, high="10x images/10x_9.bmp")])
        before = tree(local / "output")
        with pytest.raises(SyncError):
            pull_output(_cut_before_marker(_packed(volume / "output", [NAME])), local / "output", local / ".sync", NOW)
        assert tree(local / "output") == before
        with pytest.raises(SyncError):
            read_snapshot(local / ".sync", NAME)

    def test_a_pull_only_accepts_the_object_it_asked_for(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        analyse(volume, "Other")
        with pytest.raises(SyncError):
            pull_output(_packed(volume / "output", ["Other"]), local / "output", local / ".sync", NOW, allowed={NAME})
        assert not (local / "output" / "Other").exists()

    def test_hard_linked_files_travel_as_ordinary_files(self, tmp_path):
        src = self._src(tmp_path)
        os.link(src / NAME / "5x.bmp", src / NAME / "5x_copy.bmp")
        unpack(_packed(src, [NAME]), tmp_path / "staging", {NAME})
        assert (tmp_path / "staging" / NAME / "5x_copy.bmp").read_bytes() == b"x" * 3000

    def test_a_transfer_that_would_fill_the_disk_is_refused(self, tmp_path, monkeypatch):
        import magniprep.sync_apply as sync_apply
        usage = sync_apply.shutil.disk_usage(tmp_path)
        monkeypatch.setattr(sync_apply.shutil, "disk_usage", lambda path: usage._replace(free=1000))
        with pytest.raises(SyncError, match="space"):
            unpack(_packed(self._src(tmp_path), [NAME]), tmp_path / "staging", {NAME})


class TestApplyRecovery:
    def test_staging_never_appears_inside_output(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        (volume / "output").mkdir(parents=True)
        analyse(local, NAME)
        seen = []
        import magniprep.sync_apply as sync_apply
        real = sync_apply._check_results

        def spy(results_root, name, crop_root_name):
            seen.append(sorted(p.name for p in (volume / "output").iterdir()))
            return real(results_root, name, crop_root_name)

        sync_apply_check = pytest.MonkeyPatch()
        sync_apply_check.setattr(sync_apply, "_check_results", spy)
        try:
            assert apply_object(volume / "output", NAME, {}, _packed(local / "output", [NAME])).result == APPLIED
        finally:
            sync_apply_check.undo()
        assert seen and all(not any(n.startswith(".sync") for n in names) for names in seen)
        assert sync_root(volume / "output") == volume / ".sync-apply"

    def test_results_set_aside_by_an_interrupted_apply_are_restored(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        analyse(volume, NAME)
        snap = manifest_hashes(volume / "output", NAME)
        original = tree(volume / "output" / NAME)
        # crash after the first rename: the results sit aside, output/<name> is gone
        aside = sync_root(volume / "output") / "old" / quote_name(NAME)
        aside.parent.mkdir(parents=True)
        os.rename(volume / "output" / NAME, aside)
        analyse(local, NAME, [record(NAME, high="10x images/10x_2.bmp")])
        changed_snap = {"5x_to_10x/manifest.json": "0" * 64}
        outcome = apply_object(volume / "output", NAME, changed_snap, _packed(local / "output", [NAME]))
        assert outcome.result == REFUSED_CHANGED  # restored first, then compared as usual
        assert tree(volume / "output" / NAME) == original and not aside.exists()
        assert apply_object(volume / "output", NAME, snap, _packed(local / "output", [NAME])).result == APPLIED

    def test_a_retried_push_that_already_took_effect_reports_applied(self, tmp_path):
        volume, local = tmp_path / "volume", tmp_path / "local"
        analyse(volume, NAME)
        snap = manifest_hashes(volume / "output", NAME)
        analyse(local, NAME, [record(NAME), record(NAME, high="10x images/10x_2.bmp")])
        assert apply_object(volume / "output", NAME, snap, _packed(local / "output", [NAME])).result == APPLIED
        # the acknowledgement was lost; the owner pushes again with the same snapshot
        outcome = apply_object(volume / "output", NAME, snap, _packed(local / "output", [NAME]))
        assert outcome.result == APPLIED and "already" in outcome.message


class TestStatusParsing:
    def test_banner_lines_before_the_object_list_are_ignored(self, monkeypatch, capsys):
        rows = [{"name": "A", "state": "awaiting_analysis"}, "junk", {"name": "B", "state": "analysed"}]
        text = "Connecting to [fdaa::1]... complete\nMAGNI-STATUS\n" + json.dumps(rows)
        monkeypatch.setattr("sys.stdin", io.StringIO(text))
        assert main(["plan-pull"]) == 0
        assert capsys.readouterr().out == "awaiting_analysis\tA\n"
