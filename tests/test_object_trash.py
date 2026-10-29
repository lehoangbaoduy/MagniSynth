"""Tests for the trash folder and its timed purge (upload_features_PRD UP-FR23, UP-FR23a)."""
from datetime import datetime, timedelta, timezone

import pytest

from magniprep.object_trash import TrashEntry, list_trash, move_to_trash, purge_trash
from magniprep.upload_audit import read_audit

NOW = datetime(2026, 10, 27, 12, 0, 0, tzinfo=timezone.utc)


def _file(path, content=b"data"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


class TestMoveToTrash:
    def test_moves_one_image_keeping_its_path_inside_the_object(self, tmp_path):
        src = _file(tmp_path / "in" / "Obj" / "10x images" / "a.bmp", b"abc")
        dest = move_to_trash(tmp_path / "trash", "Obj", src, "10x images/a.bmp", NOW)
        assert not src.exists()
        assert dest == tmp_path / "trash" / "20261027T120000Z__Obj" / "10x images" / "a.bmp"
        assert dest.read_bytes() == b"abc"

    def test_moves_a_whole_object_folder(self, tmp_path):
        folder = tmp_path / "in" / "Obj"
        _file(folder / "5x.bmp")
        dest = move_to_trash(tmp_path / "trash", "Obj", folder, None, NOW)
        assert not folder.exists()
        assert dest == tmp_path / "trash" / "20261027T120000Z__Obj"
        assert (dest / "5x.bmp").is_file()

    def test_same_second_entries_never_overwrite_each_other(self, tmp_path):
        first = move_to_trash(tmp_path / "trash", "Obj", _file(tmp_path / "a.bmp"), None, NOW)
        second = move_to_trash(tmp_path / "trash", "Obj", _file(tmp_path / "b.bmp"), None, NOW)
        assert first != second
        assert first.exists() and second.exists()

    def test_nested_object_names_stay_one_trash_entry(self, tmp_path):
        dest = move_to_trash(tmp_path / "trash", "Beta/Gamma", _file(tmp_path / "x.bmp"), "x.bmp", NOW)
        entry = dest.parent
        assert entry.parent == tmp_path / "trash"
        assert list_trash(tmp_path / "trash")[0].object == "Beta/Gamma"

    def test_rejects_a_naive_timestamp(self, tmp_path):
        with pytest.raises(ValueError):
            move_to_trash(tmp_path / "trash", "Obj", _file(tmp_path / "a.bmp"), None, datetime(2026, 1, 1))

    def test_rejects_an_inner_path_that_escapes_the_entry(self, tmp_path):
        with pytest.raises(ValueError):
            move_to_trash(tmp_path / "trash", "Obj", _file(tmp_path / "a.bmp"), "../../a.bmp", NOW)


class TestListTrash:
    def test_parses_entries_and_skips_foreign_names(self, tmp_path):
        trash = tmp_path / "trash"
        move_to_trash(trash, "Obj", _file(tmp_path / "a.bmp"), None, NOW)
        (trash / "random-folder").mkdir()
        (trash / "99999999T999999Z__Bad").mkdir()  # unparseable timestamp
        entries = list_trash(trash)
        assert entries == [TrashEntry(path=str(trash / "20261027T120000Z__Obj"), object="Obj", trashed_at=NOW)]

    def test_missing_trash_root_is_empty(self, tmp_path):
        assert list_trash(tmp_path / "nope") == []


class TestPurgeTrash:
    def test_purges_only_entries_past_retention_and_logs_each(self, tmp_path):
        trash, log = tmp_path / "trash", tmp_path / "upload_log.jsonl"
        old = move_to_trash(trash, "Old", _file(tmp_path / "o.bmp"), None, NOW - timedelta(days=31))
        young = move_to_trash(trash, "Young", _file(tmp_path / "y.bmp"), None, NOW - timedelta(days=29))
        purged = purge_trash(trash, 30, NOW, log)
        assert [p.object for p in purged] == ["Old"]
        assert not old.exists() and young.exists()
        entries = read_audit(log)
        assert len(entries) == 1
        assert (entries[0].action, entries[0].actor, entries[0].object, entries[0].result) == (
            "purge_trash", "system", "Old", "ok")
        assert entries[0].trash_path == str(old)

    def test_age_comes_from_the_entry_name_not_file_times(self, tmp_path):
        # A tar restore can reset mtimes; the prefix is authoritative.
        trash, log = tmp_path / "trash", tmp_path / "log.jsonl"
        entry = move_to_trash(trash, "Obj", _file(tmp_path / "a.bmp"), None, NOW - timedelta(days=40))
        import os
        os.utime(entry, (NOW.timestamp(), NOW.timestamp()))
        assert [p.object for p in purge_trash(trash, 30, NOW, log)] == ["Obj"]

    def test_exactly_at_retention_is_kept(self, tmp_path):
        trash = tmp_path / "trash"
        move_to_trash(trash, "Obj", _file(tmp_path / "a.bmp"), None, NOW - timedelta(days=30))
        assert purge_trash(trash, 30, NOW, tmp_path / "log.jsonl") == []

    def test_foreign_entries_are_never_purged(self, tmp_path):
        trash = tmp_path / "trash"
        (trash / "keep-me").mkdir(parents=True)
        purge_trash(trash, 30, NOW, tmp_path / "log.jsonl")
        assert (trash / "keep-me").exists()

    def test_a_symlinked_entry_is_unlinked_without_touching_its_target(self, tmp_path):
        trash, target = tmp_path / "trash", tmp_path / "precious"
        _file(target / "keep.bmp")
        trash.mkdir()
        (trash / "20200101T000000Z__Link").symlink_to(target, target_is_directory=True)
        purge_trash(trash, 30, NOW, tmp_path / "log.jsonl")
        assert not (trash / "20200101T000000Z__Link").exists()
        assert (target / "keep.bmp").is_file()

    def test_missing_trash_root_purges_nothing(self, tmp_path):
        assert purge_trash(tmp_path / "none", 30, NOW, tmp_path / "log.jsonl") == []


class TestReviewFindingsTrash:
    def test_object_names_ending_in_double_underscore_digits_round_trip(self, tmp_path):
        # quote() never encodes "_", so without explicit encoding "a__2" parsed back as "a".
        trash = tmp_path / "trash"
        move_to_trash(trash, "a__2", _file(tmp_path / "x.bmp"), None, NOW)
        move_to_trash(trash, "Sample_01", _file(tmp_path / "y.bmp"), None, NOW)
        assert sorted(e.object for e in list_trash(trash)) == ["Sample_01", "a__2"]

    def test_purge_rejects_naive_now_and_negative_retention(self, tmp_path):
        with pytest.raises(ValueError):
            purge_trash(tmp_path / "trash", 30, datetime(2026, 1, 1), tmp_path / "log.jsonl")
        with pytest.raises(ValueError):
            purge_trash(tmp_path / "trash", -1, NOW, tmp_path / "log.jsonl")

    def test_one_failing_entry_does_not_stop_the_purge_and_is_logged(self, tmp_path, monkeypatch):
        trash, log = tmp_path / "trash", tmp_path / "log.jsonl"
        bad = move_to_trash(trash, "Bad", _file(tmp_path / "b.bmp"), None, NOW - timedelta(days=40))
        good = move_to_trash(trash, "Good", _file(tmp_path / "g.bmp"), None, NOW - timedelta(days=40))
        import magniprep.object_trash as ot
        real_remove = ot._remove

        def flaky(path):
            if path == bad:
                raise PermissionError("denied")
            real_remove(path)

        monkeypatch.setattr(ot, "_remove", flaky)
        purged = purge_trash(trash, 30, NOW, log)
        assert [p.object for p in purged] == ["Good"]
        assert bad.exists() and not good.exists()
        results = {e.object: e.result for e in read_audit(log)}
        assert results["Good"] == "ok"
        assert results["Bad"].startswith("failed")

    def test_moving_a_folder_never_nests_it_inside_an_existing_entry(self, tmp_path):
        trash = tmp_path / "trash"
        first = tmp_path / "in" / "Obj"
        _file(first / "5x.bmp")
        a = move_to_trash(trash, "Obj", first, None, NOW)
        _file(first / "5x.bmp", b"second")
        b = move_to_trash(trash, "Obj", first, None, NOW)
        assert a != b
        assert (b / "5x.bmp").read_bytes() == b"second"
        assert not (a / "Obj").exists() and not (b / "Obj").exists()
