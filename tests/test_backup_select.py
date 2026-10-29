"""Tests for magniprep.backup_select (spec MAGNI-DOM-013; upload_features_PRD
UP-FR40, §11 item 13): which objects a raw-image backup copies, from the
volume's change log and the last successful backup's marker."""
from datetime import datetime, timezone

from magniprep.backup_select import main, parse_marker, select_objects
from magniprep.upload_audit import read_audit
from tests.sync_fixtures import audit_line

LOG = [
    audit_line("2026-10-01T10:00:00+00:00", "create_object", "Old"),
    audit_line("2026-10-01T10:01:00+00:00", "upload", "Old"),
    audit_line("2026-10-02T09:00:00+00:00", "create_object", "Gone"),
    audit_line("2026-10-05T10:00:00+00:00", "upload", "New"),
    audit_line("2026-10-05T10:05:00+00:00", "exclude", "Edited"),
    audit_line("2026-10-05T10:06:00+00:00", "upload", "Refused", result="409 already exists"),
    audit_line("2026-10-05T10:07:00+00:00", "delete_object", "Gone"),
    audit_line("2026-10-05T11:00:00+00:00", "purge_trash", "Purged", actor="system"),
]


def _entries(tmp_path, lines=LOG):
    log = tmp_path / "upload_log.jsonl"
    log.write_text("\n".join(lines) + "\n")
    return read_audit(log), log


class TestSelection:
    def test_the_first_backup_takes_every_object_the_app_ever_changed(self, tmp_path):
        entries, _ = _entries(tmp_path)
        selection = select_objects(entries, None)
        assert selection.copy == ["Edited", "New", "Old"]
        assert selection.deleted == ["Gone"]
        assert selection.marker == "2026-10-05T11:00:00+00:00"

    def test_later_backups_take_only_objects_changed_after_the_marker(self, tmp_path):
        entries, _ = _entries(tmp_path)
        selection = select_objects(entries, parse_marker("2026-10-03T00:00:00+00:00"))
        assert selection.copy == ["Edited", "New"] and selection.deleted == ["Gone"]

    def test_refusals_and_purges_never_select_an_object(self, tmp_path):
        entries, _ = _entries(tmp_path)
        names = select_objects(entries, None)
        assert "Refused" not in names.copy and "Purged" not in names.copy

    def test_an_object_recreated_after_deletion_is_copied(self, tmp_path):
        entries, _ = _entries(tmp_path, LOG + [audit_line("2026-10-06T00:00:00+00:00", "create_object", "Gone")])
        selection = select_objects(entries, None)
        assert "Gone" in selection.copy and selection.deleted == []

    def test_nothing_new_selects_nothing_and_keeps_the_marker(self, tmp_path):
        entries, _ = _entries(tmp_path)
        marker = parse_marker("2026-10-05T11:00:00+00:00")
        selection = select_objects(entries, marker)
        assert selection.copy == [] and selection.deleted == []
        assert selection.marker == "2026-10-05T11:00:00+00:00"

    def test_an_empty_log_has_no_marker(self):
        assert select_objects([], None).marker is None

    def test_names_that_could_escape_the_backup_folder_are_skipped(self, tmp_path):
        entries, _ = _entries(tmp_path, [audit_line("2026-10-05T10:00:00+00:00", "upload", "../etc")])
        assert select_objects(entries, None).copy == []

    def test_a_far_future_timestamp_cannot_poison_the_marker(self, tmp_path):
        entries, _ = _entries(tmp_path, LOG + [audit_line("2099-01-01T00:00:00+00:00", "upload", "Future")])
        selection = select_objects(entries, None, now=datetime(2026, 10, 27, tzinfo=timezone.utc))
        assert "Future" not in selection.copy and selection.marker == "2026-10-05T11:00:00+00:00"

    def test_timestamps_compare_as_times_not_text(self, tmp_path):
        entries, _ = _entries(tmp_path, [audit_line("2026-10-05T12:00:00+02:00", "upload", "Zoned")])
        # 12:00+02:00 is 10:00 UTC: after a 09:30 UTC marker, and before an 11:00 UTC one
        # even though "12:00" sorts after "11:00" as text.
        assert select_objects(entries, datetime(2026, 10, 5, 9, 30, tzinfo=timezone.utc)).copy == ["Zoned"]
        assert select_objects(entries, datetime(2026, 10, 5, 11, 0, tzinfo=timezone.utc)).copy == []


class TestCli:
    def test_prints_tab_separated_lines_for_the_backup_script(self, tmp_path, capsys):
        _, log = _entries(tmp_path)
        marker = tmp_path / ".last_raw_backup"
        marker.write_text("2026-10-03T00:00:00+00:00\n")
        assert main([str(log), "--marker-file", str(marker)]) == 0
        lines = capsys.readouterr().out.splitlines()
        assert lines == ["copy\tEdited", "copy\tNew", "deleted\tGone", "marker\t2026-10-05T11:00:00+00:00"]

    def test_a_missing_marker_file_means_the_first_backup(self, tmp_path, capsys):
        _, log = _entries(tmp_path)
        assert main([str(log), "--marker-file", str(tmp_path / "absent")]) == 0
        assert "copy\tOld" in capsys.readouterr().out

    def test_a_missing_log_selects_nothing(self, tmp_path, capsys):
        assert main([str(tmp_path / "absent.jsonl"), "--marker-file", str(tmp_path / "m")]) == 0
        assert capsys.readouterr().out == ""

    def test_a_corrupt_marker_is_an_error_not_a_full_or_empty_backup(self, tmp_path, capsys):
        _, log = _entries(tmp_path)
        marker = tmp_path / ".last_raw_backup"
        marker.write_text("yesterday\n")
        assert main([str(log), "--marker-file", str(marker)]) == 2
