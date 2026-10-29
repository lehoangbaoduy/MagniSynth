"""Tests for the append-only upload change log (upload_features_PRD UP-FR24)."""
import json

import pytest

from magniprep.upload_audit import ACTIONS, AuditEntry, append_audit, latest_uploads, now_iso, read_audit


def _entry(**overrides):
    base = dict(at="2026-10-27T12:00:00+00:00", actor="guest:ana", action="upload", object="Obj",
                path="Obj/10x images/a.bmp", bytes=10, sha256="ab" * 32, trash_path=None, result="ok")
    base.update(overrides)
    return AuditEntry(**base)


class TestAppendAndRead:
    def test_round_trip_keeps_every_field(self, tmp_path):
        log = tmp_path / "reviews" / "upload_log.jsonl"
        entry = _entry()
        append_audit(log, entry)
        assert read_audit(log) == [entry]

    def test_is_append_only(self, tmp_path):
        log = tmp_path / "upload_log.jsonl"
        append_audit(log, _entry(path="Obj/a.bmp"))
        append_audit(log, _entry(path="Obj/b.bmp"))
        assert [e.path for e in read_audit(log)] == ["Obj/a.bmp", "Obj/b.bmp"]
        assert len(log.read_text().splitlines()) == 2

    def test_one_json_object_per_line_even_with_newlines_in_values(self, tmp_path):
        log = tmp_path / "upload_log.jsonl"
        append_audit(log, _entry(result="refused: name\nwith newline"))
        lines = log.read_text().splitlines()
        assert len(lines) == 1 and json.loads(lines[0])["result"] == "refused: name\nwith newline"

    def test_rejects_an_unknown_action(self, tmp_path):
        with pytest.raises(ValueError):
            append_audit(tmp_path / "log.jsonl", _entry(action="format_disk"))

    def test_known_actions(self):
        assert ACTIONS == frozenset({
            "create_object", "upload", "delete_image", "delete_object", "exclude", "unexclude", "purge_trash",
        })

    def test_skips_corrupt_lines_and_reports_them(self, tmp_path, capsys):
        log = tmp_path / "upload_log.jsonl"
        append_audit(log, _entry(path="Obj/a.bmp"))
        with log.open("a") as f:
            f.write("{truncated\n")
            f.write(json.dumps({"only": "garbage"}) + "\n")
        append_audit(log, _entry(path="Obj/b.bmp"))
        assert [e.path for e in read_audit(log)] == ["Obj/a.bmp", "Obj/b.bmp"]
        assert "skipping corrupt line" in capsys.readouterr().err

    def test_missing_log_reads_empty(self, tmp_path):
        assert read_audit(tmp_path / "none.jsonl") == []


class TestLatestUploads:
    def test_latest_successful_upload_per_path(self, tmp_path):
        log = tmp_path / "upload_log.jsonl"
        append_audit(log, _entry(actor="guest:a", path="Obj/x.bmp"))
        append_audit(log, _entry(actor="guest:b", path="Obj/x.bmp"))
        append_audit(log, _entry(actor="guest:c", path="Obj/x.bmp", result="refused: duplicate"))
        append_audit(log, _entry(actor="human", action="delete_image", path="Obj/y.bmp"))
        uploads = latest_uploads(log)
        assert set(uploads) == {"Obj/x.bmp"}
        assert uploads["Obj/x.bmp"].actor == "guest:b"


class TestNowIso:
    def test_is_timezone_aware_utc(self):
        assert now_iso().endswith("+00:00")


class TestReviewFindingsAudit:
    def test_append_after_a_torn_last_line_keeps_the_new_entry(self, tmp_path):
        log = tmp_path / "upload_log.jsonl"
        append_audit(log, _entry(path="Obj/a.bmp"))
        with log.open("a") as f:
            f.write('{"at": "torn')  # a killed process left no newline
        append_audit(log, _entry(path="Obj/b.bmp"))
        assert [e.path for e in read_audit(log)] == ["Obj/a.bmp", "Obj/b.bmp"]

    def test_non_utf8_bytes_are_skipped_not_fatal(self, tmp_path):
        log = tmp_path / "upload_log.jsonl"
        append_audit(log, _entry(path="Obj/a.bmp"))
        with log.open("ab") as f:
            f.write(b"\xff\xfe garbage\n")
        append_audit(log, _entry(path="Obj/b.bmp"))
        assert [e.path for e in read_audit(log)] == ["Obj/a.bmp", "Obj/b.bmp"]
