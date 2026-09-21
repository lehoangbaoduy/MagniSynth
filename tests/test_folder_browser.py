"""Tests for magniprep.folder_browser (Unit S, MAGNI-DOM-008): the server-side
folder browser and structure check behind the landing screen.

A browser cannot hand the server a real filesystem path, so the server lists
folders itself -- but ONLY under the configured data root. Every path from the
client is resolved and must stay inside that root (no absolute paths, `..`,
or symlinks out).
"""
import pytest

from magniprep.folder_browser import PathOutsideRootError, browse_folder, inspect_folder, resolve_under


def _touch(root, *rels):
    for rel in rels:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


STANDARD = ("5x.bmp", "5x.bmp:Zone.Identifier", "10x images/10x_1.bmp", "10x images/10x_2.bmp", "20x images/20x_1.jpg")


class TestResolveUnder:
    def test_resolves_a_relative_path_inside_the_root(self, tmp_path):
        (tmp_path / "a" / "b").mkdir(parents=True)
        assert resolve_under(tmp_path, "a/b") == (tmp_path / "a" / "b").resolve()

    def test_the_empty_path_is_the_root(self, tmp_path):
        assert resolve_under(tmp_path, "") == tmp_path.resolve()

    @pytest.mark.parametrize("bad", ["..", "../x", "a/../../x", "/etc", "/"])
    def test_paths_that_leave_the_root_are_refused(self, tmp_path, bad):
        with pytest.raises(PathOutsideRootError):
            resolve_under(tmp_path, bad)

    def test_a_symlink_pointing_outside_the_root_is_refused(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        root = tmp_path / "root"
        root.mkdir()
        (root / "link").symlink_to(outside, target_is_directory=True)
        with pytest.raises(PathOutsideRootError):
            resolve_under(root, "link")

    def test_a_nul_byte_is_refused(self, tmp_path):
        with pytest.raises(PathOutsideRootError):
            resolve_under(tmp_path, "a\x00b")


class TestBrowseFolder:
    def test_lists_subfolders_only_sorted_and_flags_object_like_ones(self, tmp_path):
        _touch(tmp_path, *[f"Honeybee/{f}" for f in STANDARD])
        _touch(tmp_path, "Notes/readme.txt", "loose_file.bmp")
        listing = browse_folder(tmp_path, "")
        assert [e["name"] for e in listing["entries"]] == ["Honeybee", "Notes"]
        assert [e["looks_like_object"] for e in listing["entries"]] == [True, False]
        assert listing["path"] == "" and listing["parent"] is None
        assert listing["entries"][0]["path"] == "Honeybee"

    def test_hidden_folders_are_not_listed(self, tmp_path):
        (tmp_path / ".git").mkdir()
        (tmp_path / "Visible").mkdir()
        assert [e["name"] for e in browse_folder(tmp_path, "")["entries"]] == ["Visible"]

    def test_a_nested_listing_has_breadcrumbs_and_a_parent(self, tmp_path):
        (tmp_path / "projects" / "Honeybee").mkdir(parents=True)
        listing = browse_folder(tmp_path, "projects")
        assert listing["parent"] == ""
        assert listing["breadcrumbs"] == [{"name": "projects", "path": "projects"}]
        assert listing["entries"][0]["path"] == "projects/Honeybee"

    def test_marks_folders_that_already_have_results(self, tmp_path):
        (tmp_path / "A").mkdir()
        (tmp_path / "B").mkdir()
        listing = browse_folder(tmp_path, "", processed=frozenset({"B"}))
        assert [(e["name"], e["processed"]) for e in listing["entries"]] == [("A", False), ("B", True)]

    def test_a_very_long_listing_is_capped_and_says_so(self, tmp_path):
        for i in range(12):
            (tmp_path / f"d{i:02}").mkdir()
        listing = browse_folder(tmp_path, "", max_entries=5)
        assert len(listing["entries"]) == 5 and listing["truncated"] is True

    def test_browsing_a_file_or_a_missing_folder_is_an_error(self, tmp_path):
        _touch(tmp_path, "f.txt")
        for rel in ("f.txt", "nope"):
            with pytest.raises(ValueError):
                browse_folder(tmp_path, rel)

    def test_browsing_outside_the_root_is_refused(self, tmp_path):
        with pytest.raises(PathOutsideRootError):
            browse_folder(tmp_path, "..")


class TestInspectFolder:
    def _codes(self, report, severity=None):
        return [p["code"] for p in report["problems"] if severity in (None, p["severity"])]

    def test_a_standard_object_folder_is_ok_with_roles_assigned(self, tmp_path):
        _touch(tmp_path, *[f"Honeybee/{f}" for f in STANDARD])
        report = inspect_folder(tmp_path, "Honeybee")
        assert report["ok"] is True and report["problems"] == []
        assert report["name"] == "Honeybee" and report["already_processed"] is False
        assert [(l["magnification"], l["role"], l["source_kind"], l["image_count"], l["excluded_count"]) for l in report["levels"]] == [
            (5, "low_mag", "root_file", 1, 0), (10, "high_mag", "folder", 2, 0), (20, "high_mag", "folder", 1, 0),
        ]

    def test_the_tree_marks_each_entry_with_its_role(self, tmp_path):
        _touch(tmp_path, *[f"Honeybee/{f}" for f in STANDARD])
        tree = {n["name"]: n for n in inspect_folder(tmp_path, "Honeybee")["tree"]}
        assert tree["5x.bmp"]["role"] == "low_mag" and tree["5x.bmp"]["kind"] == "file"
        assert tree["10x images"]["role"] == "high_mag" and tree["10x images"]["kind"] == "dir"
        assert [c["name"] for c in tree["10x images"]["children"]] == ["10x_1.bmp", "10x_2.bmp"]
        assert "5x.bmp:Zone.Identifier" not in tree  # Windows download marker: silently skipped

    def test_a_folder_with_no_magnification_names_is_not_ok(self, tmp_path):
        _touch(tmp_path, "Empty/notes.txt", "Empty/photos/a.jpg")
        report = inspect_folder(tmp_path, "Empty")
        assert report["ok"] is False and self._codes(report, "error") == ["no_levels"]
        assert {n["name"]: n["role"] for n in report["tree"]} == {"notes.txt": "ignored", "photos": "ignored"}

    def test_a_single_magnification_is_not_ok(self, tmp_path):
        _touch(tmp_path, "Solo/5x.bmp")
        report = inspect_folder(tmp_path, "Solo")
        assert report["ok"] is False and self._codes(report, "error") == ["single_level"]

    def test_a_level_made_only_of_excluded_images_is_not_ok(self, tmp_path):
        _touch(tmp_path, "S/5x.bmp", "S/10x/10x_!1.bmp")
        report = inspect_folder(tmp_path, "S")
        assert report["ok"] is False and "empty_level" in self._codes(report, "error")

    def test_several_low_mag_images_is_only_a_warning(self, tmp_path):
        _touch(tmp_path, "S/5x_1.bmp", "S/5x_2.bmp", "S/10x/10x_1.bmp")
        report = inspect_folder(tmp_path, "S")
        assert report["ok"] is True and self._codes(report, "warning") == ["low_level_multiple_images"]

    def test_a_low_mag_level_in_a_folder_is_only_a_warning(self, tmp_path):
        _touch(tmp_path, "S/5x/5x_1.bmp", "S/10x/10x_1.bmp")
        report = inspect_folder(tmp_path, "S")
        assert report["ok"] is True and self._codes(report, "warning") == ["low_mag_not_root_file"]

    def test_a_higher_mag_level_that_is_a_single_root_file_is_only_a_warning(self, tmp_path):
        _touch(tmp_path, "S/5x.bmp", "S/10x.bmp", "S/20x/20x_1.bmp")
        report = inspect_folder(tmp_path, "S")
        assert report["ok"] is True and self._codes(report, "warning") == ["high_level_root_file"]

    def test_excluded_images_are_reported_as_info_and_shown_as_excluded(self, tmp_path):
        _touch(tmp_path, "S/5x.bmp", "S/10x/10x_1.bmp", "S/10x/10x_!2.bmp")
        report = inspect_folder(tmp_path, "S")
        assert report["ok"] is True and self._codes(report, "info") == ["excluded_images"]
        children = {c["name"]: c["role"] for n in report["tree"] if n["name"] == "10x" for c in n["children"]}
        assert children == {"10x_1.bmp": "high_mag", "10x_!2.bmp": "excluded"}
        assert [l["excluded_count"] for l in report["levels"]] == [0, 1]

    def test_unrecognised_entries_are_shown_as_ignored_with_a_reason(self, tmp_path):
        _touch(tmp_path, "S/5x.bmp", "S/10x/10x_1.bmp", "S/misc/a.bmp")
        node = next(n for n in inspect_folder(tmp_path, "S")["tree"] if n["name"] == "misc")
        assert node["role"] == "ignored" and "not recognized" in node["note"].lower()

    def test_a_long_folder_shows_the_first_few_files_and_a_count(self, tmp_path):
        _touch(tmp_path, "S/5x.bmp", *[f"S/10x/10x_{i}.bmp" for i in range(20)])
        node = next(n for n in inspect_folder(tmp_path, "S")["tree"] if n["name"] == "10x")
        assert len(node["children"]) == 7 and node["children"][-1]["kind"] == "more"
        assert "14 more" in node["children"][-1]["name"]

    def test_reports_whether_results_already_exist(self, tmp_path):
        _touch(tmp_path, "S/5x.bmp", "S/10x/10x_1.bmp")
        assert inspect_folder(tmp_path, "S", processed=frozenset({"S"}))["already_processed"] is True

    def test_a_nested_object_is_named_by_its_path(self, tmp_path):
        _touch(tmp_path, "proj/S/5x.bmp", "proj/S/10x/10x_1.bmp")
        assert inspect_folder(tmp_path, "proj/S")["name"] == "proj/S"

    def test_inspecting_the_root_itself_or_outside_it_is_an_error(self, tmp_path):
        with pytest.raises(ValueError):
            inspect_folder(tmp_path, "")
        with pytest.raises(PathOutsideRootError):
            inspect_folder(tmp_path, "../x")


def test_an_unreadable_level_folder_is_reported_not_raised(tmp_path, monkeypatch):
    from pathlib import Path

    _touch(tmp_path, "S/5x.bmp", "S/10x/10x_1.bmp")
    real_iterdir = Path.iterdir

    def flaky(self):
        if self.name == "10x":
            raise PermissionError("denied")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", flaky)
    report = inspect_folder(tmp_path, "S")
    assert report["ok"] is False
