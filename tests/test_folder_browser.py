"""Tests for magniprep.folder_browser (Unit S, MAGNI-DOM-008, and its
follow-up: "Choose folder" is the same browser as the in-root one, just not
confined to it).

`resolve_under`/`inspect_folder` stay confined to the configured data root --
every path from the client must resolve to stay inside it (no absolute
paths, `..`, or symlinks out). `browse_any`/`inspect_absolute_folder` are
deliberately unconfined (see their own docstrings and review_app.py's
"Security posture" section for why that's safe).
"""
from pathlib import Path

import pytest

from magniprep.folder_browser import PathOutsideRootError, browse_any, inspect_folder, resolve_under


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


class TestInspectAbsoluteFolder:
    """Unit S follow-up: the native 'Choose folder' picker hands back an
    absolute path that may be anywhere on disk, not just under the data
    root -- inspect_absolute_folder validates it the same way regardless."""

    def test_a_folder_inside_the_root_behaves_like_inspect_folder(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        _touch(root, "Bee/5x.bmp", "Bee/10x/10x_1.bmp")
        by_rel = inspect_folder(root, "Bee")
        by_abs = inspect_absolute_folder(root, root / "Bee")
        assert by_abs["name"] == by_rel["name"] == "Bee"
        assert by_abs["ok"] == by_rel["ok"] is True
        assert by_abs["external"] is False

    def test_a_folder_outside_the_root_is_named_by_its_own_basename(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        external = tmp_path / "elsewhere" / "Widget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        report = inspect_absolute_folder(root, external)
        assert report["name"] == "Widget" and report["ok"] is True
        assert report["external"] is True
        assert report["absolute_path"] == str(external.resolve())

    def test_an_invalid_external_folder_is_reported_not_raised(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        external = tmp_path / "elsewhere" / "Empty"
        external.mkdir(parents=True)
        report = inspect_absolute_folder(root, external)
        assert report["ok"] is False and report["problems"][0]["code"] == "no_levels"

    def test_a_missing_folder_or_a_file_is_an_error(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        _touch(tmp_path, "a_file.txt")
        for bad in (tmp_path / "nope", tmp_path / "a_file.txt"):
            with pytest.raises(ValueError):
                inspect_absolute_folder(root, bad)

    def test_picking_the_data_root_itself_is_an_error(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        with pytest.raises(ValueError):
            inspect_absolute_folder(root, root)

    def test_two_different_external_folders_with_the_same_name_conflict(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        first = tmp_path / "a" / "Widget"
        second = tmp_path / "b" / "Widget"
        _touch(first, "5x.bmp", "10x/10x_1.bmp")
        _touch(second, "5x.bmp", "10x/10x_1.bmp")
        known = {"Widget": str(first.resolve())}
        report = inspect_absolute_folder(root, second, known_external=known)
        assert report["ok"] is False
        assert any(p["code"] == "name_conflict" for p in report["problems"])

    def test_re_picking_the_same_external_folder_is_not_a_conflict(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        external = tmp_path / "elsewhere" / "Widget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        known = {"Widget": str(external.resolve())}
        report = inspect_absolute_folder(root, external, known_external=known)
        assert report["ok"] is True


class TestExternalFolderGuards:
    def test_picking_the_filesystem_root_or_an_empty_named_folder_is_refused(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        with pytest.raises(ValueError):
            inspect_absolute_folder(root, Path("/"))

    def test_a_relative_path_is_refused_not_silently_resolved_against_cwd(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        with pytest.raises(ValueError):
            inspect_absolute_folder(root, "some/relative/path")

    def test_the_conflict_message_does_not_leak_the_other_folders_path(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        first = tmp_path / "a" / "Widget"
        second = tmp_path / "b" / "Widget"
        _touch(second, "5x.bmp", "10x/10x_1.bmp")
        known = {"Widget": str(first.resolve())}
        report = inspect_absolute_folder(root, second, known_external=known)
        message = next(p["message"] for p in report["problems"] if p["code"] == "name_conflict")
        assert str(first) not in message


class TestBrowseAny:
    """Unit S follow-up (revised): 'Choose folder' is the same folder browser
    as the in-root one, just not confined to `input_root` -- so it needs its
    own unconfined listing, `browse_any`, that the setup screen's Browse
    panel uses for every navigation, in-root or not."""

    def test_the_default_view_lists_the_data_root_itself(self, tmp_path):
        root = tmp_path / "root"
        _touch(root, *[f"Honeybee/{f}" for f in STANDARD])
        _touch(root, "loose_file.bmp")
        listing = browse_any(root)
        assert listing["path"] == str(root.resolve())
        assert listing["is_data_root"] is True
        assert [e["name"] for e in listing["entries"]] == ["Honeybee"]
        assert listing["entries"][0]["looks_like_object"] is True
        assert listing["entries"][0]["path"] == str((root / "Honeybee").resolve())

    def test_hidden_folders_are_not_listed(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        (root / ".git").mkdir()
        (root / "Visible").mkdir()
        assert [e["name"] for e in browse_any(root)["entries"]] == ["Visible"]

    def test_can_navigate_outside_the_data_root(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        outside = tmp_path / "elsewhere"
        (outside / "Widget").mkdir(parents=True)
        listing = browse_any(root, str(outside))
        assert listing["path"] == str(outside.resolve())
        assert listing["is_data_root"] is False
        assert [e["name"] for e in listing["entries"]] == ["Widget"]

    def test_a_child_that_is_itself_the_data_root_is_flagged(self, tmp_path):
        root = tmp_path / "parent" / "root"
        root.mkdir(parents=True)
        (tmp_path / "parent" / "Sibling").mkdir()
        listing = browse_any(root, str(root.parent))
        flags = {e["name"]: e["is_data_root"] for e in listing["entries"]}
        assert flags == {"root": True, "Sibling": False}

    def test_an_in_root_entry_is_tagged_processed_by_its_relative_name(self, tmp_path):
        root = tmp_path / "root"
        _touch(root, "A/5x.bmp", "B/5x.bmp")
        listing = browse_any(root, processed=frozenset({"B"}))
        assert {e["name"]: e["processed"] for e in listing["entries"]} == {"A": False, "B": True}

    def test_an_out_of_root_entry_is_tagged_processed_via_the_registry(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        external = tmp_path / "elsewhere"
        (external / "Gadget").mkdir(parents=True)
        listing = browse_any(root, str(external), known_external={"Gadget": str((external / "Gadget").resolve())})
        assert next(e for e in listing["entries"] if e["name"] == "Gadget")["processed"] is True

    def test_the_parent_field_lets_the_caller_step_up_past_the_data_root(self, tmp_path):
        root = tmp_path / "parent" / "root"
        root.mkdir(parents=True)
        listing = browse_any(root)
        assert listing["parent"] == str(root.parent.resolve())

    def test_the_filesystem_root_has_no_parent(self, tmp_path):
        listing = browse_any(tmp_path, "/")
        assert listing["parent"] is None

    def test_breadcrumbs_cover_every_path_segment(self, tmp_path):
        root = tmp_path / "a" / "b"
        root.mkdir(parents=True)
        listing = browse_any(root)
        assert listing["breadcrumbs"][-1] == {"name": "b", "path": str(root.resolve())}
        assert listing["breadcrumbs"][-2]["path"] == str(root.resolve().parent)

    def test_a_very_long_listing_is_capped_and_says_so(self, tmp_path):
        root = tmp_path / "root"
        for i in range(12):
            (root / f"d{i:02}").mkdir(parents=True)
        listing = browse_any(root, max_entries=5)
        assert len(listing["entries"]) == 5 and listing["truncated"] is True

    def test_browsing_a_file_or_a_missing_folder_is_an_error(self, tmp_path):
        root = tmp_path / "root"
        _touch(root, "f.txt")
        for bad in (str(root / "f.txt"), str(root / "nope")):
            with pytest.raises(ValueError):
                browse_any(root, bad)

    def test_a_non_empty_relative_path_is_refused_not_resolved_against_cwd(self, tmp_path):
        for bad in ("..", "../..", "relative/path"):
            with pytest.raises(ValueError):
                browse_any(tmp_path, bad)

    def test_a_nul_byte_is_refused(self, tmp_path):
        with pytest.raises(ValueError):
            browse_any(tmp_path, "a\x00b")


class TestSymlinkLoopsAreRefusedNotRaised:
    """Security-review finding: Path.resolve() raises RuntimeError (not
    OSError/ValueError) on a self-referential symlink. Every one of these
    functions now accepts a client-supplied path that may point anywhere on
    disk -- including into an extracted archive or mounted share the operator
    didn't create -- so a symlink loop must come back as an ordinary
    ValueError, not an uncaught RuntimeError that kills the request."""

    def test_browse_any_refuses_a_symlink_loop(self, tmp_path):
        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        with pytest.raises(ValueError):
            browse_any(tmp_path, str(loop))

    def test_resolve_under_refuses_a_symlink_loop(self, tmp_path):
        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        with pytest.raises(PathOutsideRootError):
            resolve_under(tmp_path, "loop")

    def test_inspect_absolute_folder_refuses_a_symlink_loop(self, tmp_path):
        from magniprep.folder_browser import inspect_absolute_folder

        root = tmp_path / "root"
        root.mkdir()
        loop = tmp_path / "loop"
        loop.symlink_to(loop)
        with pytest.raises(ValueError):
            inspect_absolute_folder(root, loop)


class TestMixedResolution:
    """upload_features_PRD UP-FR16: chaining and crop size assume one sensor resolution."""

    def _img(self, path, shape):
        import cv2
        import numpy as np
        path.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(path), np.full(shape, 90, dtype=np.uint8))

    def test_different_sizes_are_a_blocking_error(self, tmp_path):
        self._img(tmp_path / "Obj" / "5x.bmp", (48, 64))
        self._img(tmp_path / "Obj" / "10x images" / "10x_1.bmp", (24, 32))
        report = inspect_folder(tmp_path, "Obj")
        codes = {p["code"]: p["severity"] for p in report["problems"]}
        assert codes.get("mixed_resolution") == "error" and report["ok"] is False

    def test_same_sizes_and_excluded_outliers_are_fine(self, tmp_path):
        self._img(tmp_path / "Obj" / "5x.bmp", (48, 64))
        self._img(tmp_path / "Obj" / "10x images" / "10x_1.bmp", (48, 64))
        self._img(tmp_path / "Obj" / "10x images" / "!10x_2.bmp", (24, 32))
        report = inspect_folder(tmp_path, "Obj")
        assert "mixed_resolution" not in {p["code"] for p in report["problems"]} and report["ok"] is True
