"""Tests for the object-view helpers behind GET /api/object and /images/raw
(upload_features_PRD UP-FR1, UP-FR2, UP-FR5, §8)."""
import copy

import cv2
import numpy as np

from magniprep.object_routes import annotate_browse_states, object_view, raw_image_path
from magniprep.upload_audit import AuditEntry, append_audit


def _image(path, shape=(48, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full(shape, 80, dtype=np.uint8))


def _setup(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    _image(inp / "Obj" / "5x.bmp")
    _image(inp / "Obj" / "10x images" / "10x_1.bmp")
    _image(inp / "Obj" / "10x images" / "!10x_2.bmp")
    (inp / "Obj" / "notes.txt").write_text("not an image")
    _image(inp / "Other" / "5x.bmp")
    return inp, out


class TestObjectView:
    def test_groups_images_by_level_with_details(self, tmp_path):
        inp, out = _setup(tmp_path)
        log = tmp_path / "reviews" / "upload_log.jsonl"
        append_audit(log, AuditEntry(at="2026-10-27T12:00:00+00:00", actor="guest:ana", action="upload",
                                     object="Obj", path="Obj/10x images/10x_1.bmp", bytes=10, sha256="x",
                                     trash_path=None, result="ok"))
        view = object_view(inp, out, "Obj", log)
        assert view["name"] == "Obj" and view["state"] == "awaiting_analysis"
        assert [level["magnification"] for level in view["levels"]] == [5, 10]
        tens = {img["name"]: img for img in view["levels"][1]["images"]}
        assert set(tens) == {"10x_1.bmp", "!10x_2.bmp"}
        assert tens["!10x_2.bmp"]["excluded"] is True
        assert (tens["10x_1.bmp"]["width"], tens["10x_1.bmp"]["height"]) == (64, 48)
        assert tens["10x_1.bmp"]["uploaded_by"] == "guest:ana"
        assert tens["10x_1.bmp"]["uploaded_at"] == "2026-10-27T12:00:00+00:00"
        assert view["levels"][0]["images"][0]["role"] == "overview"
        assert view["report"]["ok"] is True

    def test_an_unreadable_image_still_lists_without_dimensions(self, tmp_path):
        inp, out = _setup(tmp_path)
        (inp / "Obj" / "10x images" / "10x_bad.bmp").write_bytes(b"garbage")
        view = object_view(inp, out, "Obj", tmp_path / "log.jsonl")
        bad = next(i for i in view["levels"][1]["images"] if i["name"] == "10x_bad.bmp")
        assert bad["width"] is None and bad["height"] is None


class TestRawImagePath:
    def test_resolves_a_listed_image(self, tmp_path):
        inp, out = _setup(tmp_path)
        assert raw_image_path(inp, out, "Obj", "Obj/10x images/10x_1.bmp") == (inp / "Obj/10x images/10x_1.bmp").resolve()

    def test_refuses_anything_not_listed_for_that_object(self, tmp_path):
        inp, out = _setup(tmp_path)
        for path in ("Other/5x.bmp", "Obj/notes.txt", "Obj/../Other/5x.bmp", "/etc/passwd", "", "Obj/10x images"):
            assert raw_image_path(inp, out, "Obj", path) is None, path

    def test_unknown_object_is_none(self, tmp_path):
        inp, out = _setup(tmp_path)
        assert raw_image_path(inp, out, "../x", "x/5x.bmp") is None


class TestAnnotateBrowseStates:
    def test_adds_state_and_name_to_object_entries_only_and_never_mutates(self, tmp_path):
        inp, out = _setup(tmp_path)
        (inp / "Empty").mkdir()
        root = inp.resolve()
        listing = {"path": str(root), "entries": [
            {"name": "Obj", "path": str(root / "Obj"), "looks_like_object": True},
            {"name": "Empty", "path": str(root / "Empty"), "looks_like_object": False},
        ]}
        original = copy.deepcopy(listing)
        annotated = annotate_browse_states(listing, inp, out)
        assert listing == original
        obj, empty = annotated["entries"]
        assert obj["state"] == "awaiting_analysis" and obj["object_name"] == "Obj"
        assert "state" not in empty

    def test_entries_outside_the_root_get_no_state(self, tmp_path):
        inp, out = _setup(tmp_path)
        _image(tmp_path / "elsewhere" / "Ext" / "5x.bmp")
        listing = {"path": str(tmp_path / "elsewhere"), "entries": [
            {"name": "Ext", "path": str(tmp_path / "elsewhere" / "Ext"), "looks_like_object": True},
        ]}
        assert "state" not in annotate_browse_states(listing, inp, out)["entries"][0]


class TestReviewFindingsUP2:
    def test_a_symlink_to_another_objects_image_is_not_served(self, tmp_path):
        inp, out = _setup(tmp_path)
        (inp / "Obj" / "10x images" / "10x_link.bmp").symlink_to(inp / "Other" / "5x.bmp")
        assert raw_image_path(inp, out, "Obj", "Obj/10x images/10x_link.bmp") is None

    def test_state_lookups_are_capped_but_every_object_can_still_be_opened(self, tmp_path):
        inp, out = _setup(tmp_path)
        root = inp.resolve()
        listing = {"entries": [
            {"name": "Obj", "path": str(root / "Obj"), "looks_like_object": True},
            {"name": "Other", "path": str(root / "Other"), "looks_like_object": True},
        ]}
        first, second = annotate_browse_states(listing, inp, out, max_state_entries=1)["entries"]
        assert "state" in first and "state" not in second
        assert first["object_name"] == "Obj" and second["object_name"] == "Other"

    def test_a_huge_image_lists_without_dimensions_and_is_never_decoded(self, tmp_path):
        from tests.test_image_header import _png_claiming
        inp, out = _setup(tmp_path)
        _png_claiming(inp / "Obj" / "10x images" / "bomb.png", 100_000, 100_000)
        view = object_view(inp, out, "Obj", tmp_path / "log.jsonl")
        bomb = next(i for i in view["levels"][1]["images"] if i["name"] == "bomb.png")
        assert bomb["width"] is None
