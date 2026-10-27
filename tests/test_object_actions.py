"""Tests for object mutations (upload_features_PRD §6.2-6.6, UP-FR6-27; deferred UP-1 review items:
atomic collision-checked un-exclude, busy refusal, same-stem check across a whole level,
case-insensitive create, audit-log size cap)."""
import io
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest

from magniprep.decode_limiter import DecodeLimiter
from magniprep.folder_browser import inspect_folder
from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, write_manifest_json
from magniprep.object_actions import (
    ActionContext, ObjectActionError, create_object, delete_image, delete_object, set_excluded, upload_image,
)
from magniprep.object_state import object_status
from magniprep.upload_audit import read_audit
from magniprep.upload_config import UploadConfig
from magniprep.uploads import SpaceGuard

NOW = datetime(2026, 10, 27, 12, 0, tzinfo=timezone.utc)


def _png(shape=(48, 64), value=100, dtype=np.uint8):
    ok, buf = cv2.imencode(".png", np.full(shape, value, dtype=dtype))
    assert ok
    return buf.tobytes()


def _bmp(shape=(48, 64), value=100):
    ok, buf = cv2.imencode(".bmp", np.full(shape, value, dtype=np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture
def ctx(tmp_path):
    (tmp_path / "data").mkdir()
    return ActionContext(
        input_root=tmp_path / "data", output_root=tmp_path / "output", trash_root=tmp_path / "trash",
        cache_root=tmp_path / "cache", audit_path=tmp_path / "reviews" / "upload_log.jsonl",
        config=UploadConfig(), limiter=DecodeLimiter(2, 1), space=SpaceGuard(reserve_bytes=0),
        clock=lambda: NOW,
    )


def _upload(ctx, name, level, role, filename, data, actor="human"):
    return upload_image(ctx, name, level, role, filename, io.BytesIO(data), len(data), actor)


def _status_code(fn):
    with pytest.raises(ObjectActionError) as info:
        fn()
    return info.value.status


def _built(ctx, name="Bee"):
    create_object(ctx, name, "human")
    _upload(ctx, name, 5, "overview", "my overview.BMP", _bmp())
    _upload(ctx, name, 10, "image", "10x_1.bmp", _bmp(value=60))
    _upload(ctx, name, 10, "image", "10x_2.bmp", _bmp(value=70))


def _analyse(ctx, name, high_images):
    write_manifest_json([
        ManifestRecord(
            sample=name, low_mag=5, high_mag=10, low_image=f"{name}/5x.bmp", high_image=f"{name}/10x images/{h}",
            pair_kind="adjacent", status="skipped_low_confidence", crop_box=CropBox(0, 0, 9, 9), scale=0.5,
            confidence=1.0, confidence_threshold_used=None, registration_method="pyramid_ncc", chain_hops=(),
            chain_intermediate_images=(), reason=None, output_crop_path=None, run_id="r1", pipeline_version="0.1.0",
        ) for h in high_images
    ], ctx.output_root / name / "5x_to_10x" / "manifest.json")


class TestCreate:
    def test_creates_an_empty_incomplete_object_and_logs_it(self, ctx):
        assert create_object(ctx, "Bee", "guest:ana") == "Bee"
        assert (ctx.input_root / "Bee").is_dir()
        assert object_status(ctx.input_root, ctx.output_root, "Bee").state == "incomplete"
        entry = read_audit(ctx.audit_path)[-1]
        assert (entry.action, entry.actor, entry.object, entry.result) == ("create_object", "guest:ana", "Bee", "ok")

    @pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "CON", "<b>"])
    def test_invalid_names_are_400(self, ctx, name):
        assert _status_code(lambda: create_object(ctx, name, "human")) == 400

    def test_a_case_insensitive_clash_is_409(self, ctx):
        create_object(ctx, "Bee", "human")
        assert _status_code(lambda: create_object(ctx, "bee", "human")) == 409

    def test_stale_output_without_a_data_folder_is_409(self, ctx):
        (ctx.output_root / "Bee").mkdir(parents=True)
        assert _status_code(lambda: create_object(ctx, "Bee", "human")) == 409


class TestUpload:
    def test_builds_the_guided_layout(self, ctx):
        _built(ctx)
        assert sorted(p.relative_to(ctx.input_root).as_posix() for p in (ctx.input_root / "Bee").rglob("*")
                      if p.is_file()) == ["Bee/10x images/10x_1.bmp", "Bee/10x images/10x_2.bmp", "Bee/5x.bmp"]
        assert inspect_folder(ctx.input_root, "Bee")["ok"] is True
        assert object_status(ctx.input_root, ctx.output_root, "Bee").state == "awaiting_analysis"
        uploads = [e for e in read_audit(ctx.audit_path) if e.action == "upload"]
        assert len(uploads) == 3 and all(e.sha256 and e.bytes for e in uploads)

    def test_returns_size_digest_and_dimensions(self, ctx):
        create_object(ctx, "Bee", "human")
        result = _upload(ctx, "Bee", 5, "overview", "o.png", _png())
        assert result["path"] == "Bee/5x.png" and (result["width"], result["height"]) == (64, 48)
        assert result["warning"] is None

    def test_unknown_or_nested_object_is_404(self, ctx):
        (ctx.input_root / "A" / "B").mkdir(parents=True)
        assert _status_code(lambda: _upload(ctx, "Nope", 5, "overview", "o.png", _png())) == 404
        assert _status_code(lambda: _upload(ctx, "A/B", 5, "overview", "o.png", _png())) == 404

    @pytest.mark.parametrize("level,role", [(40, "overview"), (7, "image"), (10, "thumbnail")])
    def test_invalid_level_or_role_is_400(self, ctx, level, role):
        create_object(ctx, "Bee", "human")
        assert _status_code(lambda: _upload(ctx, "Bee", level, role, "x.png", _png())) == 400

    def test_a_second_overview_is_409(self, ctx):
        _built(ctx)
        assert _status_code(lambda: _upload(ctx, "Bee", 5, "overview", "again.png", _png())) == 409

    def test_overview_must_be_below_every_existing_level(self, ctx):
        create_object(ctx, "Bee", "human")
        _upload(ctx, "Bee", 10, "image", "10x_1.bmp", _bmp())
        assert _status_code(lambda: _upload(ctx, "Bee", 20, "overview", "o.png", _png())) == 409

    def test_images_must_be_above_the_overview_level(self, ctx):
        _built(ctx)
        assert _status_code(lambda: _upload(ctx, "Bee", 5, "image", "5x_b.png", _png())) == 400

    @pytest.mark.parametrize("filename", ["10x_1.bmp", "10X_1.BMP", "10x_1.png"])
    def test_same_name_or_stem_is_409(self, ctx, filename):
        _built(ctx)
        assert _status_code(lambda: _upload(ctx, "Bee", 10, "image", filename, _png())) == 409

    def test_same_stem_as_a_root_file_of_the_level_is_409(self, ctx):
        # Deferred UP-1 review item: collide across ALL images of the magnification, not just the folder.
        _built(ctx)
        (ctx.input_root / "Bee" / "20x_7.png").write_bytes(_png())
        assert _status_code(lambda: _upload(ctx, "Bee", 20, "image", "20x_7.bmp", _bmp())) == 409

    def test_a_level_present_only_as_root_files_refuses_uploads(self, ctx):
        _built(ctx)
        (ctx.input_root / "Bee" / "20x_1.png").write_bytes(_png())
        assert _status_code(lambda: _upload(ctx, "Bee", 20, "image", "20x_2.png", _png())) == 409

    def test_writes_into_an_existing_hand_made_level_folder(self, ctx):
        _built(ctx)
        (ctx.input_root / "Bee" / "20x").mkdir()
        (ctx.input_root / "Bee" / "20x" / "20x-1.bmp").write_bytes(_bmp())
        assert _upload(ctx, "Bee", 20, "image", "20x-2.bmp", _bmp())["path"] == "Bee/20x/20x-2.bmp"

    @pytest.mark.parametrize("data", [_png(dtype=np.uint16), b"garbage"])
    def test_invalid_images_are_415_and_leave_no_file(self, ctx, data):
        create_object(ctx, "Bee", "human")
        assert _status_code(lambda: _upload(ctx, "Bee", 5, "overview", "o.png", data)) == 415
        assert not any((ctx.input_root / "Bee").iterdir())
        assert not any((ctx.cache_root / "incoming").glob("*"))

    @pytest.mark.parametrize("filename", ["../x.png", "a/b.png", "x.exe", "nul.png", ""])
    def test_invalid_file_names_are_400(self, ctx, filename):
        create_object(ctx, "Bee", "human")
        assert _status_code(lambda: _upload(ctx, "Bee", 10, "image", filename, _png())) == 400

    def test_mixed_resolution_is_accepted_with_a_warning(self, ctx):
        _built(ctx)
        result = _upload(ctx, "Bee", 10, "image", "10x_3.png", _png(shape=(24, 32)))
        assert result["warning"] and "resolution" in result["warning"]

    def test_adding_to_an_analysed_object_makes_it_new_images(self, ctx):
        _built(ctx)
        _analyse(ctx, "Bee", ["10x_1.bmp", "10x_2.bmp"])
        _upload(ctx, "Bee", 10, "image", "10x_3.bmp", _bmp())
        assert object_status(ctx.input_root, ctx.output_root, "Bee").state == "new_images"

    def test_refused_while_the_object_is_being_analysed(self, ctx):
        _built(ctx)
        busy = ActionContext(**{**ctx.__dict__, "is_busy": lambda name: name == "Bee"})
        assert _status_code(lambda: _upload(busy, "Bee", 10, "image", "10x_3.bmp", _bmp())) == 409

    def test_disk_reserve_is_507(self, ctx):
        create_object(ctx, "Bee", "human")
        usage = type("U", (), {"free": 10})()
        full = ActionContext(**{**ctx.__dict__, "space": SpaceGuard(reserve_bytes=1, disk_usage=lambda _: usage)})
        assert _status_code(lambda: _upload(full, "Bee", 5, "overview", "o.png", _png())) == 507

    def test_a_full_change_log_refuses_mutations(self, ctx):
        create_object(ctx, "Bee", "human")
        tiny = ActionContext(**{**ctx.__dict__, "config": UploadConfig(audit_log_max_bytes=10)})
        assert _status_code(lambda: _upload(tiny, "Bee", 5, "overview", "o.png", _png())) == 507


class TestDelete:
    def test_deletes_an_unlocked_image_to_trash(self, ctx):
        _built(ctx)
        delete_image(ctx, "Bee", "Bee/10x images/10x_2.bmp", "guest:ana")
        assert not (ctx.input_root / "Bee" / "10x images" / "10x_2.bmp").exists()
        assert list(ctx.trash_root.rglob("10x_2.bmp"))
        entry = read_audit(ctx.audit_path)[-1]
        assert (entry.action, entry.actor, entry.path) == ("delete_image", "guest:ana", "Bee/10x images/10x_2.bmp")
        assert entry.trash_path

    def test_a_locked_image_is_409_and_nothing_changes(self, ctx):
        _built(ctx)
        _analyse(ctx, "Bee", ["10x_1.bmp", "10x_2.bmp"])
        manifest = ctx.output_root / "Bee" / "5x_to_10x" / "manifest.json"
        before = manifest.read_bytes()
        assert _status_code(lambda: delete_image(ctx, "Bee", "Bee/10x images/10x_1.bmp", "human")) == 409
        assert (ctx.input_root / "Bee" / "10x images" / "10x_1.bmp").exists()
        assert manifest.read_bytes() == before

    def test_a_new_image_in_an_analysed_object_can_be_deleted(self, ctx):
        _built(ctx)
        _analyse(ctx, "Bee", ["10x_1.bmp", "10x_2.bmp"])
        _upload(ctx, "Bee", 10, "image", "10x_3.bmp", _bmp())
        delete_image(ctx, "Bee", "Bee/10x images/10x_3.bmp", "human")
        assert object_status(ctx.input_root, ctx.output_root, "Bee").state == "analysed"

    def test_unknown_path_is_404(self, ctx):
        _built(ctx)
        assert _status_code(lambda: delete_image(ctx, "Bee", "Bee/../Other/5x.bmp", "human")) == 404

    def test_deletes_an_unanalysed_object_with_confirmation(self, ctx):
        _built(ctx)
        assert _status_code(lambda: delete_object(ctx, "Bee", "bee", "human")) == 400
        delete_object(ctx, "Bee", "Bee", "human")
        assert not (ctx.input_root / "Bee").exists()
        assert read_audit(ctx.audit_path)[-1].action == "delete_object"

    def test_an_object_with_results_cannot_be_deleted(self, ctx):
        _built(ctx)
        _analyse(ctx, "Bee", ["10x_1.bmp", "10x_2.bmp"])
        assert _status_code(lambda: delete_object(ctx, "Bee", "Bee", "human")) == 409
        assert (ctx.input_root / "Bee").is_dir()


class TestExclude:
    def test_mark_and_unmark(self, ctx):
        _built(ctx)
        new_path = set_excluded(ctx, "Bee", "Bee/10x images/10x_2.bmp", True, "human")
        assert new_path == "Bee/10x images/!10x_2.bmp"
        assert (ctx.input_root / new_path).exists()
        assert set_excluded(ctx, "Bee", new_path, False, "human") == "Bee/10x images/10x_2.bmp"
        assert [e.action for e in read_audit(ctx.audit_path)][-2:] == ["exclude", "unexclude"]

    def test_unexclude_never_overwrites_a_retake(self, ctx):
        # Security review UP-1: a plain rename would silently replace the retake.
        _built(ctx)
        set_excluded(ctx, "Bee", "Bee/10x images/10x_2.bmp", True, "human")
        _upload(ctx, "Bee", 10, "image", "10x_2.png", _png(value=200))  # the retake
        retake = (ctx.input_root / "Bee" / "10x images" / "10x_2.png").read_bytes()
        assert _status_code(lambda: set_excluded(ctx, "Bee", "Bee/10x images/!10x_2.bmp", False, "human")) == 409
        assert (ctx.input_root / "Bee" / "10x images" / "10x_2.png").read_bytes() == retake

    def test_a_locked_image_cannot_change_exclusion(self, ctx):
        _built(ctx)
        _analyse(ctx, "Bee", ["10x_1.bmp", "10x_2.bmp"])
        assert _status_code(lambda: set_excluded(ctx, "Bee", "Bee/10x images/10x_1.bmp", True, "human")) == 409


class TestReviewFindingsUP3:
    def test_no_overview_can_be_added_to_an_analysed_object(self, ctx):
        # Code review UP-3 (HIGH): a 10x-overview object with results must not gain a 5x overview.
        create_object(ctx, "Bee", "human")
        _upload(ctx, "Bee", 10, "overview", "o.bmp", _bmp())
        _upload(ctx, "Bee", 20, "image", "20x_1.bmp", _bmp())
        (ctx.output_root / "Bee" / "10x_to_20x").mkdir(parents=True)
        (ctx.output_root / "Bee" / "10x_to_20x" / "manifest.json").write_text("[]")
        assert _status_code(lambda: _upload(ctx, "Bee", 5, "overview", "new.bmp", _bmp())) == 409
        assert not (ctx.input_root / "Bee" / "5x.bmp").exists()

    def test_a_symlinked_level_folder_is_never_written_through(self, ctx, tmp_path):
        _built(ctx)
        outside = tmp_path / "outside"
        outside.mkdir()
        (ctx.input_root / "Bee" / "20x images").symlink_to(outside, target_is_directory=True)
        status = _status_code(lambda: _upload(ctx, "Bee", 20, "image", "20x_1.bmp", _bmp()))
        assert status in (400, 409)
        assert not any(outside.iterdir())

    def test_a_failed_log_write_rolls_the_upload_back(self, ctx, monkeypatch):
        import magniprep.object_actions as actions
        create_object(ctx, "Bee", "human")
        monkeypatch.setattr(actions, "append_audit", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            _upload(ctx, "Bee", 5, "overview", "o.bmp", _bmp())
        assert not (ctx.input_root / "Bee" / "5x.bmp").exists()

    def test_a_full_trash_refuses_deletes(self, ctx):
        _built(ctx)
        full = ActionContext(**{**ctx.__dict__, "config": UploadConfig(trash_max_bytes=1)})
        delete_image(full, "Bee", "Bee/10x images/10x_2.bmp", "human")  # first delete fits (trash empty)
        assert _status_code(lambda: delete_image(full, "Bee", "Bee/10x images/10x_1.bmp", "human")) == 507

    def test_the_write_budget_limits_a_client(self, ctx):
        from magniprep.rate_limit import WriteBudget
        limited = ActionContext(**{**ctx.__dict__, "budget": WriteBudget(1, 10**9)})
        create_object(limited, "Bee", "human", rate_key="1.2.3.4")
        assert _status_code(lambda: create_object(limited, "Wasp", "human", rate_key="1.2.3.4")) == 429
        create_object(limited, "Wasp", "human", rate_key="5.6.7.8")
