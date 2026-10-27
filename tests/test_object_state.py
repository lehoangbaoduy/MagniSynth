"""Tests for derived object state and the locked-image rule (upload_features_PRD §5.1, §5.2,
UP-FR8; spec MAGNI-DOM-009's ObjectLifecycle state machine)."""
import itertools

import cv2
import numpy as np
import pytest

from magniprep.geometry import CropBox
from magniprep.manifest import ManifestRecord, write_manifest_json
from magniprep.object_state import (
    ANALYSED,
    AWAITING_ANALYSIS,
    INCOMPLETE,
    LIFECYCLE_STATES,
    NEW_IMAGES,
    TRASHED,
    ObjectNotFoundError,
    can_trash_object,
    has_results,
    is_valid_transition,
    object_references,
    object_status,
    output_exists,
)

OBJ = "Specimen"


def _image(path, shape=(30, 40)):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full(shape, 128, dtype=np.uint8))


def _object(input_root, overview=True, tens=("10x_1.bmp", "10x_2.bmp"), twenties=()):
    folder = input_root / OBJ
    folder.mkdir(parents=True, exist_ok=True)
    if overview:
        _image(folder / "5x.bmp")
    for name in tens:
        _image(folder / "10x images" / name)
    for name in twenties:
        _image(folder / "20x images" / name)
    return folder


def _record(low, high, *, low_mag=5, high_mag=10, status="skipped_low_confidence", chain=()):
    return ManifestRecord(
        sample=OBJ, low_mag=low_mag, high_mag=high_mag, low_image=low, high_image=high,
        pair_kind="adjacent" if not chain else "skip_level_chained", status=status,
        crop_box=CropBox(0, 0, 9, 9) if status != "error" else None, scale=low_mag / high_mag,
        confidence=1.0, confidence_threshold_used=None, registration_method="pyramid_ncc",
        chain_hops=(), chain_intermediate_images=tuple(chain), reason=None, output_crop_path=None,
        run_id="r1", pipeline_version="0.1.0",
    )


def _manifest(output_root, low_mag, high_mag, records):
    write_manifest_json(records, output_root / OBJ / f"{low_mag}x_to_{high_mag}x" / "manifest.json")


def _analyse_all_tens(output_root, tens=("10x_1.bmp", "10x_2.bmp")):
    _manifest(output_root, 5, 10, [_record(f"{OBJ}/5x.bmp", f"{OBJ}/10x images/{t}") for t in tens])


class TestLifecycleTable:
    """Every case generate_tests enumerated for ObjectLifecycle: 7 valid, 13 invalid."""

    VALID = {
        (INCOMPLETE, AWAITING_ANALYSIS), (INCOMPLETE, TRASHED),
        (AWAITING_ANALYSIS, INCOMPLETE), (AWAITING_ANALYSIS, ANALYSED), (AWAITING_ANALYSIS, TRASHED),
        (ANALYSED, NEW_IMAGES), (NEW_IMAGES, ANALYSED),
    }

    @pytest.mark.parametrize("src,dst", [
        (a, b) for a, b in itertools.product(
            (INCOMPLETE, AWAITING_ANALYSIS, ANALYSED, NEW_IMAGES, TRASHED),
            (INCOMPLETE, AWAITING_ANALYSIS, ANALYSED, NEW_IMAGES, TRASHED),
        ) if a != b
    ])
    def test_transition_table(self, src, dst):
        assert is_valid_transition(src, dst) is ((src, dst) in self.VALID)

    def test_states_constant_lists_every_state(self):
        assert set(LIFECYCLE_STATES) == {INCOMPLETE, AWAITING_ANALYSIS, ANALYSED, NEW_IMAGES, TRASHED}

    @pytest.mark.parametrize("state,allowed", [
        (INCOMPLETE, True), (AWAITING_ANALYSIS, True), (ANALYSED, False), (NEW_IMAGES, False),
    ])
    def test_only_objects_without_results_can_be_trashed(self, state, allowed):
        assert can_trash_object(state) is allowed


class TestDerivedTransitions:
    """The valid transitions, produced by real file-system changes rather than asserted."""

    def test_incomplete_to_awaiting_analysis_when_a_second_level_arrives(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp, tens=())
        assert object_status(inp, out, OBJ).state == INCOMPLETE
        _image(inp / OBJ / "10x images" / "10x_1.bmp")
        assert object_status(inp, out, OBJ).state == AWAITING_ANALYSIS

    def test_awaiting_analysis_back_to_incomplete_when_the_level_is_emptied(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp, tens=("10x_1.bmp",))
        assert object_status(inp, out, OBJ).state == AWAITING_ANALYSIS
        (inp / OBJ / "10x images" / "10x_1.bmp").unlink()
        assert object_status(inp, out, OBJ).state == INCOMPLETE

    def test_awaiting_analysis_to_analysed_when_manifests_reference_everything(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp)
        _analyse_all_tens(out)
        status = object_status(inp, out, OBJ)
        assert status.state == ANALYSED and status.new_count == 0

    def test_analysed_to_new_images_and_back(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp)
        _analyse_all_tens(out)
        _image(inp / OBJ / "10x images" / "10x_3.bmp")
        status = object_status(inp, out, OBJ)
        assert status.state == NEW_IMAGES and status.new_count == 1
        _analyse_all_tens(out, tens=("10x_1.bmp", "10x_2.bmp", "10x_3.bmp"))
        assert object_status(inp, out, OBJ).state == ANALYSED

    def test_first_problem_explains_an_incomplete_object(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        (inp / OBJ).mkdir(parents=True)
        status = object_status(inp, out, OBJ)
        assert status.state == INCOMPLETE
        assert status.first_problem and "No magnification images" in status.first_problem
        assert status.images == ()


class TestLocks:
    def test_every_reference_kind_locks_its_image(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp, tens=("10x_1.bmp", "10x_2.bmp", "10x_9.bmp"), twenties=("20x_1.bmp", "20x_2.bmp"))
        _image(inp / OBJ / "10x images" / "!10x_x.bmp")
        _image(inp / OBJ / "10x images" / "10x_bad.bmp")
        _manifest(out, 5, 10, [
            _record(f"{OBJ}/5x.bmp", f"{OBJ}/10x images/10x_1.bmp"),
            # level-scoped excluded_input / error records reference a single image in both fields
            _record(f"{OBJ}/10x images/!10x_x.bmp", f"{OBJ}/10x images/!10x_x.bmp",
                    low_mag=10, high_mag=10, status="excluded_input"),
            _record(f"{OBJ}/10x images/10x_bad.bmp", f"{OBJ}/10x images/10x_bad.bmp",
                    low_mag=10, high_mag=10, status="error"),
        ])
        _manifest(out, 5, 20, [
            _record(f"{OBJ}/5x.bmp", f"{OBJ}/20x images/20x_1.bmp", low_mag=5, high_mag=20,
                    chain=(f"{OBJ}/10x images/10x_2.bmp",)),
        ])
        refs = object_references(out, OBJ)
        assert refs == {
            f"{OBJ}/5x.bmp", f"{OBJ}/10x images/10x_1.bmp", f"{OBJ}/10x images/!10x_x.bmp",
            f"{OBJ}/10x images/10x_bad.bmp", f"{OBJ}/20x images/20x_1.bmp", f"{OBJ}/10x images/10x_2.bmp",
        }
        by_path = {img.path: img for img in object_status(inp, out, OBJ).images}
        for path in refs:
            assert by_path[path].locked and not by_path[path].is_new, path
        for path in (f"{OBJ}/10x images/10x_9.bmp", f"{OBJ}/20x images/20x_2.bmp"):
            assert not by_path[path].locked and by_path[path].is_new, path

    def test_an_error_record_with_no_low_image_still_locks_its_high_image(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp, tens=("10x_1.bmp",))
        _manifest(out, 5, 10, [_record(None, f"{OBJ}/10x images/10x_1.bmp", status="error")])
        assert object_references(out, OBJ) == {f"{OBJ}/10x images/10x_1.bmp"}

    def test_nothing_is_locked_or_new_before_any_analysis(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp)
        status = object_status(inp, out, OBJ)
        assert status.state == AWAITING_ANALYSIS
        assert all(not i.locked and not i.is_new for i in status.images)
        assert status.new_count == 0

    def test_unreadable_results_lock_everything_fail_safe(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp)
        bad = out / OBJ / "5x_to_10x" / "manifest.json"
        bad.parent.mkdir(parents=True)
        bad.write_text("{not json")
        status = object_status(inp, out, OBJ)
        assert all(i.locked for i in status.images)
        assert status.new_count == 0
        assert status.state == ANALYSED
        assert "could not be read" in status.first_problem

    def test_references_of_another_object_do_not_count(self, tmp_path):
        out = tmp_path / "out"
        write_manifest_json([_record("Other/5x.bmp", "Other/10x images/10x_1.bmp")],
                            out / "Other" / "5x_to_10x" / "manifest.json")
        assert object_references(out, OBJ) == frozenset()


class TestImageListing:
    def test_roles_paths_sizes_and_exclusion(self, tmp_path):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp, tens=("10x_1.bmp",))
        _image(inp / OBJ / "10x images" / "!10x_2.bmp")
        (inp / OBJ / "10x images" / "notes.txt").write_text("ignored")
        images = object_status(inp, out, OBJ).images
        assert [(i.path, i.magnification, i.role, i.excluded) for i in images] == [
            (f"{OBJ}/5x.bmp", 5, "overview", False),
            (f"{OBJ}/10x images/!10x_2.bmp", 10, "image", True),
            (f"{OBJ}/10x images/10x_1.bmp", 10, "image", False),
        ]
        assert all(i.size_bytes == (inp / i.path).stat().st_size for i in images)

    def test_missing_object_folder_raises(self, tmp_path):
        with pytest.raises(ObjectNotFoundError):
            object_status(tmp_path / "in", tmp_path / "out", OBJ)

    def test_object_not_found_error_is_a_value_error(self):
        assert issubclass(ObjectNotFoundError, ValueError)


class TestResultsHelpers:
    def test_has_results_needs_a_manifest(self, tmp_path):
        out = tmp_path / "out"
        (out / OBJ / "5x_to_10x").mkdir(parents=True)
        assert not has_results(out, OBJ)
        (out / OBJ / "5x_to_10x" / "manifest.json").write_text("[]")
        assert has_results(out, OBJ)

    def test_output_exists_detects_stale_output_without_manifests(self, tmp_path):
        # UP-FR8: creating an object must be refused if output/<name>/ exists at all.
        out = tmp_path / "out"
        assert not output_exists(out, OBJ)
        (out / OBJ).mkdir(parents=True)
        assert output_exists(out, OBJ)


class TestReviewFindingsFailSafe:
    """Code/security review of UP-1: every path that can't prove an image is
    unreferenced must lock it."""

    @pytest.mark.parametrize("content", ["[]", "{}", '"text"', "[1, 2]", "[" * 100000])
    def test_malformed_or_empty_manifests_lock_everything(self, tmp_path, content):
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp)
        bad = out / OBJ / "5x_to_10x" / "manifest.json"
        bad.parent.mkdir(parents=True)
        bad.write_text(content)
        status = object_status(inp, out, OBJ)
        assert all(i.locked for i in status.images)
        assert status.new_count == 0

    def test_output_folder_without_manifest_locks_everything(self, tmp_path):
        # An analysis in progress (or interrupted) has created output/<name>/ but not written manifests yet.
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp)
        (out / OBJ / "5x_to_10x" / "crops").mkdir(parents=True)
        status = object_status(inp, out, OBJ)
        assert all(i.locked for i in status.images)
        assert "in progress or was interrupted" in status.first_problem

    @pytest.mark.parametrize("name", ["", ".", "..", "../x", "/etc", "a/../..", "nul\x00"])
    def test_names_that_are_not_a_folder_inside_the_root_are_not_found(self, tmp_path, name):
        (tmp_path / "in").mkdir()
        with pytest.raises(ObjectNotFoundError):
            object_status(tmp_path / "in", tmp_path / "out", name)

    def test_a_symlink_leading_outside_the_root_is_not_found(self, tmp_path):
        outside = tmp_path / "elsewhere"
        _image(outside / "5x.bmp")
        (tmp_path / "in").mkdir()
        (tmp_path / "in" / "Esc").symlink_to(outside, target_is_directory=True)
        with pytest.raises(ObjectNotFoundError):
            object_status(tmp_path / "in", tmp_path / "out", "Esc")

    def test_unreferenced_lowest_level_images_are_never_new(self, tmp_path):
        # A second 5x image is never chosen as anyone's parent, and has nothing lower to pair with,
        # so incremental analysis can never reference it: it must not keep the object "new_images" forever.
        inp, out = tmp_path / "in", tmp_path / "out"
        _object(inp)
        _image(inp / OBJ / "5x_b.bmp")
        _analyse_all_tens(out)
        status = object_status(inp, out, OBJ)
        extra = next(i for i in status.images if i.path == f"{OBJ}/5x_b.bmp")
        assert not extra.is_new and not extra.locked
        assert status.state == ANALYSED
