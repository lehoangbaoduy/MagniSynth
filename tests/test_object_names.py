"""Tests for object/file naming rules (upload_features_PRD UP-FR7, UP-FR11, UP-FR12, UP-FR14, UP-FR22)."""
import pytest

from magniprep.object_names import (
    InvalidNameError,
    case_insensitive_conflict,
    excluded_name,
    find_stem_collision,
    level_folder_name,
    overview_file_name,
    unexcluded_name,
    validate_file_name,
    validate_object_name,
)


class TestValidateObjectName:
    @pytest.mark.parametrize("name", [
        "Honeybee worker leg - composite",  # the real objects must stay valid
        "Hydrilla Verticillata Leaf",
        "A",
        "Sample_01 (left), v2.1",
        "x" * 80,
    ])
    def test_accepts_valid_names(self, name):
        assert validate_object_name(name) == name

    @pytest.mark.parametrize("name", [
        "", " leading space", "trailing space ", ".hidden", "ends with dot.", "x" * 81,
        "a/b", "a\\b", "..", ".", "semi;colon", "<script>", "tab\tname", "nul\x00name", "café",
    ])
    def test_rejects_invalid_names(self, name):
        with pytest.raises(InvalidNameError):
            validate_object_name(name)

    def test_respects_a_custom_max_length(self):
        assert validate_object_name("abc", max_length=3) == "abc"
        with pytest.raises(InvalidNameError):
            validate_object_name("abcd", max_length=3)

    def test_invalid_name_error_is_a_value_error(self):
        assert issubclass(InvalidNameError, ValueError)


class TestValidateFileName:
    @pytest.mark.parametrize("name", [
        "10x_1.bmp", "20x-14.TIF", "20x_30.bpm.bmp", "!10x_3.bmp", "10x_!1.bmp", "scan (2).jpeg", "a.png", "b.tiff",
    ])
    def test_accepts_valid_names(self, name):
        assert validate_file_name(name) == name

    @pytest.mark.parametrize("name", [
        "", "noext", "virus.exe", "image.gif", ".bmp", ".hidden.bmp", "a/b.bmp", "a\\b.bmp", "../x.bmp",
        "x.bmp:Zone.Identifier", "Zone.Identifier.bmp", "nul\x00.bmp", " lead.bmp", "a" * 117 + ".bmp",
        "<img>.bmp", "semi;colon.bmp",
    ])
    def test_rejects_invalid_names(self, name):
        with pytest.raises(InvalidNameError):
            validate_file_name(name)

    def test_max_length_counts_the_whole_name(self):
        name = "a" * 116 + ".bmp"  # exactly 120
        assert validate_file_name(name) == name


class TestCaseInsensitiveConflict:
    def test_finds_a_name_differing_only_by_case(self):
        assert case_insensitive_conflict(["Honeybee", "Other"], "honeybee") == "Honeybee"

    def test_returns_none_when_free(self):
        assert case_insensitive_conflict(["Honeybee"], "Hydrilla") is None


class TestFindStemCollision:
    def test_same_name_collides(self, tmp_path):
        (tmp_path / "10x_1.bmp").write_bytes(b"x")
        assert find_stem_collision(tmp_path, "10x_1.bmp") == "10x_1.bmp"

    def test_same_stem_different_extension_collides(self, tmp_path):
        # cropper.crop_filename keys crops on the stem: these two would overwrite each other's crop.
        (tmp_path / "20x_30.jpg").write_bytes(b"x")
        assert find_stem_collision(tmp_path, "20x_30.BMP") == "20x_30.jpg"

    def test_comparison_ignores_case(self, tmp_path):
        (tmp_path / "Scan.TIF").write_bytes(b"x")
        assert find_stem_collision(tmp_path, "scan.png") == "Scan.TIF"

    def test_double_extension_stems_differ_from_single(self, tmp_path):
        # The real data has 20x_30.bpm.bmp next to 20x_30.jpg: stems "20x_30.bpm" vs "20x_30".
        (tmp_path / "20x_30.bpm.bmp").write_bytes(b"x")
        assert find_stem_collision(tmp_path, "20x_30.jpg") is None

    def test_an_excluded_retake_does_not_block_its_replacement(self, tmp_path):
        # "!" marks a rejected/retake capture; uploading the retake under the clean name must work.
        (tmp_path / "!10x_3.bmp").write_bytes(b"x")
        assert find_stem_collision(tmp_path, "10x_3.bmp") is None

    def test_ignores_zone_identifier_sidecars_and_folders(self, tmp_path):
        (tmp_path / "a.bmp:Zone.Identifier").write_bytes(b"x")
        (tmp_path / "a.bmp.d").mkdir()
        assert find_stem_collision(tmp_path, "a.bmp") is None

    def test_missing_folder_has_no_collision(self, tmp_path):
        assert find_stem_collision(tmp_path / "absent", "a.bmp") is None


class TestLayoutNames:
    def test_level_folder_name(self):
        assert level_folder_name(10) == "10x images"
        assert level_folder_name(40) == "40x images"

    def test_overview_file_name_lowercases_the_extension(self):
        assert overview_file_name(5, "My Overview.TIF") == "5x.tif"
        assert overview_file_name(10, "a.bmp") == "10x.bmp"

    def test_overview_file_name_rejects_an_invalid_source_name(self):
        with pytest.raises(InvalidNameError):
            overview_file_name(5, "virus.exe")


class TestExclusionNames:
    def test_excluded_name_prefixes_a_bang(self):
        assert excluded_name("10x_3.bmp") == "!10x_3.bmp"

    def test_excluding_twice_is_refused(self):
        with pytest.raises(InvalidNameError):
            excluded_name("!10x_3.bmp")

    def test_unexcluded_name_strips_the_leading_bang(self):
        assert unexcluded_name("!10x_3.bmp") == "10x_3.bmp"

    def test_unexcluding_a_mid_name_bang_is_refused(self):
        # Hand-made exclusions like 10x_!1.bmp were not made by the app; only a leading "!" is reversible.
        with pytest.raises(InvalidNameError):
            unexcluded_name("10x_!1.bmp")


class TestWindowsReservedNames:
    """Data is pulled to Windows machines (plan/pull_uploads_fly.sh); device names break extraction there."""

    @pytest.mark.parametrize("name", ["CON", "nul", "Aux", "PRN", "COM1", "lpt9", "CON.backup"])
    def test_object_names(self, name):
        with pytest.raises(InvalidNameError):
            validate_object_name(name)

    @pytest.mark.parametrize("name", ["nul.bmp", "CON.png", "aux.tif", "com3.jpg", "LPT1.tiff"])
    def test_file_names(self, name):
        with pytest.raises(InvalidNameError):
            validate_file_name(name)

    @pytest.mark.parametrize("name", ["CONTROL", "nullable", "COM10 sample", "console.bmp"])
    def test_longer_words_are_fine(self, name):
        validator = validate_file_name if name.endswith(".bmp") else validate_object_name
        assert validator(name) == name
