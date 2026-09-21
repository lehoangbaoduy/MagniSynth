"""Tests for magniprep.discovery (spec MAGNI-DOM-002).

Run directly against the real, already-known-inconsistent sample directories
in this repo (Honeybee worker leg - composite/, Hydrilla Verticillata Leaf/)
rather than synthetic fixtures — these are real regression fixtures for the
exact naming quirks (folder-name variation, "!" exclusions, double
extensions, format mixing) discovery must tolerate per the plan's §4/§12.
"""
from pathlib import Path

import pytest

from magniprep.discovery import (
    DiscoveredImage,
    ExcludedImage,
    Sample,
    discover_samples,
    extract_order_hint,
    find_magnification_token,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_ROOT = REPO_ROOT / "magnification images"

# Only classes that actually read FIXTURE_ROOT are skip-gated (it's a large,
# untracked local directory — absent on a fresh clone/CI checkout). Pure
# unit tests over synthetic data (token/hint parsing, tmp_path-constructed
# trees) must run everywhere regardless of whether the real fixtures exist.
requires_real_fixtures = pytest.mark.skipif(
    not FIXTURE_ROOT.is_dir(), reason="real 'magnification images/' fixture directory not present"
)


class TestFindMagnificationToken:
    @pytest.mark.parametrize(
        "name,expected",
        [
            ("10x images", 10),
            ("20x images", 20),
            ("10x", 10),
            ("20x", 20),
            ("5x", 5),
            ("5x.bmp", 5),
            ("10x_7", 10),
            ("20x-14", 20),
        ],
    )
    def test_recognizes_supported_tokens(self, name, expected):
        assert find_magnification_token(name) == expected

    @pytest.mark.parametrize("name", ["random folder", "notes.txt", ""])
    def test_returns_none_for_no_token(self, name):
        assert find_magnification_token(name) is None

    def test_does_not_match_embedded_digits_as_a_token(self):
        # "140x" must not be misread as containing "40x" — the digit run
        # immediately before "40x" disqualifies it as a standalone token.
        assert find_magnification_token("140x") is None
        assert find_magnification_token("100x") is None


class TestExtractOrderHint:
    @pytest.mark.parametrize(
        "stem,expected",
        [
            ("10x_7", 7),
            ("20x-14", 14),
            ("10x_!3", 3),
            ("5x", None),
            ("20x_30.bpm", None),  # known limitation: double extension defeats trailing-digit parsing
        ],
    )
    def test_extracts_trailing_digits(self, stem, expected):
        assert extract_order_hint(stem) == expected


@requires_real_fixtures
class TestDiscoverSamplesRealFixtures:
    @classmethod
    @pytest.fixture(scope="class")
    def samples(cls):
        return {s.name: s for s in discover_samples(FIXTURE_ROOT)}

    def test_finds_both_real_samples(self, samples):
        assert "Honeybee worker leg - composite" in samples
        assert "Hydrilla Verticillata Leaf" in samples

    def test_honeybee_5x_is_single_root_file_image(self, samples):
        honeybee = samples["Honeybee worker leg - composite"]
        level_5x = next(lvl for lvl in honeybee.levels if lvl.magnification == 5)
        assert level_5x.source_kind == "root_file"
        assert len(level_5x.images) == 1
        assert level_5x.images[0].relative_path.endswith("5x.bmp")

    def test_honeybee_10x_excludes_the_four_bang_prefixed_files(self, samples):
        honeybee = samples["Honeybee worker leg - composite"]
        level_10x = next(lvl for lvl in honeybee.levels if lvl.magnification == 10)
        # 10x_1..10x_10 (10) + 10x_14 (1) = 11 valid; 10x_!1,!2,!3,!5 (4) excluded.
        assert len(level_10x.images) == 11
        assert all("!" not in img.relative_path for img in level_10x.images)
        excluded_10x = [e for e in honeybee.excluded if "10x" in e.relative_path]
        assert len(excluded_10x) == 4
        assert all("!" in e.relative_path for e in excluded_10x)
        assert all(e.reason for e in excluded_10x)  # every exclusion has a stated reason
        assert all(e.magnification == 10 for e in excluded_10x)

    def test_honeybee_20x_counts_all_formats_including_double_extension_file(self, samples):
        honeybee = samples["Honeybee worker leg - composite"]
        level_20x = next(lvl for lvl in honeybee.levels if lvl.magnification == 20)
        # 26 .tif + 4 .bmp (incl. the "20x_30.bpm.bmp" double-extension file) + 11 .jpg = 41.
        assert len(level_20x.images) == 41
        assert any(img.relative_path.endswith("20x_30.bpm.bmp") for img in level_20x.images)
        assert any(img.relative_path.endswith("20x_30.jpg") for img in level_20x.images)

    def test_honeybee_has_no_40x_level(self, samples):
        honeybee = samples["Honeybee worker leg - composite"]
        assert all(lvl.magnification != 40 for lvl in honeybee.levels)

    def test_hydrilla_counts(self, samples):
        hydrilla = samples["Hydrilla Verticillata Leaf"]
        by_mag = {lvl.magnification: lvl for lvl in hydrilla.levels}
        assert len(by_mag[5].images) == 1
        assert len(by_mag[10].images) == 6
        assert len(by_mag[20].images) == 22
        assert hydrilla.excluded == ()

    def test_zone_identifier_sidecar_files_are_never_counted(self, samples):
        for sample in samples.values():
            for level in sample.levels:
                assert all("Zone.Identifier" not in img.relative_path for img in level.images)
            assert all("Zone.Identifier" not in e.relative_path for e in sample.excluded)

    def test_discovered_images_and_excluded_images_are_the_declared_types(self, samples):
        honeybee = samples["Honeybee worker leg - composite"]
        for level in honeybee.levels:
            for img in level.images:
                assert isinstance(img, DiscoveredImage)
        for e in honeybee.excluded:
            assert isinstance(e, ExcludedImage)
        assert isinstance(honeybee, Sample)

    def test_relative_paths_are_relative_to_the_discovery_root_not_absolute(self, samples):
        honeybee = samples["Honeybee worker leg - composite"]
        for level in honeybee.levels:
            for img in level.images:
                assert not Path(img.relative_path).is_absolute()


class TestDiscoverSamplesSyntheticStructures:
    """Structures no real fixture happens to exercise, built with tmp_path
    so they run everywhere (no dependency on the real fixture directory)."""

    def test_source_kind_is_mixed_when_both_root_file_and_folder_exist(self, tmp_path):
        sample_dir = tmp_path / "SampleX"
        sample_dir.mkdir()
        (sample_dir / "10x.bmp").write_bytes(b"fake")
        folder = sample_dir / "10x images"
        folder.mkdir()
        (folder / "10x_1.bmp").write_bytes(b"fake")

        samples = discover_samples(tmp_path)
        sample = next(s for s in samples if s.name == "SampleX")
        level_10x = next(lvl for lvl in sample.levels if lvl.magnification == 10)
        assert level_10x.source_kind == "mixed"
        assert len(level_10x.images) == 2

    def test_magnification_level_composed_only_of_excluded_images_still_appears(self, tmp_path):
        sample_dir = tmp_path / "SampleY"
        sample_dir.mkdir()
        folder = sample_dir / "40x"
        folder.mkdir()
        (folder / "40x_!1.bmp").write_bytes(b"fake")

        samples = discover_samples(tmp_path)
        sample = next(s for s in samples if s.name == "SampleY")
        level_40x = next((lvl for lvl in sample.levels if lvl.magnification == 40), None)
        assert level_40x is not None, "a level with only excluded images must not vanish from Sample.levels"
        assert level_40x.images == ()
        assert len(sample.excluded) == 1
        assert sample.excluded[0].magnification == 40

    def test_file_with_no_recognizable_magnification_token_is_silently_omitted(self, tmp_path):
        sample_dir = tmp_path / "SampleZ"
        sample_dir.mkdir()
        (sample_dir / "notes.tif").write_bytes(b"fake")

        samples = discover_samples(tmp_path)
        # A directory with no recognized magnification level at all, and no
        # excluded images, is not a "sample" — current design intent.
        assert not any(s.name == "SampleZ" for s in samples)


class TestDiscoverSingleSample:
    """Unit S: the review app lets the user pick ONE folder as an object, at any depth under the data root."""

    def _make(self, root, rel, files=("5x.bmp", "10x images/10x_1.bmp")):
        base = root / rel
        for f in files:
            p = base / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"")
        return base

    def test_matches_discover_samples_for_a_direct_child(self, tmp_path):
        from magniprep.discovery import discover_sample, discover_samples

        self._make(tmp_path, "Honeybee")
        assert discover_sample(tmp_path, tmp_path / "Honeybee") == discover_samples(tmp_path)[0]

    def test_a_nested_folder_is_named_by_its_path_under_the_root(self, tmp_path):
        from magniprep.discovery import discover_sample

        self._make(tmp_path, "projects/Honeybee")
        sample = discover_sample(tmp_path, tmp_path / "projects" / "Honeybee")
        assert sample.name == "projects/Honeybee"
        assert sample.levels[0].images[0].relative_path == "projects/Honeybee/5x.bmp"

    def test_returns_none_for_a_folder_with_no_recognised_levels(self, tmp_path):
        from magniprep.discovery import discover_sample

        (tmp_path / "Empty").mkdir()
        (tmp_path / "Empty" / "notes.txt").write_text("x")
        assert discover_sample(tmp_path, tmp_path / "Empty") is None

    def test_the_root_itself_is_not_a_sample(self, tmp_path):
        from magniprep.discovery import discover_sample

        self._make(tmp_path, ".")
        with pytest.raises(ValueError):
            discover_sample(tmp_path, tmp_path)

    def test_find_sample_looks_a_sample_up_by_name(self, tmp_path):
        from magniprep.discovery import find_sample

        self._make(tmp_path, "a/b")
        assert find_sample(tmp_path, "a/b").name == "a/b"
        assert find_sample(tmp_path, "missing") is None
