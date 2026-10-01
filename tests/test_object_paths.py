"""Tests for magniprep.object_paths (Unit S follow-up: native "Choose folder"
picker). An object picked from outside the configured data root is named by
its own folder name and remembered in a small JSON registry so a later,
separate process (refresh_layout, reprocess) can still resolve it."""
from pathlib import Path

from magniprep.object_paths import load_registry, register_external_object, resolve_sample


def _touch(root, *rels):
    for rel in rels:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


class TestLoadRegistry:
    def test_a_missing_registry_is_empty(self, tmp_path):
        assert load_registry(tmp_path / "nope.json") == {}

    def test_a_corrupt_registry_is_empty_not_an_error(self, tmp_path):
        p = tmp_path / "reg.json"
        p.write_text("not json at all")
        assert load_registry(p) == {}

    def test_a_valid_registry_round_trips(self, tmp_path):
        p = tmp_path / "reviews" / "external_objects.json"
        register_external_object(p, "Widget", tmp_path / "elsewhere" / "Widget")
        assert load_registry(p) == {"Widget": str((tmp_path / "elsewhere" / "Widget").resolve())}


class TestRegisterExternalObject:
    def test_creates_parent_directories(self, tmp_path):
        p = tmp_path / "a" / "b" / "reg.json"
        register_external_object(p, "X", tmp_path / "X")
        assert p.is_file()

    def test_a_second_registration_overwrites_the_same_name(self, tmp_path):
        p = tmp_path / "reg.json"
        register_external_object(p, "X", tmp_path / "first")
        register_external_object(p, "X", tmp_path / "second")
        assert load_registry(p) == {"X": str((tmp_path / "second").resolve())}

    def test_registering_a_different_name_keeps_the_other_entries(self, tmp_path):
        p = tmp_path / "reg.json"
        register_external_object(p, "X", tmp_path / "x")
        register_external_object(p, "Y", tmp_path / "y")
        assert set(load_registry(p)) == {"X", "Y"}


class TestResolveSample:
    def test_finds_a_sample_under_the_data_root_without_consulting_the_registry(self, tmp_path):
        root = tmp_path / "root"
        _touch(root, "A/5x.bmp", "A/10x/10x_1.bmp")
        sample = resolve_sample(root, "A", tmp_path / "reg.json")
        assert sample is not None and sample.name == "A"

    def test_falls_back_to_the_registry_for_an_external_name(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        external = tmp_path / "elsewhere" / "Widget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        registry_path = tmp_path / "reviews" / "external_objects.json"
        register_external_object(registry_path, "Widget", external)
        sample = resolve_sample(root, "Widget", registry_path)
        assert sample is not None and sample.name == "Widget"
        assert [l.magnification for l in sample.levels] == [5, 10]

    def test_an_unknown_name_is_none(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        assert resolve_sample(root, "Ghost", tmp_path / "reg.json") is None

    def test_a_registered_folder_that_no_longer_exists_is_none(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        registry_path = tmp_path / "reg.json"
        register_external_object(registry_path, "Gone", tmp_path / "was_here")
        assert resolve_sample(root, "Gone", registry_path) is None

    def test_reflects_the_folders_current_contents_not_a_snapshot(self, tmp_path):
        root = tmp_path / "root"
        root.mkdir()
        external = tmp_path / "elsewhere" / "Widget"
        _touch(external, "5x.bmp", "10x/10x_1.bmp")
        registry_path = tmp_path / "reg.json"
        register_external_object(registry_path, "Widget", external)
        _touch(external, "20x/20x_1.bmp")
        sample = resolve_sample(root, "Widget", registry_path)
        assert [l.magnification for l in sample.levels] == [5, 10, 20]


class TestRegistryWritesAreAtomic:
    def test_a_reader_never_sees_a_truncated_file_mid_write(self, tmp_path, monkeypatch):
        """register_external_object must write via a temp file + atomic
        rename, not truncate the real file in place -- otherwise a
        concurrent reader (a different process, or another request) can
        observe a momentarily-empty/corrupt registry."""
        import os

        from magniprep import object_paths

        registry_path = tmp_path / "reviews" / "external_objects.json"
        object_paths.register_external_object(registry_path, "First", tmp_path / "a")

        real_replace = os.replace
        calls = []

        def spy_replace(src, dst):
            calls.append((src, dst))
            return real_replace(src, dst)

        monkeypatch.setattr(object_paths.os, "replace", spy_replace)
        object_paths.register_external_object(registry_path, "Second", tmp_path / "b")
        assert calls, "register_external_object must call os.replace for an atomic swap"
        assert object_paths.load_registry(registry_path) == {
            "First": str((tmp_path / "a").resolve()), "Second": str((tmp_path / "b").resolve()),
        }
