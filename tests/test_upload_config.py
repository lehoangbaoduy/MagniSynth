"""Tests for UploadConfig (upload_features_PRD UP-NFR7: every limit in one typed config)."""
import dataclasses

import pytest

from magniprep.upload_config import UploadConfig


class TestDefaults:
    def test_defaults_match_the_prd(self):
        config = UploadConfig()
        assert config.max_upload_bytes == 64 * 1024 * 1024
        assert config.max_upload_pixels == 50_000_000
        assert config.storage_reserve_bytes == 1024 ** 3
        assert config.max_concurrent_decodes == 2
        assert config.decode_wait_seconds == 20.0
        assert config.trash_retention_days == 30
        assert config.thumbnail_long_side == 320
        assert config.thumbnail_jpeg_quality == 85
        assert config.incoming_max_age_seconds == 3600
        assert config.overview_magnifications == (5, 10, 20)
        assert config.max_object_name_length == 80
        assert config.max_file_name_length == 120

    def test_is_immutable(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            UploadConfig().max_upload_bytes = 1  # type: ignore[misc]


class TestValidation:
    @pytest.mark.parametrize("field", [
        "max_upload_bytes", "max_upload_pixels", "max_concurrent_decodes", "trash_retention_days",
        "thumbnail_long_side", "incoming_max_age_seconds", "max_object_name_length", "max_file_name_length",
    ])
    def test_rejects_non_positive_limits(self, field):
        with pytest.raises(ValueError, match=field):
            UploadConfig(**{field: 0})

    def test_rejects_negative_reserve_but_allows_zero(self):
        assert UploadConfig(storage_reserve_bytes=0).storage_reserve_bytes == 0
        with pytest.raises(ValueError, match="storage_reserve_bytes"):
            UploadConfig(storage_reserve_bytes=-1)

    def test_rejects_non_positive_decode_wait(self):
        with pytest.raises(ValueError, match="decode_wait_seconds"):
            UploadConfig(decode_wait_seconds=0)

    @pytest.mark.parametrize("quality", [0, 101])
    def test_rejects_jpeg_quality_out_of_range(self, quality):
        with pytest.raises(ValueError, match="thumbnail_jpeg_quality"):
            UploadConfig(thumbnail_jpeg_quality=quality)

    def test_forty_x_can_never_be_an_overview_level(self):
        # Stakeholder decision (PRD §13.1 #14): a 40x overview leaves no higher level to pair with.
        with pytest.raises(ValueError, match="overview"):
            UploadConfig(overview_magnifications=(5, 40))

    def test_overview_levels_must_be_supported_magnifications(self):
        with pytest.raises(ValueError, match="overview"):
            UploadConfig(overview_magnifications=(7,))

    def test_overview_levels_must_not_be_empty(self):
        with pytest.raises(ValueError, match="overview"):
            UploadConfig(overview_magnifications=())


class TestThumbnailRetention:
    def test_default_and_validation(self):
        assert UploadConfig().thumbnail_retention_days == 30
        with pytest.raises(ValueError, match="thumbnail_retention_days"):
            UploadConfig(thumbnail_retention_days=0)


class TestPhase3Limits:
    def test_defaults(self):
        config = UploadConfig()
        assert config.upload_read_timeout_seconds == 30.0
        assert config.audit_log_max_bytes == 50 * 1024 * 1024
        assert config.maintenance_interval_seconds == 3600

    @pytest.mark.parametrize("field", ["upload_read_timeout_seconds", "audit_log_max_bytes", "maintenance_interval_seconds"])
    def test_must_be_positive(self, field):
        with pytest.raises(ValueError, match=field):
            UploadConfig(**{field: 0})


class TestReviewFindingsUP3Limits:
    def test_defaults(self):
        config = UploadConfig()
        assert config.upload_min_rate_bytes_per_second == 16 * 1024
        assert config.max_concurrent_uploads == 4
        assert config.max_changes_per_hour == 300
        assert config.max_upload_bytes_per_hour == 2 * 1024 ** 3
        assert config.trash_max_bytes == 2 * 1024 ** 3
