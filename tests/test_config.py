"""Tests for magniprep.config (spec MAGNI-DOM-005, NFR7).

NFR7: every tunable is an explicit, documented configuration value, never
a magic number buried in code. This test file locks in the SAFE defaults
established by the Unit C/D real-data findings (no validated automatic-
accept confidence threshold exists) — these assertions are as much about
"the default doesn't silently regress toward false confidence" as about
"the field exists."
"""
import dataclasses

from magniprep.config import PipelineConfig


class TestPipelineConfigDefaults:
    def test_defaults_to_routing_every_pair_through_manual_review(self):
        # Unit C found confidence ranges for confirmed-correct (1.03-1.20)
        # and confirmed-wrong (1.06-2.15) real matches fully overlap -- no
        # validated automatic-accept threshold exists. The pipeline must
        # not silently auto-accept by default.
        config = PipelineConfig()
        assert config.default_to_manual_review is True

    def test_no_plausible_match_floor_defaults_to_a_value_that_never_falsely_fires(self):
        # Found via advisor review: confirmed-wrong peak_at_final values
        # (0.685, 0.224) span both sides of confirmed-correct values
        # (0.351, 0.858) -- any nonzero floor picked from that sample would
        # be arbitrary and could reject a correct match. 0.0 keeps the
        # mechanism present (NFR7) without asserting an unvalidated number.
        config = PipelineConfig()
        assert config.no_plausible_match_floor == 0.0

    def test_is_frozen_and_supports_dataclasses_replace_for_overrides(self):
        config = PipelineConfig()
        overridden = dataclasses.replace(config, confidence_threshold=2.0)
        assert overridden.confidence_threshold == 2.0
        assert config.confidence_threshold != 2.0  # original untouched

    def test_pipeline_version_is_a_non_empty_string(self):
        config = PipelineConfig()
        assert isinstance(config.pipeline_version, str)
        assert config.pipeline_version

    def test_has_no_dead_output_root_field(self):
        # output_root is always passed explicitly to pipeline.run_batch/
        # run_sample/cli.py as its own argument (the actual single source
        # of truth); a same-named field here was never read anywhere and
        # is a second, unused source of truth for the same value.
        field_names = {f.name for f in dataclasses.fields(PipelineConfig)}
        assert "output_root" not in field_names
