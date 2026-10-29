"""Tests for magniprep.cli (spec MAGNI-DOM-005, FR11).

FR11: unattended, headless batch entrypoint. NFR5: every run produces a
human-readable summary in addition to the manifest.
"""
import json
from pathlib import Path

import cv2
import numpy as np
from click.testing import CliRunner

from magniprep.cli import main
from magniprep.synthetic_ground_truth import make_synthetic_pair


def _make_synthetic_input_root(tmp_path):
    input_root = tmp_path / "input"
    sample_dir = input_root / "Synth Sample"
    sample_dir.mkdir(parents=True)

    rng = np.random.default_rng(9)
    five_x = np.random.default_rng(1).integers(0, 255, size=(480, 640), dtype=np.uint8)
    pair_10 = make_synthetic_pair(five_x, scale=0.5, rng=rng, crop_xy=(80, 60))
    ten_x = pair_10.high_img

    cv2.imwrite(str(sample_dir / "5x.tif"), five_x)
    (sample_dir / "10x").mkdir()
    cv2.imwrite(str(sample_dir / "10x" / "10x-1.tif"), ten_x)
    return input_root


class TestCliMain:
    def test_completes_successfully_and_writes_expected_output(self, tmp_path):
        input_root = _make_synthetic_input_root(tmp_path)
        output_root = tmp_path / "output"

        runner = CliRunner()
        result = runner.invoke(main, [str(input_root), str(output_root)])

        assert result.exit_code == 0, result.output
        assert (output_root / "Synth Sample" / "5x_to_10x" / "manifest.json").is_file()
        assert (output_root / "Synth Sample" / "5x_to_10x" / "manifest_summary.csv").is_file()

    def test_prints_a_human_readable_summary(self, tmp_path):
        # NFR5 names specific content, not just the word "summary": status
        # breakdown and confidence range. Matching only header words like
        # "total"/"sample" would pass even if that content never printed.
        input_root = _make_synthetic_input_root(tmp_path)
        output_root = tmp_path / "output"

        runner = CliRunner()
        result = runner.invoke(main, [str(input_root), str(output_root)])

        assert result.exit_code == 0, result.output
        assert "Status breakdown" in result.output
        assert "skipped_low_confidence" in result.output
        assert "Confidence range" in result.output

    def test_defaults_to_manual_review_but_still_writes_a_real_crop_for_comparison(self, tmp_path):
        # Consistent with PipelineConfig's documented default: nothing is
        # silently AUTO-ACCEPTED without an explicit opt-in -- that's a
        # status="matched" question, not a crop-file-existence question.
        # A real crop file is written regardless (so a human can compare
        # the algorithm's output against the real high-mag capture without
        # needing --auto-accept first).
        input_root = _make_synthetic_input_root(tmp_path)
        output_root = tmp_path / "output"

        runner = CliRunner()
        result = runner.invoke(main, [str(input_root), str(output_root)])

        assert result.exit_code == 0, result.output

        manifest = json.loads((output_root / "Synth Sample" / "5x_to_10x" / "manifest.json").read_text())
        assert len(manifest) == 1
        assert manifest[0]["status"] == "skipped_low_confidence"
        assert manifest[0]["reason"] is not None
        assert manifest[0]["output_crop_path"] is not None
        assert Path(manifest[0]["output_crop_path"]).is_file()

    def test_auto_accept_flag_allows_matching_above_threshold(self, tmp_path):
        input_root = _make_synthetic_input_root(tmp_path)
        output_root = tmp_path / "output"

        runner = CliRunner()
        result = runner.invoke(
            main, [str(input_root), str(output_root), "--auto-accept", "--confidence-threshold", "0.5"]
        )
        assert result.exit_code == 0, result.output
        crops_dir = output_root / "Synth Sample" / "5x_to_10x" / "crops"
        assert crops_dir.is_dir()
        assert list(crops_dir.iterdir())

    def test_confidence_threshold_option_is_actually_plumbed_through(self, tmp_path):
        # Mirror of the auto-accept test above at an unreachably high
        # threshold: proves --confidence-threshold is actually read by
        # determine_status, not just accepted and ignored (a threshold
        # this high would never plausibly be exceeded by a real match).
        input_root = _make_synthetic_input_root(tmp_path)
        output_root = tmp_path / "output"

        runner = CliRunner()
        result = runner.invoke(
            main, [str(input_root), str(output_root), "--auto-accept", "--confidence-threshold", "99"]
        )
        assert result.exit_code == 0, result.output
        manifest = json.loads((output_root / "Synth Sample" / "5x_to_10x" / "manifest.json").read_text())
        assert manifest[0]["status"] == "skipped_low_confidence"
        assert manifest[0]["confidence_threshold_used"] == 99

    def test_nonexistent_input_root_fails_loudly_not_silently(self, tmp_path):
        runner = CliRunner()
        result = runner.invoke(main, [str(tmp_path / "does_not_exist"), str(tmp_path / "output")])
        assert result.exit_code != 0

    def test_a_pair_level_error_status_produces_a_nonzero_exit_code(self, tmp_path):
        # code-reviewer L4: a run where every sample loads fine but a pair
        # resolves to status="error" (e.g. a corrupt image) previously
        # exited 0 -- a weak signal for an unattended/cron-driven batch
        # tool (FR11). Only sample-level catastrophic failures affected
        # the exit code before this fix; genuine pair-level errors didn't.
        input_root = tmp_path / "input"
        sample_dir = input_root / "Synth Sample"
        sample_dir.mkdir(parents=True)
        five_x = np.random.default_rng(1).integers(0, 255, size=(480, 640), dtype=np.uint8)
        cv2.imwrite(str(sample_dir / "5x.tif"), five_x)
        (sample_dir / "10x").mkdir()
        (sample_dir / "10x" / "10x-1.tif").write_bytes(b"not a real image")

        runner = CliRunner()
        result = runner.invoke(main, [str(input_root), str(tmp_path / "output")])
        assert result.exit_code != 0


class TestSampleSelection:
    """upload_features_PRD UP-FR33: --sample limits the run; --incremental appends only."""

    def _two_samples(self, tmp_path):
        input_root = _make_synthetic_input_root(tmp_path)
        other = input_root / "Other"
        (other / "10x").mkdir(parents=True)
        for rel in ("5x.tif", "10x/10x-1.tif"):
            (other / rel).write_bytes((input_root / "Synth Sample" / rel).read_bytes())
        return input_root

    def test_sample_runs_only_the_named_objects(self, tmp_path):
        input_root = self._two_samples(tmp_path)
        output_root = tmp_path / "output"
        result = CliRunner().invoke(main, [str(input_root), str(output_root), "--sample", "Other"])
        assert result.exit_code == 0, result.output
        assert (output_root / "Other" / "5x_to_10x" / "manifest.json").is_file()
        assert not (output_root / "Synth Sample").exists()

    def test_an_unknown_sample_is_a_usage_error(self, tmp_path):
        input_root = self._two_samples(tmp_path)
        result = CliRunner().invoke(main, [str(input_root), str(tmp_path / "output"), "--sample", "Nope"])
        assert result.exit_code == 2 and "Nope" in result.output

    def test_incremental_requires_sample(self, tmp_path):
        input_root = self._two_samples(tmp_path)
        result = CliRunner().invoke(main, [str(input_root), str(tmp_path / "output"), "--incremental"])
        assert result.exit_code == 2 and "--sample" in result.output

    def test_incremental_appends_new_images_and_keeps_existing_records(self, tmp_path):
        input_root = _make_synthetic_input_root(tmp_path)
        output_root = tmp_path / "output"
        assert CliRunner().invoke(main, [str(input_root), str(output_root)]).exit_code == 0
        manifest = output_root / "Synth Sample" / "5x_to_10x" / "manifest.json"
        first = json.loads(manifest.read_text())[0]
        sample_dir = input_root / "Synth Sample"
        (sample_dir / "10x" / "10x-2.tif").write_bytes((sample_dir / "10x" / "10x-1.tif").read_bytes())
        result = CliRunner().invoke(
            main, [str(input_root), str(output_root), "--sample", "Synth Sample", "--incremental"]
        )
        assert result.exit_code == 0, result.output
        records = json.loads(manifest.read_text())
        assert [r["high_image"] for r in records] == ["Synth Sample/10x/10x-1.tif", "Synth Sample/10x/10x-2.tif"]
        assert records[0]["crop_box"] == first["crop_box"] and records[0]["run_id"] == first["run_id"]

    def test_incremental_with_nothing_new_says_so_and_succeeds(self, tmp_path):
        input_root = _make_synthetic_input_root(tmp_path)
        output_root = tmp_path / "output"
        assert CliRunner().invoke(main, [str(input_root), str(output_root)]).exit_code == 0
        result = CliRunner().invoke(
            main, [str(input_root), str(output_root), "--sample", "Synth Sample", "--incremental"]
        )
        assert result.exit_code == 0, result.output
        assert "no new images" in result.output

    def test_incremental_on_an_unanalysed_object_fails(self, tmp_path):
        input_root = _make_synthetic_input_root(tmp_path)
        result = CliRunner().invoke(
            main, [str(input_root), str(tmp_path / "output"), "--sample", "Synth Sample", "--incremental"]
        )
        assert result.exit_code == 1 and "no results" in result.output

    def test_a_run_id_that_is_not_a_plain_name_is_refused(self, tmp_path):
        input_root = _make_synthetic_input_root(tmp_path)
        result = CliRunner().invoke(main, [str(input_root), str(tmp_path / "output"), "--run-id", "../x"])
        assert result.exit_code == 2 and not (tmp_path / "x.jsonl").exists()

    def test_one_failing_incremental_object_does_not_stop_the_others(self, tmp_path, monkeypatch):
        import magniprep.cli as cli
        input_root = self._two_samples(tmp_path)
        calls = []

        def flaky(sample, **kwargs):
            calls.append(sample.name)
            if sample.name == "Other":
                raise OSError("disk trouble")
            return []

        monkeypatch.setattr(cli, "run_sample_incremental", flaky)
        result = CliRunner().invoke(main, [
            str(input_root), str(tmp_path / "output"), "--incremental", "--sample", "Other", "--sample", "Synth Sample",
        ])
        assert calls == ["Other", "Synth Sample"] and result.exit_code == 1
        assert "Other: OSError" in result.output
