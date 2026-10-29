"""Headless batch CLI entrypoint (spec MAGNI-DOM-005, FR11, NFR5).

FR11: the pipeline must run unattended, start to finish, from a single
command. NFR5: every run prints a human-readable summary in addition to
the machine-readable per-pair manifests (plan Phase 6: "this is what the
stakeholder actually runs").

`--sample NAME` (repeatable) limits a run to those objects, and `--incremental`
(which requires `--sample`) only adds their new images to existing results
instead of rewriting them (upload_features_PRD UP-FR33). Without `--sample`
every object is re-run and its manifests rewritten, manual anchors included.

`--auto-accept` is the opt-IN flag for `PipelineConfig.default_to_manual_review
= False`. It defaults to off (manual review) for the same reason documented
in config.py: no validated automatic-accept confidence threshold exists yet.
"""
import re
import sys
from pathlib import Path

import click

from magniprep.chaining import ChainConfig
from magniprep.config import PipelineConfig
from magniprep.discovery import discover_samples
from magniprep.incremental import run_sample_incremental
from magniprep.manifest import summarize
from magniprep.pipeline import BatchResult, run_batch
from magniprep.registration import RegistrationConfig


_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def _check_run_id(ctx, param, value: str) -> str:
    """The run id becomes part of a file name (debug_log_<run_id>.jsonl)."""
    if not _RUN_ID.fullmatch(value) or ".." in value:
        raise click.BadParameter("use 1-64 letters, digits, '.', '_' or '-', starting with a letter or digit")
    return value


@click.command()
@click.argument("input_root", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("output_root", type=click.Path(file_okay=False, path_type=Path))
@click.option(
    "--auto-accept/--manual-review",
    "auto_accept",
    default=False,
    show_default=True,
    help="Auto-accept pairs at/above --confidence-threshold instead of routing every pair to manual review.",
)
@click.option(
    "--confidence-threshold",
    type=float,
    default=PipelineConfig().confidence_threshold,
    show_default=True,
    help="Used only with --auto-accept. No validated value exists yet (see config.py); pass explicitly.",
)
@click.option(
    "--no-plausible-match-floor",
    type=float,
    default=PipelineConfig().no_plausible_match_floor,
    show_default=True,
)
@click.option(
    "--candidate-confidence-floor",
    type=float,
    default=PipelineConfig().candidate_confidence_floor,
    show_default=True,
)
@click.option(
    "--disagreement-pixel-tolerance",
    type=int,
    default=ChainConfig().disagreement_pixel_tolerance,
    show_default=True,
    help="Max pixel disagreement between chained and direct skip-level registration before it's flagged.",
)
@click.option("--run-id", type=str, default="batch", show_default=True, callback=_check_run_id)
@click.option(
    "--sample", "sample_names", multiple=True,
    help="Analyse only this object (repeatable). Without it, every object is re-run.",
)
@click.option(
    "--incremental", is_flag=True, default=False,
    help="With --sample: analyse only images no manifest refers to yet and append their records.",
)
def main(
    input_root: Path,
    output_root: Path,
    auto_accept: bool,
    confidence_threshold: float,
    no_plausible_match_floor: float,
    candidate_confidence_floor: float,
    disagreement_pixel_tolerance: int,
    run_id: str,
    sample_names: tuple[str, ...],
    incremental: bool,
) -> None:
    """Discover samples under INPUT_ROOT, register and crop every
    magnification pair, and write manifests under OUTPUT_ROOT."""
    config = PipelineConfig(
        confidence_threshold=confidence_threshold,
        default_to_manual_review=not auto_accept,
        no_plausible_match_floor=no_plausible_match_floor,
        candidate_confidence_floor=candidate_confidence_floor,
    )
    chain_config = ChainConfig(disagreement_pixel_tolerance=disagreement_pixel_tolerance)

    if incremental and not sample_names:
        raise click.UsageError("--incremental needs at least one --sample")
    samples = discover_samples(input_root)
    if not samples:
        click.echo(f"No samples found under {input_root}", err=True)
        sys.exit(1)
    if sample_names:
        by_name = {s.name: s for s in samples}
        unknown = [n for n in sample_names if n not in by_name]
        if unknown:
            raise click.BadParameter(f"no object named {', '.join(unknown)} under {input_root}", param_hint="--sample")
        samples = tuple(by_name[n] for n in dict.fromkeys(sample_names))

    if incremental:
        result = _run_incremental(samples, input_root, output_root, config, chain_config, run_id)
    else:
        result = run_batch(
            list(samples),
            input_root=input_root,
            output_root=output_root,
            config=config,
            registration_config=RegistrationConfig(),
            chain_config=chain_config,
            run_id=run_id,
        )

    click.echo(_format_summary(samples, result))

    error_count = result.run_summary.status_counts.get("error", 0)
    if result.failed_samples or error_count:
        sys.exit(1)


def _run_incremental(samples, input_root, output_root, config, chain_config, run_id) -> BatchResult:
    """UP-FR31: an object with nothing new is reported and is not a failure."""
    records, failed = [], []
    for sample in samples:
        try:
            added = run_sample_incremental(
                sample, input_root=input_root, output_root=output_root, config=config,
                registration_config=RegistrationConfig(), chain_config=chain_config, run_id=run_id,
            )
        except ValueError as exc:  # no results yet, or unreadable ones (ManifestUnreadableError)
            click.echo(f"{sample.name}: {exc}")
            failed.append(sample.name)
            continue
        except Exception as exc:  # noqa: BLE001 - like run_batch, one object must not stop the rest
            click.echo(f"{sample.name}: {type(exc).__name__}: {exc}")
            failed.append(sample.name)
            continue
        if not added:
            click.echo(f"{sample.name}: no new images, nothing to do")
        records.extend(added)
    return BatchResult(records=tuple(records), run_summary=summarize(records), failed_samples=tuple(failed))


def _format_summary(samples, result) -> str:
    summary = result.run_summary
    lines = [
        "=== MagniSynth batch run summary ===",
        f"Samples discovered: {len(samples)}",
        f"Samples failed outright: {len(result.failed_samples)}"
        + (f" ({', '.join(result.failed_samples)})" if result.failed_samples else ""),
        f"Total pairs processed: {summary.total_pairs}",
        "Status breakdown:",
    ]
    for status, count in sorted(summary.status_counts.items()):
        lines.append(f"  {status}: {count}")
    if summary.confidence_min is not None:
        lines.append(f"Confidence range: {summary.confidence_min:.3f} - {summary.confidence_max:.3f}")
    if summary.samples_needing_review:
        lines.append(f"Samples needing manual review: {', '.join(summary.samples_needing_review)}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
