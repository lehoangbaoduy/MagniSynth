"""Headless batch CLI entrypoint (spec MAGNI-DOM-005, FR11, NFR5).

FR11: the pipeline must run unattended, start to finish, from a single
command. NFR5: every run prints a human-readable summary in addition to
the machine-readable per-pair manifests (plan Phase 6: "this is what the
stakeholder actually runs").

`--auto-accept` is the opt-IN flag for `PipelineConfig.default_to_manual_review
= False`. It defaults to off (manual review) for the same reason documented
in config.py: no validated automatic-accept confidence threshold exists yet.
"""
import sys
from pathlib import Path

import click

from magniprep.chaining import ChainConfig
from magniprep.config import PipelineConfig
from magniprep.discovery import discover_samples
from magniprep.pipeline import run_batch
from magniprep.registration import RegistrationConfig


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
@click.option("--run-id", type=str, default="batch", show_default=True)
def main(
    input_root: Path,
    output_root: Path,
    auto_accept: bool,
    confidence_threshold: float,
    no_plausible_match_floor: float,
    candidate_confidence_floor: float,
    disagreement_pixel_tolerance: int,
    run_id: str,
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

    samples = discover_samples(input_root)
    if not samples:
        click.echo(f"No samples found under {input_root}", err=True)
        sys.exit(1)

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
