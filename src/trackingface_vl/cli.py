from pathlib import Path

import typer

from trackingface_vl.config import AppConfig
from trackingface_vl.doctor import build_doctor_report
from trackingface_vl.incident_recovery import write_incident_report, write_recovery_queue
from trackingface_vl.pipeline import analyze_eagle_items, apply_manifest
from trackingface_vl.tree_processor import process_tree

app = typer.Typer(no_args_is_help=True)


@app.callback()
def app_callback() -> None:
    """TrackingFace-VL command group."""


@app.command("doctor")
def doctor_command() -> None:
    config = AppConfig()
    for line in build_doctor_report(config):
        typer.echo(line)


@app.command("analyze")
def analyze_command(
    output_root: str = typer.Option("runtime/latest", "--output-root"),
    folder_id: str | None = typer.Option(None, "--folder-id"),
    limit: int | None = typer.Option(None, "--limit"),
    vlm_backend: str | None = typer.Option(None, "--vlm-backend"),
    ollama_model: str | None = typer.Option(None, "--ollama-model"),
    transformers_model: str | None = typer.Option(None, "--transformers-model"),
    transformers_endpoint: str | None = typer.Option(None, "--transformers-endpoint"),
) -> None:
    config = AppConfig()
    if vlm_backend:
        config.vlm_backend = vlm_backend
    if ollama_model:
        config.ollama_model = ollama_model
    if transformers_model:
        config.transformers_model = transformers_model
    if transformers_endpoint:
        config.transformers_endpoint = transformers_endpoint
    manifest_path = analyze_eagle_items(
        config=config,
        output_root=Path(output_root),
        root_folder_id=folder_id,
        limit=limit,
    )
    typer.echo(f"Manifest written to {manifest_path}")


@app.command("apply")
def apply_command(
    manifest_path: str = typer.Option(..., "--manifest-path"),
    crop_assets: bool = typer.Option(False, "--crop-assets"),
) -> None:
    config = AppConfig()
    summary = apply_manifest(config=config, manifest_path=Path(manifest_path), crop_assets=crop_assets)
    typer.echo(f"Applied manifest with total={summary.get('total', 0)}")


@app.command("incident-report")
def incident_report_command(
    run_root: str = typer.Option(..., "--run-root"),
    state_path: str | None = typer.Option(None, "--state-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
) -> None:
    resolved_run_root = Path(run_root)
    resolved_output = Path(output_path) if output_path else resolved_run_root / "incident-report.json"
    report = write_incident_report(
        run_root=resolved_run_root,
        state_path=Path(state_path) if state_path else None,
        output_path=resolved_output,
    )
    typer.echo(
        "Incident report written "
        f"affected_folders={report.get('summary', {}).get('affected_folders', 0)} "
        f"affected_items={report.get('summary', {}).get('affected_items', 0)} "
        f"path={resolved_output}"
    )


@app.command("recovery-queue")
def recovery_queue_command(
    incident_report_path: str = typer.Option(..., "--incident-report-path"),
    state_path: str = typer.Option(..., "--state-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
    rewrite_state: bool = typer.Option(False, "--rewrite-state"),
) -> None:
    resolved_incident_report = Path(incident_report_path)
    resolved_output = Path(output_path) if output_path else resolved_incident_report.with_name("recovery-queue.json")
    queue = write_recovery_queue(
        incident_report_path=resolved_incident_report,
        state_path=Path(state_path),
        output_path=resolved_output,
        rewrite_state=rewrite_state,
    )
    typer.echo(
        "Recovery queue written "
        f"affected_folders={queue.get('summary', {}).get('affected_completed_folders', 0)} "
        f"affected_items={queue.get('summary', {}).get('affected_items', 0)} "
        f"path={resolved_output}"
    )


@app.command("process-tree")
def process_tree_command(
    root_folder_id: str = typer.Option(..., "--root-folder-id"),
    output_root: str = typer.Option("runtime/tree-run", "--output-root"),
    folder_ids: list[str] | None = typer.Option(None, "--folder-id"),
    limit_folders: int | None = typer.Option(None, "--limit-folders"),
    crop_assets: bool = typer.Option(False, "--crop-assets"),
    cooldown_seconds: float = typer.Option(0.0, "--cooldown-seconds"),
    release_resources: bool = typer.Option(True, "--release-resources/--no-release-resources"),
) -> None:
    config = AppConfig()
    summary = process_tree(
        config=config,
        root_folder_id=root_folder_id,
        output_root=Path(output_root),
        folder_ids=folder_ids,
        limit_folders=limit_folders,
        crop_assets=crop_assets,
        cooldown_seconds=cooldown_seconds,
        release_resources=release_resources,
    )
    typer.echo(
        "Processed tree "
        f"total={summary.get('total', 0)} "
        f"completed={summary.get('completed', 0)} "
        f"failed={summary.get('failed', 0)}"
    )
