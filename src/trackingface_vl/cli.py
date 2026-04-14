import json
from pathlib import Path

import typer

from trackingface_vl.config import AppConfig
from trackingface_vl.doctor import build_doctor_payload, build_doctor_report
from trackingface_vl.evaluation import build_eval_report, build_run_diff
from trackingface_vl.incident_recovery import (
    write_incident_report,
    write_recovery_queue,
    write_reopen_recovery_state,
)
from trackingface_vl.network_recovery import restore_from_network_map, write_network_recovery_map
from trackingface_vl.pipeline import analyze_eagle_items, apply_manifest
from trackingface_vl.recovery_sources import restore_from_recovery_map, write_recovery_map, write_source_index
from trackingface_vl.recovery_cases import write_recovery_cases
from trackingface_vl.replay import replay_manifest
from trackingface_vl.review_queue import write_review_queue
from trackingface_vl.tree_processor import process_tree

app = typer.Typer(no_args_is_help=True)


def _load_config(config_path: str | None) -> AppConfig:
    if config_path:
        return AppConfig.from_path(Path(config_path))
    return AppConfig()


@app.callback()
def app_callback() -> None:
    """TrackingFace-VL command group."""


@app.command("doctor")
def doctor_command(
    json_output: bool = typer.Option(False, "--json"),
    config_path: str | None = typer.Option(None, "--config-path"),
) -> None:
    config = _load_config(config_path)
    if json_output:
        typer.echo(json.dumps(build_doctor_payload(config), ensure_ascii=False, indent=2))
        return
    for line in build_doctor_report(config):
        typer.echo(line)


@app.command("analyze")
def analyze_command(
    config_path: str | None = typer.Option(None, "--config-path"),
    output_root: str = typer.Option("runtime/latest", "--output-root"),
    folder_id: str | None = typer.Option(None, "--folder-id"),
    limit: int | None = typer.Option(None, "--limit"),
    vlm_backend: str | None = typer.Option(None, "--vlm-backend"),
    ollama_model: str | None = typer.Option(None, "--ollama-model"),
    transformers_model: str | None = typer.Option(None, "--transformers-model"),
    transformers_endpoint: str | None = typer.Option(None, "--transformers-endpoint"),
) -> None:
    config = _load_config(config_path)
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


@app.command("review-queue")
def review_queue_from_manifest_command(
    manifest_path: str = typer.Option(..., "--manifest-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
) -> None:
    resolved_manifest_path = Path(manifest_path)
    resolved_output = Path(output_path) if output_path else resolved_manifest_path.with_name("review-queue.json")
    payload = write_review_queue(
        manifest_path=resolved_manifest_path,
        output_path=resolved_output,
    )
    typer.echo(
        "Review queue written "
        f"cases={payload.get('summary', {}).get('total_cases', 0)} "
        f"path={resolved_output}"
    )


@app.command("eval")
def eval_command(
    manifest_path: str = typer.Option(..., "--manifest-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
) -> None:
    resolved_manifest_path = Path(manifest_path)
    resolved_output = Path(output_path) if output_path else resolved_manifest_path.with_name("eval-report.json")
    manifest = json.loads(resolved_manifest_path.read_text(encoding="utf-8"))
    payload = build_eval_report(manifest=manifest)
    resolved_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(
        "Eval report written "
        f"total={payload.get('summary', {}).get('total_items', 0)} "
        f"path={resolved_output}"
    )


@app.command("compare-runs")
def compare_runs_command(
    baseline_path: str = typer.Option(..., "--baseline-path"),
    candidate_path: str = typer.Option(..., "--candidate-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
) -> None:
    resolved_baseline_path = Path(baseline_path)
    resolved_candidate_path = Path(candidate_path)
    resolved_output = Path(output_path) if output_path else resolved_candidate_path.with_name("run-diff.json")
    baseline = json.loads(resolved_baseline_path.read_text(encoding="utf-8"))
    candidate = json.loads(resolved_candidate_path.read_text(encoding="utf-8"))
    payload = build_run_diff(baseline=baseline, candidate=candidate)
    resolved_output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    typer.echo(
        "Run diff written "
        f"added={len(payload.get('summary', {}).get('added_item_ids', []))} "
        f"removed={len(payload.get('summary', {}).get('removed_item_ids', []))} "
        f"path={resolved_output}"
    )


@app.command("apply")
def apply_command(
    config_path: str | None = typer.Option(None, "--config-path"),
    manifest_path: str = typer.Option(..., "--manifest-path"),
    crop_assets: bool = typer.Option(False, "--crop-assets"),
    allow_warnings: bool = typer.Option(False, "--allow-warnings"),
) -> None:
    config = _load_config(config_path)
    try:
        summary = apply_manifest(
            config=config,
            manifest_path=Path(manifest_path),
            crop_assets=crop_assets,
            allow_warnings=allow_warnings,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(f"Applied manifest with total={summary.get('total', 0)}")


@app.command("replay-manifest")
def replay_manifest_command(
    manifest_path: str = typer.Option(..., "--manifest-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
) -> None:
    resolved_manifest_path = Path(manifest_path)
    resolved_output = Path(output_path) if output_path else resolved_manifest_path.with_name(f"replayed-{resolved_manifest_path.name}")
    payload = replay_manifest(
        manifest_path=resolved_manifest_path,
        output_path=resolved_output,
    )
    typer.echo(
        "Replayed manifest written "
        f"total={payload.get('summary', {}).get('total', 0)} "
        f"path={resolved_output}"
    )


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


@app.command("reopen-recovery")
def reopen_recovery_command(
    state_path: str = typer.Option(..., "--state-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
    folder_ids: list[str] = typer.Option([], "--folder-id"),
    all_affected: bool = typer.Option(False, "--all-affected"),
) -> None:
    if not folder_ids and not all_affected:
        typer.echo("Pass --folder-id or --all-affected to reopen recovery state")
        raise typer.Exit(code=1)
    resolved_state_path = Path(state_path)
    resolved_output = Path(output_path) if output_path else resolved_state_path.with_name("reopen-recovery.json")
    try:
        payload = write_reopen_recovery_state(
            state_path=resolved_state_path,
            output_path=resolved_output,
            folder_ids=folder_ids,
            all_affected=all_affected,
        )
    except ValueError as exc:
        typer.echo(str(exc))
        raise typer.Exit(code=1)
    typer.echo(
        "Recovery reopen written "
        f"reopened={payload.get('summary', {}).get('reopened_folders', 0)} "
        f"skipped={payload.get('summary', {}).get('skipped_folders', 0)} "
        f"path={resolved_output}"
    )


@app.command("source-index")
def source_index_command(
    source_roots: list[str] = typer.Option(..., "--source-root"),
    output_path: str = typer.Option(..., "--output-path"),
) -> None:
    payload = write_source_index(
        source_roots=[Path(root) for root in source_roots],
        output_path=Path(output_path),
    )
    typer.echo(
        "Source index written "
        f"entries={payload.get('entry_count', 0)} "
        f"path={output_path}"
    )


@app.command("recovery-map")
def recovery_map_command(
    incident_report_path: str = typer.Option(..., "--incident-report-path"),
    source_roots: list[str] = typer.Option([], "--source-root"),
    source_index_path: str | None = typer.Option(None, "--source-index-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
) -> None:
    resolved_output = Path(output_path) if output_path else Path(incident_report_path).with_name("recovery-map.json")
    payload = write_recovery_map(
        incident_report_path=Path(incident_report_path),
        output_path=resolved_output,
        source_roots=[Path(root) for root in source_roots],
        source_index_path=Path(source_index_path) if source_index_path else None,
    )
    typer.echo(
        "Recovery map written "
        f"unique={payload.get('summary', {}).get('unique_matches', 0)} "
        f"ambiguous={payload.get('summary', {}).get('ambiguous_matches', 0)} "
        f"missing={payload.get('summary', {}).get('missing_matches', 0)} "
        f"path={resolved_output}"
    )


@app.command("restore-assets")
def restore_assets_command(
    recovery_map_path: str = typer.Option(..., "--recovery-map-path"),
    backup_root: str | None = typer.Option(None, "--backup-root"),
    limit: int | None = typer.Option(None, "--limit"),
    execute: bool = typer.Option(False, "--execute"),
) -> None:
    result = restore_from_recovery_map(
        recovery_map_path=Path(recovery_map_path),
        backup_root=Path(backup_root) if backup_root else None,
        limit=limit,
        execute=execute,
    )
    typer.echo(
        "Restore plan "
        f"planned={result.get('planned', 0)} "
        f"restored={result.get('restored', 0)} "
        f"skipped={result.get('skipped', 0)} "
        f"execute={result.get('execute', False)}"
    )


@app.command("recovery-cases")
def recovery_cases_command(
    recovery_map_path: str | None = typer.Option(None, "--recovery-map-path"),
    network_recovery_map_path: str | None = typer.Option(None, "--network-recovery-map-path"),
    output_path: str = typer.Option(..., "--output-path"),
) -> None:
    payload = write_recovery_cases(
        output_path=Path(output_path),
        recovery_map_path=Path(recovery_map_path) if recovery_map_path else None,
        network_recovery_map_path=Path(network_recovery_map_path) if network_recovery_map_path else None,
    )
    typer.echo(
        "Recovery cases written "
        f"cases={payload.get('summary', {}).get('total_cases', 0)} "
        f"path={output_path}"
    )


@app.command("network-recovery-map")
def network_recovery_map_command(
    manual_review_path: str | None = typer.Option(None, "--manual-review-path"),
    recovery_cases_path: str | None = typer.Option(None, "--recovery-cases-path"),
    output_path: str | None = typer.Option(None, "--output-path"),
) -> None:
    input_path = recovery_cases_path or manual_review_path
    if not input_path:
        typer.echo("Either --manual-review-path or --recovery-cases-path is required")
        raise typer.Exit(code=1)
    resolved_output = Path(output_path) if output_path else Path(input_path).with_name("network-recovery-map.json")
    payload = write_network_recovery_map(
        queue_path=Path(input_path),
        output_path=resolved_output,
    )
    typer.echo(
        "Network recovery map written "
        f"with_url={payload.get('summary', {}).get('with_url', 0)} "
        f"resolved={payload.get('summary', {}).get('resolved', 0)} "
        f"unresolved={payload.get('summary', {}).get('unresolved', 0)} "
        f"without_url={payload.get('summary', {}).get('without_url', 0)} "
        f"path={resolved_output}"
    )


@app.command("restore-network-assets")
def restore_network_assets_command(
    network_recovery_map_path: str = typer.Option(..., "--network-recovery-map-path"),
    backup_root: str | None = typer.Option(None, "--backup-root"),
    limit: int | None = typer.Option(None, "--limit"),
    execute: bool = typer.Option(False, "--execute"),
) -> None:
    result = restore_from_network_map(
        network_recovery_map_path=Path(network_recovery_map_path),
        backup_root=Path(backup_root) if backup_root else None,
        limit=limit,
        execute=execute,
    )
    typer.echo(
        "Network restore plan "
        f"planned={result.get('planned', 0)} "
        f"restored={result.get('restored', 0)} "
        f"skipped={result.get('skipped', 0)} "
        f"execute={result.get('execute', False)}"
    )


@app.command("process-tree")
def process_tree_command(
    config_path: str | None = typer.Option(None, "--config-path"),
    root_folder_id: str = typer.Option(..., "--root-folder-id"),
    output_root: str = typer.Option("runtime/tree-run", "--output-root"),
    folder_ids: list[str] | None = typer.Option(None, "--folder-id"),
    limit_folders: int | None = typer.Option(None, "--limit-folders"),
    crop_assets: bool = typer.Option(False, "--crop-assets"),
    allow_warnings: bool = typer.Option(False, "--allow-warnings"),
    cooldown_seconds: float = typer.Option(0.0, "--cooldown-seconds"),
    release_resources: bool = typer.Option(True, "--release-resources/--no-release-resources"),
) -> None:
    config = _load_config(config_path)
    summary = process_tree(
        config=config,
        root_folder_id=root_folder_id,
        output_root=Path(output_root),
        folder_ids=folder_ids,
        limit_folders=limit_folders,
        crop_assets=crop_assets,
        allow_warnings=allow_warnings,
        cooldown_seconds=cooldown_seconds,
        release_resources=release_resources,
    )
    typer.echo(
        "Processed tree "
        f"total={summary.get('total', 0)} "
        f"completed={summary.get('completed', 0)} "
        f"failed={summary.get('failed', 0)} "
        f"items={summary.get('processed_items', 0)} "
        f"cache_hits={summary.get('cache_hits', 0)} "
        f"cache_misses={summary.get('cache_misses', 0)}"
    )
