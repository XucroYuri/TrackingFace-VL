# TrackingFace-VL Handoff

## Resume Context

- Repository: `E:\Code\Github\TrackingFace-VL`
- Active worktree: `C:\Users\xuyu_\.config\superpowers\worktrees\TrackingFace-VL\feature\m1-audit-foundation`
- Active branch: `feature/m1-audit-foundation`
- Base branch: `main`
- Resume preference: continue in this worktree first, then decide whether to merge or open a PR

## Verified Current State

The branch has already moved beyond the original bootstrap plan and now includes:

- versioned run manifests with `schema_version`, `run_id`, `generated_at`
- structured per-item audit fields:
  - `decision_reason`
  - `decision_explanation`
  - `warnings`
  - `source_fingerprint`
- read-only audit commands:
  - `review-queue`
  - `eval`
  - `compare-runs`
  - `replay-manifest`
- recovery and incident tooling:
  - `incident-report`
  - `recovery-queue`
  - `source-index`
  - `recovery-map`
  - `recovery-cases`
  - `network-recovery-map`
  - `restore-assets`
  - `restore-network-assets`
  - `reopen-recovery`
- `apply` guardrails for:
  - manifest `schema_version`
  - warning-bearing manifests unless `--allow-warnings`
  - `source_fingerprint` drift
- `process-tree` resumability and summary metrics:
  - `processed_items`
  - `cache_hits`
  - `cache_misses`
- `doctor --json` now emits a versioned artifact payload

## Recovery Workflow As Of This Handoff

The intended safe recovery loop is now:

1. `incident-report`
2. `recovery-queue --rewrite-state`
3. `recovery-map` and optionally `network-recovery-map`
4. `restore-assets` and/or `restore-network-assets`
5. `reopen-recovery`
6. rerun `process-tree`

Important behavior:

- `recovery-queue --rewrite-state` marks affected folders as `affected_completed`
- `process-tree` intentionally skips `affected_completed`
- `reopen-recovery` is the explicit gate that moves restored folders back to `pending_safe`
- `reopen-recovery` now protects against:
  - missing `state.json`
  - `--output-path` accidentally pointing at the same file as `--state-path`

## High-Value Next Work

### 1. Unify Recovery Execution

Current recovery discovery is unified at the `recovery-cases` layer, but execution is still split:

- local source restore uses `restore-assets`
- network restore uses `restore-network-assets`

The next worthwhile step is a single recovery execution entry that consumes `recovery-cases.json` directly and dispatches to local or network recovery per case. Goal:

- one operator-facing restore command
- one execution audit artifact
- fewer legacy branching paths in docs and CLI

Likely files:

- `src/trackingface_vl/recovery_cases.py`
- `src/trackingface_vl/recovery_sources.py`
- `src/trackingface_vl/network_recovery.py`
- `src/trackingface_vl/cli.py`
- related tests under `tests/test_recovery_cases.py`, `tests/test_network_recovery.py`, `tests/test_incident_recovery.py`

### 2. Finish Productization Of Machine-Readable Artifacts

`doctor --json` is now versioned, but productization is still incomplete. Follow-on items:

- optional `--output-path` for `doctor`
- stable error code strategy for CLI failures
- structured logs for long tree runs
- explicit config profile documentation and examples

Likely files:

- `src/trackingface_vl/doctor.py`
- `src/trackingface_vl/cli.py`
- `README.md`
- `tests/test_doctor.py`

### 3. Scale And Performance

The first cache layer is in place, but M3 is not finished. Remaining opportunities:

- incremental source index refresh instead of full rebuild
- more explicit resource budget control in `process-tree`
- safe concurrency for read-only analyze/eval/recovery workflows

Likely files:

- `src/trackingface_vl/tree_processor.py`
- `src/trackingface_vl/pipeline.py`
- `src/trackingface_vl/recovery_sources.py`
- synthetic/perf-oriented test additions

## Constraints And Operational Notes

- Avoid `openaiDeveloperDocs` MCP in this environment. It has repeatedly hung during startup.
- If OpenAI docs are needed, use `opencli` or direct official web access instead.
- This machine is Windows-first and current scripts/paths assume that environment.
- Keep using `apply_patch` for edits.
- Do not collapse recovery state semantics back into `state.json` beyond execution status. Audit/review/recovery artifacts should remain separate JSON artifacts.

## Suggested Resume Commands

Use these before new work:

```powershell
git status --short
git branch --show-current
E:\Code\Github\TrackingFace-VL\.venv\Scripts\python.exe -m pytest -q
```

If resuming recovery-focused work, inspect:

```powershell
Get-Content .\src\trackingface_vl\incident_recovery.py
Get-Content .\src\trackingface_vl\recovery_cases.py
Get-Content .\src\trackingface_vl\network_recovery.py
Get-Content .\tests\test_incident_recovery.py
Get-Content .\tests\test_network_recovery.py
```

## Expected Quality Bar

- add failing tests first for every new behavior
- run targeted tests after each change set
- run full `pytest -q` before claiming completion
- request review before merge when the next slice is done
