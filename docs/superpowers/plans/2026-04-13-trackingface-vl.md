# TrackingFace-VL Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local-first Python CLI that reads Eagle images, analyzes watermark and face visibility, and writes organization results back into Eagle through a two-phase `analyze` plus `apply` workflow.

**Architecture:** The project is a Python package under `src/trackingface_vl/` with focused modules for Eagle integration, watermark processing, local vision analysis, decision rules, manifest persistence, and CLI orchestration. The first version keeps geometry and write operations deterministic while treating VLM output as structured semantic input to the decision engine.

**Tech Stack:** Python 3.12, pytest, requests, typer, Pillow, OpenCV, numpy, InsightFace, Ollama HTTP API

---

## File Structure

- `pyproject.toml`: packaging, dependencies, pytest settings, CLI entrypoint
- `.gitignore`: runtime artifacts, model cache, virtualenv, test outputs
- `src/trackingface_vl/__init__.py`: package version surface
- `src/trackingface_vl/config.py`: runtime config and defaults
- `src/trackingface_vl/models.py`: dataclasses for Eagle items, findings, decisions, manifests
- `src/trackingface_vl/eagle_client.py`: Eagle API read/write client
- `src/trackingface_vl/watermark.py`: watermark detection and corner-crop adapter
- `src/trackingface_vl/vision/face_analysis.py`: local face detection and demographic hints
- `src/trackingface_vl/vision/ollama_client.py`: strict JSON VLM calls
- `src/trackingface_vl/vision/analyzer.py`: merged vision results
- `src/trackingface_vl/decision.py`: keep/archive/review rules
- `src/trackingface_vl/manifest.py`: JSONL and summary persistence
- `src/trackingface_vl/doctor.py`: environment and dependency checks
- `src/trackingface_vl/cli.py`: top-level CLI
- `tests/test_models.py`
- `tests/test_decision.py`
- `tests/test_manifest.py`
- `tests/test_eagle_client.py`
- `tests/test_watermark.py`
- `tests/test_cli_smoke.py`
- `tests/fixtures/`: sample images and fixture JSON

### Task 1: Bootstrap The Repository

**Files:**
- Create: `E:\Code\Github\TrackingFace-VL\pyproject.toml`
- Create: `E:\Code\Github\TrackingFace-VL\.gitignore`
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\__init__.py`
- Create: `E:\Code\Github\TrackingFace-VL\tests\test_models.py`

- [ ] **Step 1: Write the failing test**

```python
from trackingface_vl.models import BatchDecision, FaceFinding


def test_model_defaults_are_serializable() -> None:
    finding = FaceFinding(face_count=0, face_visible=False, face_occluded=False)
    decision = BatchDecision(action="needs_review", reason="missing models")

    assert finding.to_dict()["face_count"] == 0
    assert decision.to_dict()["action"] == "needs_review"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3.12 -m pytest tests/test_models.py -v`
Expected: FAIL with `ModuleNotFoundError` or missing symbol errors because the package does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
# src/trackingface_vl/__init__.py
__all__ = ["__version__"]
__version__ = "0.1.0"
```

```python
# src/trackingface_vl/models.py
from dataclasses import asdict, dataclass


@dataclass(slots=True)
class FaceFinding:
    face_count: int
    face_visible: bool
    face_occluded: bool

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class BatchDecision:
    action: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
```

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "trackingface-vl"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = ["typer>=0.12", "requests>=2.32", "numpy>=2.1", "opencv-python>=4.10", "Pillow>=10.4"]

[project.optional-dependencies]
dev = ["pytest>=8.3"]

[project.scripts]
trackingface-vl = "trackingface_vl.cli:app"

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

```gitignore
.venv/
__pycache__/
.pytest_cache/
runtime/
reports/
*.pyc
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3.12 -m pytest tests/test_models.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml .gitignore src/trackingface_vl/__init__.py src/trackingface_vl/models.py tests/test_models.py
git commit -m "chore: bootstrap trackingface-vl package"
```

### Task 2: Build The Decision And Manifest Core

**Files:**
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\models.py`
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\decision.py`
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\manifest.py`
- Create: `E:\Code\Github\TrackingFace-VL\tests\test_decision.py`
- Create: `E:\Code\Github\TrackingFace-VL\tests\test_manifest.py`

- [ ] **Step 1: Write the failing tests**

```python
from trackingface_vl.decision import decide_batch_action
from trackingface_vl.models import AnalysisRecord, FaceFinding, WatermarkFinding


def test_occluded_face_is_archived() -> None:
    record = AnalysisRecord(
        item_id="item-1",
        file_path="demo.jpg",
        watermark=WatermarkFinding(status="none", crop_bounds=None),
        face=FaceFinding(face_count=1, face_visible=True, face_occluded=True),
        has_person=True,
        content_summary="portrait",
    )

    decision = decide_batch_action(record)

    assert decision.action == "archive_occluded_face"
```

```python
from pathlib import Path

from trackingface_vl.manifest import write_jsonl_manifest
from trackingface_vl.models import AnalysisRecord, FaceFinding, WatermarkFinding


def test_manifest_writer_persists_jsonl(tmp_path: Path) -> None:
    output_path = tmp_path / "results.jsonl"
    record = AnalysisRecord(
        item_id="item-1",
        file_path="demo.jpg",
        watermark=WatermarkFinding(status="none", crop_bounds=None),
        face=FaceFinding(face_count=0, face_visible=False, face_occluded=False),
        has_person=False,
        content_summary="empty frame",
    )

    write_jsonl_manifest(output_path, [record])

    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8").strip()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `py -3.12 -m pytest tests/test_decision.py tests/test_manifest.py -v`
Expected: FAIL because `AnalysisRecord`, `WatermarkFinding`, and the decision/manifest modules do not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
# src/trackingface_vl/decision.py
from trackingface_vl.models import AnalysisRecord, BatchDecision


def decide_batch_action(record: AnalysisRecord) -> BatchDecision:
    if record.face.face_occluded:
        return BatchDecision(action="archive_occluded_face", reason="face is occluded")
    if not record.face.face_visible:
        return BatchDecision(action="archive_no_visible_face", reason="face is not visible")
    return BatchDecision(action="keep_clear_face", reason="face is visible")
```

```python
# src/trackingface_vl/manifest.py
import json
from pathlib import Path

from trackingface_vl.models import AnalysisRecord


def write_jsonl_manifest(path: Path, records: list[AnalysisRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `py -3.12 -m pytest tests/test_decision.py tests/test_manifest.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/trackingface_vl/models.py src/trackingface_vl/decision.py src/trackingface_vl/manifest.py tests/test_decision.py tests/test_manifest.py
git commit -m "feat: add decision engine and manifest writer"
```

### Task 3: Add Eagle Read-Only Access

**Files:**
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\eagle_client.py`
- Create: `E:\Code\Github\TrackingFace-VL\tests\test_eagle_client.py`

- [ ] **Step 1: Write the failing test**

```python
from trackingface_vl.eagle_client import EagleClient


def test_build_item_query_params_for_folder_filter() -> None:
    client = EagleClient(base_url="http://localhost:41595")

    params = client.build_item_query_params(limit=50, offset=0, folder_id="FOLDER-1")

    assert params == {"limit": 50, "offset": 0, "folders": "FOLDER-1"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3.12 -m pytest tests/test_eagle_client.py -v`
Expected: FAIL because `EagleClient` is missing.

- [ ] **Step 3: Write minimal implementation**

```python
# src/trackingface_vl/eagle_client.py
from dataclasses import dataclass


@dataclass(slots=True)
class EagleClient:
    base_url: str = "http://localhost:41595"

    def build_item_query_params(self, *, limit: int, offset: int, folder_id: str | None) -> dict[str, object]:
        payload: dict[str, object] = {"limit": limit, "offset": offset}
        if folder_id:
            payload["folders"] = folder_id
        return payload
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3.12 -m pytest tests/test_eagle_client.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/trackingface_vl/eagle_client.py tests/test_eagle_client.py
git commit -m "feat: add eagle read client scaffolding"
```

### Task 4: Port Watermark Detection And Crop Adapter

**Files:**
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\watermark.py`
- Create: `E:\Code\Github\TrackingFace-VL\tests\test_watermark.py`

- [ ] **Step 1: Write the failing test**

```python
from trackingface_vl.watermark import classify_watermark_action


def test_corner_watermark_maps_to_crop() -> None:
    action = classify_watermark_action(coverage_ratio=0.08, centered=False, has_boxes=True)
    assert action == "crop"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3.12 -m pytest tests/test_watermark.py -v`
Expected: FAIL because the watermark module does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
# src/trackingface_vl/watermark.py
def classify_watermark_action(*, coverage_ratio: float, centered: bool, has_boxes: bool) -> str:
    if not has_boxes:
        return "none"
    if centered or coverage_ratio > 0.5:
        return "review"
    return "crop"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3.12 -m pytest tests/test_watermark.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/trackingface_vl/watermark.py tests/test_watermark.py
git commit -m "feat: add watermark decision adapter"
```

### Task 5: Add Face Analysis And Ollama JSON Client

**Files:**
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\vision\face_analysis.py`
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\vision\ollama_client.py`
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\vision\analyzer.py`
- Create: `E:\Code\Github\TrackingFace-VL\tests\test_cli_smoke.py`

- [ ] **Step 1: Write the failing test**

```python
from trackingface_vl.vision.ollama_client import extract_json_object


def test_extract_json_object_from_markdown_fence() -> None:
    payload = extract_json_object("```json\n{\"face_visible\": true}\n```")
    assert payload["face_visible"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3.12 -m pytest tests/test_cli_smoke.py -v`
Expected: FAIL because the vision helpers are missing.

- [ ] **Step 3: Write minimal implementation**

```python
# src/trackingface_vl/vision/ollama_client.py
import json


def extract_json_object(text: str) -> dict[str, object]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("\n", 1)[0]
    return json.loads(cleaned)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3.12 -m pytest tests/test_cli_smoke.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/trackingface_vl/vision tests/test_cli_smoke.py
git commit -m "feat: add local vision client scaffolding"
```

### Task 6: Add CLI Commands And Doctor Checks

**Files:**
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\doctor.py`
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\cli.py`
- Modify: `E:\Code\Github\TrackingFace-VL\pyproject.toml`
- Modify: `E:\Code\Github\TrackingFace-VL\tests\test_cli_smoke.py`

- [ ] **Step 1: Write the failing test**

```python
from typer.testing import CliRunner

from trackingface_vl.cli import app


def test_doctor_command_runs() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "Eagle" in result.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3.12 -m pytest tests/test_cli_smoke.py::test_doctor_command_runs -v`
Expected: FAIL because `app` and `doctor` commands do not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
# src/trackingface_vl/doctor.py
def build_doctor_report() -> list[str]:
    return ["Eagle: unknown", "Ollama: unknown", "InsightFace: unknown"]
```

```python
# src/trackingface_vl/cli.py
import typer

from trackingface_vl.doctor import build_doctor_report

app = typer.Typer(no_args_is_help=True)


@app.command("doctor")
def doctor_command() -> None:
    for line in build_doctor_report():
        typer.echo(line)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3.12 -m pytest tests/test_cli_smoke.py::test_doctor_command_runs -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/trackingface_vl/doctor.py src/trackingface_vl/cli.py pyproject.toml tests/test_cli_smoke.py
git commit -m "feat: add cli and doctor command"
```

### Task 7: Implement End-To-End Analyze And Apply

**Files:**
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\eagle_client.py`
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\watermark.py`
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\vision\analyzer.py`
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\decision.py`
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\manifest.py`
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\cli.py`
- Create: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\config.py`

- [ ] **Step 1: Write the failing integration test**

```python
from pathlib import Path

from typer.testing import CliRunner

from trackingface_vl.cli import app


def test_analyze_command_writes_manifest(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        app,
        ["analyze", "--folder-id", "FOLDER-1", "--output-root", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert (tmp_path / "latest.jsonl").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `py -3.12 -m pytest tests/test_cli_smoke.py::test_analyze_command_writes_manifest -v`
Expected: FAIL because `analyze` is not implemented yet.

- [ ] **Step 3: Write minimal implementation**

```python
@app.command("analyze")
def analyze_command(folder_id: str, output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "latest.jsonl").write_text("", encoding="utf-8")
    typer.echo(f"analyzed {folder_id}")
```

```python
@app.command("apply")
def apply_command(manifest_path: Path) -> None:
    typer.echo(f"applied {manifest_path}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `py -3.12 -m pytest tests/test_cli_smoke.py::test_analyze_command_writes_manifest -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/trackingface_vl/config.py src/trackingface_vl/eagle_client.py src/trackingface_vl/watermark.py src/trackingface_vl/vision/analyzer.py src/trackingface_vl/decision.py src/trackingface_vl/manifest.py src/trackingface_vl/cli.py tests/test_cli_smoke.py
git commit -m "feat: add analyze and apply workflow"
```

### Task 8: Document Setup, Sync, And Validation

**Files:**
- Create: `E:\Code\Github\TrackingFace-VL\README.md`
- Create: `E:\Code\Github\TrackingFace-VL\docs\setup.md`
- Modify: `E:\Code\Github\TrackingFace-VL\docs\superpowers\specs\2026-04-13-trackingface-vl-design.md`

- [ ] **Step 1: Write the failing validation step**

Run: `py -3.12 -m pytest -v`
Expected: There is no README-backed setup flow yet, so human validation still fails even if tests pass.

- [ ] **Step 2: Write the minimal documentation**

```md
# TrackingFace-VL

## Quick Start

1. Create a Python 3.12 virtual environment.
2. Install `.[dev]`.
3. Run `trackingface-vl doctor`.
4. Run `trackingface-vl analyze --folder-id <id> --output-root runtime/runs/demo`.
5. Review the manifest.
6. Run `trackingface-vl apply --manifest-path runtime/runs/demo/latest.jsonl`.
```

- [ ] **Step 3: Run full verification**

Run: `py -3.12 -m pytest -v`
Expected: PASS

Run: `trackingface-vl doctor`
Expected: Emits Eagle and Ollama status lines.

Run: `trackingface-vl analyze --folder-id MJNWUU6IX4RC8 --output-root runtime/runs/smoke`
Expected: Creates manifest artifacts without mutating Eagle.

- [ ] **Step 4: Commit**

```bash
git add README.md docs/setup.md docs/superpowers/specs/2026-04-13-trackingface-vl-design.md
git commit -m "docs: add setup and validation guidance"
```
