# Eagle Folder Cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a one-off CLI workflow that cleans one Eagle folder tree by deleting invalid images first, then cropping watermark-bearing survivors and rechecking cropped results.

**Architecture:** Keep the existing face analysis and watermark crop primitives, but add a dedicated cleanup module so the delete-first workflow stays isolated from the generic manifest/apply pipeline. The CLI command will resolve one Eagle root folder, analyze all descendant images, move rejected items to Eagle trash, crop only retained items, then rerun validation on cropped files before keeping them.

**Tech Stack:** Python 3.12, Typer CLI, existing `InsightFace`/VLM analysis helpers, Eagle local API/tool server, pytest

---

### Task 1: Define cleanup behavior with failing tests

**Files:**
- Create: `E:\Code\Github\TrackingFace-VL\tests\test_folder_cleanup.py`
- Test: `E:\Code\Github\TrackingFace-VL\tests\test_folder_cleanup.py`

- [ ] **Step 1: Write the failing test**

```python
def test_cleanup_deletes_invalid_items_before_any_crop(monkeypatch, tmp_path: Path) -> None:
    ...
    assert trash_calls == ["NO_PERSON", "MULTI_FACE", "NO_FACE"]
    assert crop_calls == ["KEEP_WITH_WATERMARK"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_folder_cleanup.py::test_cleanup_deletes_invalid_items_before_any_crop -v`
Expected: FAIL because `trackingface_vl.folder_cleanup` does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
def cleanup_eagle_folder(...):
    raise NotImplementedError
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_folder_cleanup.py::test_cleanup_deletes_invalid_items_before_any_crop -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_folder_cleanup.py src/trackingface_vl/folder_cleanup.py
git commit -m "test: define delete-first Eagle cleanup flow"
```

### Task 2: Add cropped-image recheck coverage

**Files:**
- Modify: `E:\Code\Github\TrackingFace-VL\tests\test_folder_cleanup.py`
- Test: `E:\Code\Github\TrackingFace-VL\tests\test_folder_cleanup.py`

- [ ] **Step 1: Write the failing test**

```python
def test_cleanup_rechecks_cropped_image_and_trashes_invalid_result(monkeypatch, tmp_path: Path) -> None:
    ...
    assert crop_calls == ["CROP_THEN_HIDE_FACE"]
    assert trash_calls == ["CROP_THEN_HIDE_FACE"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_folder_cleanup.py::test_cleanup_rechecks_cropped_image_and_trashes_invalid_result -v`
Expected: FAIL because cropped-image recheck is not implemented yet.

- [ ] **Step 3: Write minimal implementation**

```python
if cropped:
    rechecked = analyze_single_item(...)
    if should_trash(rechecked):
        ...
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_folder_cleanup.py::test_cleanup_rechecks_cropped_image_and_trashes_invalid_result -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_folder_cleanup.py src/trackingface_vl/folder_cleanup.py
git commit -m "feat: recheck cropped Eagle assets"
```

### Task 3: Expose the workflow through CLI and Eagle client support

**Files:**
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\cli.py`
- Modify: `E:\Code\Github\TrackingFace-VL\src\trackingface_vl\eagle_client.py`
- Modify: `E:\Code\Github\TrackingFace-VL\tests\test_pipeline_cli.py`
- Test: `E:\Code\Github\TrackingFace-VL\tests\test_pipeline_cli.py`

- [ ] **Step 1: Write the failing test**

```python
def test_cleanup_folder_command_invokes_folder_cleanup(tmp_path: Path, monkeypatch) -> None:
    ...
    assert calls == [("ROOT", output_root, True)]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_pipeline_cli.py::test_cleanup_folder_command_invokes_folder_cleanup -v`
Expected: FAIL because the command does not exist yet.

- [ ] **Step 3: Write minimal implementation**

```python
@app.command("cleanup-folder")
def cleanup_folder_command(...):
    summary = cleanup_eagle_folder(...)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_pipeline_cli.py::test_cleanup_folder_command_invokes_folder_cleanup -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/trackingface_vl/cli.py src/trackingface_vl/eagle_client.py tests/test_pipeline_cli.py
git commit -m "feat: add Eagle cleanup-folder command"
```

### Task 4: Verify and run the requested cleanup

**Files:**
- Runtime output: `E:\Code\Github\TrackingFace-VL\runtime\runs\dou-niang-li-shi-cleanup\`

- [ ] **Step 1: Run the targeted test set**

Run: `.\.venv\Scripts\python.exe -m pytest tests\test_folder_cleanup.py tests\test_pipeline_cli.py -v`
Expected: PASS with 0 failures.

- [ ] **Step 2: Execute the real cleanup**

Run: `.\.venv\Scripts\trackingface-vl.exe cleanup-folder --root-folder-id MNYWJU1UQS2XT --output-root runtime\runs\dou-niang-li-shi-cleanup`
Expected: command exits `0` and prints a summary containing analyzed, trashed, cropped, and kept counts.

- [ ] **Step 3: Inspect the generated summary**

Run: `Get-Content -Raw runtime\runs\dou-niang-li-shi-cleanup\latest.json`
Expected: JSON includes per-item actions and aggregate counts.

- [ ] **Step 4: Commit**

```bash
git add docs/superpowers/plans/2026-04-15-eagle-folder-cleanup.md src/trackingface_vl/cli.py src/trackingface_vl/eagle_client.py src/trackingface_vl/folder_cleanup.py tests/test_folder_cleanup.py tests/test_pipeline_cli.py
git commit -m "feat: add delete-first Eagle folder cleanup workflow"
```
