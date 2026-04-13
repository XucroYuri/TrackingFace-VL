# Character Reference Tree Processing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a resumable tree-level Eagle processor for `Character reference` and validate it on a small real batch before any full-tree run.

**Architecture:** Add a tree runner that discovers processable Eagle folders, stores durable run state, and executes per-folder `analyze -> apply` steps with health checks and retries. Keep the existing single-folder pipeline as the unit of work, then add a CLI entrypoint for resumable orchestration and a small-batch validation flow.

**Tech Stack:** Python, Typer, existing Eagle native API + MCP skill integration, pytest

---

### Task 1: Tree Runner State And Discovery

**Files:**
- Create: `src/trackingface_vl/tree_processor.py`
- Modify: `src/trackingface_vl/models.py`
- Test: `tests/test_tree_processor.py`

- [ ] **Step 1: Write failing discovery and state tests**
- [ ] **Step 2: Run those tests to verify they fail**
- [ ] **Step 3: Implement minimal folder discovery, state load/save, and archive-folder skipping**
- [ ] **Step 4: Run targeted tests to verify they pass**

### Task 2: CLI Entry Point And Folder Execution

**Files:**
- Modify: `src/trackingface_vl/cli.py`
- Modify: `src/trackingface_vl/tree_processor.py`
- Test: `tests/test_pipeline_cli.py`
- Test: `tests/test_tree_processor.py`

- [ ] **Step 1: Write failing CLI test for resumable tree processing**
- [ ] **Step 2: Run the CLI test to verify it fails**
- [ ] **Step 3: Implement `process-tree` command with per-folder analyze/apply execution and state updates**
- [ ] **Step 4: Run targeted tests to verify they pass**

### Task 3: Health Check, Retry, And Small-Batch Validation Path

**Files:**
- Modify: `src/trackingface_vl/tree_processor.py`
- Modify: `src/trackingface_vl/eagle_client.py`
- Test: `tests/test_tree_processor.py`

- [ ] **Step 1: Write failing tests for health-check retries and resumable failure recording**
- [ ] **Step 2: Run those tests to verify they fail**
- [ ] **Step 3: Implement Eagle health checks, retry boundaries, and failed/completed state transitions**
- [ ] **Step 4: Run targeted tests to verify they pass**

### Task 4: Real Small-Batch Verification

**Files:**
- Runtime only: `runtime/runs/tree-validation/*`

- [ ] **Step 1: Select 2-3 low-volume real folders under `Character reference`**
- [ ] **Step 2: Run `process-tree` against only those folders with destructive apply enabled**
- [ ] **Step 3: Verify folder counts, sample item metadata, and sample cropped assets**
- [ ] **Step 4: Run full regression test suite**
