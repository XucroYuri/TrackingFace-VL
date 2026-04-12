# TrackingFace-VL Design

## Goal

Build a local-first batch pipeline in `E:\Code\Github\TrackingFace-VL` that can:

- read images from a target Eagle folder,
- detect corner and edge watermarks and crop them when safe,
- analyze whether people and visible faces exist,
- classify images with no visible face or occluded face for archival,
- write structured results back into Eagle through folders, tags, and comments,
- preserve a safe two-phase workflow with analysis first and explicit apply second.

## Current Context

- Development repo starts from an empty directory and will be created from scratch.
- A reusable watermark codebase already exists in `E:\Code\Github\no-watermar`.
- Local GPU is `NVIDIA GeForce RTX 5060 Ti 16GB`.
- Local Ollama currently exposes `minicpm-v:latest` and `gemma4:e4b`.
- Eagle is running locally with library path `E:\Eagle\图库搜集.library`.
- Current Eagle folder inventory includes `Character reference`.
- GitHub CLI is already authenticated.

## Assumptions

- Default write policy is safe mode: analysis never mutates Eagle data.
- Real mutations only happen in a separate `apply` command.
- The first implementation targets Eagle as the primary source and sink, not an arbitrary filesystem tree.
- The first shipped folder policy is generic and configurable, with sensible defaults for the current library.
- Human review remains possible through generated manifests, preview images, JSONL, and CSV reports.

## Architecture

The system will be a Python CLI application organized into five layers:

1. `eagle_source`
   Read Eagle library metadata, folders, and item file paths. Create or query destination folders and write tags/comments.

2. `watermark_pipeline`
   Reuse and adapt `no-watermar` watermark detection and corner-crop logic for Eagle-driven batch processing.

3. `vision_pipeline`
   Run local face/person/image analysis. Use structured local CV for deterministic signals and a local VLM for semantic description and final visibility reasoning.

4. `decision_engine`
   Convert watermark findings and vision findings into normalized actions such as `keep_clear_face`, `archive_no_face`, `archive_occluded_face`, `needs_review`, and `crop_watermark`.

5. `cli/app`
   Expose the workflow as composable commands:
   `scan`, `analyze`, `report`, `apply`, and `doctor`.

## Model Strategy

The first version uses a hybrid local stack instead of a single model:

- Watermark detection and crop geometry:
  reuse `no-watermar` detector and corner-crop logic.
- Face detection and basic demographics:
  use local `InsightFace` models for face count, landmarks, age range, and gender presentation hints.
- Person existence and high-granularity semantic description:
  use `minicpm-v:latest` through Ollama with strict JSON prompting.
- Final face visibility and occlusion decision:
  combine face detector output with VLM reasoning so the system can catch edge cases such as profile faces, heavy bangs, masks, hands, or props.

This split keeps geometry deterministic, keeps inference within 16 GB VRAM, and avoids overloading one VLM with every task.

## Data Flow

For each Eagle item:

1. Read item metadata and resolve the local image file path.
2. Run watermark detection.
3. If a corner or edge watermark is detected and is safely removable, produce crop bounds and a preview artifact.
4. Run face analysis and VLM analysis on the effective image view.
5. Normalize results into one record with fields such as:
   - `has_person`
   - `face_count`
   - `face_visible`
   - `face_occluded`
   - `age_range`
   - `gender_presentation`
   - `body_description`
   - `content_summary`
   - `watermark_status`
   - `crop_bounds`
   - `decision`
6. Save the result record into JSONL plus a batch summary.
7. In `apply`, execute the planned mutations against Eagle.

## Eagle Organization Policy

Default target structure under the selected Eagle folder:

- `Clear Face`
- `No Visible Face`
- `Face Occluded`
- `Needs Review`

Default tags:

- `wm:none`
- `wm:cropped`
- `wm:review`
- `person:yes`
- `person:no`
- `face:clear`
- `face:occluded`
- `face:not-visible`
- `decision:keep`
- `decision:archive`
- `decision:review`

Comments may store a short machine summary for later search and audit.

## Safety Model

The tool operates in two phases:

- `analyze`
  read Eagle, run local analysis, write runtime artifacts only.
- `apply`
  consume a saved manifest and perform actual crop, folder assignment, tag updates, and comments.

This is required because watermark cropping and Eagle reorganization are destructive enough to need an explicit confirmation boundary.

## Error Handling

- If Eagle is unavailable, fail fast with a diagnostic message.
- If Ollama or a local model is unavailable, mark affected items as `needs_review` instead of silently guessing.
- If crop bounds are invalid, preserve the original image and mark the item for review.
- If a write step partially fails, persist enough run state to retry safely.

## Testing Strategy

The implementation must be test-first.

- Unit tests for decision rules, manifest serialization, Eagle payload shaping, and crop boundary selection.
- Integration tests for end-to-end dry-run on a small local fixture set.
- Smoke tests for Ollama connectivity and Eagle API connectivity.
- Golden tests for representative analysis JSON output.

## Delivery Plan

Implementation will proceed in phases:

1. project bootstrap and repository plumbing,
2. watermark module extraction and tests,
3. face and VLM analysis pipeline,
4. Eagle read/write integration,
5. end-to-end dry-run and apply flow,
6. docs, examples, and operational cleanup.
