import json
from pathlib import Path

from trackingface_vl.config import AppConfig
from trackingface_vl.tree_processor import FolderTarget, discover_processing_folders, load_tree_state, merge_tree_state, process_tree, save_tree_state


def test_discover_processing_folders_skips_archive_and_empty_nodes() -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {
                    "id": "A",
                    "name": "大美妞儿",
                    "children": [
                        {"id": "A_ARCHIVE", "name": "No Visible Face", "children": []},
                    ],
                },
                {
                    "id": "B",
                    "name": "空文件夹",
                    "children": [],
                },
                {
                    "id": "C",
                    "name": "模特集合",
                    "children": [
                        {"id": "C1", "name": "写真 1", "children": []},
                        {"id": "C_ARCHIVE", "name": "Face Occluded", "children": []},
                    ],
                },
            ],
        }
    ]
    item_counts = {
        "A": 58,
        "B": 0,
        "C": 0,
        "C1": 52,
        "A_ARCHIVE": 5,
        "C_ARCHIVE": 3,
    }

    targets = discover_processing_folders(
        folder_tree=folder_tree,
        root_folder_id="ROOT",
        count_items=lambda folder_id: item_counts[folder_id],
    )

    assert targets == [
        FolderTarget(folder_id="A", folder_name="大美妞儿", parent_folder_id="ROOT", item_count=58),
        FolderTarget(folder_id="C1", folder_name="写真 1", parent_folder_id="C", item_count=52),
    ]


def test_discover_processing_folders_skips_video_only_nodes() -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "VIDEO_ONLY", "name": "视频文件夹", "children": []},
                {"id": "IMAGE_SET", "name": "图片文件夹", "children": []},
            ],
        }
    ]
    item_counts = {"VIDEO_ONLY": 8, "IMAGE_SET": 12}

    targets = discover_processing_folders(
        folder_tree=folder_tree,
        root_folder_id="ROOT",
        count_items=lambda folder_id: item_counts[folder_id],
        has_processable_items=lambda folder_id: folder_id == "IMAGE_SET",
    )

    assert targets == [
        FolderTarget(folder_id="IMAGE_SET", folder_name="图片文件夹", parent_folder_id="ROOT", item_count=12),
    ]


def test_merge_tree_state_preserves_completed_entries_and_adds_pending_targets(tmp_path: Path) -> None:
    state_path = tmp_path / "state.json"
    save_tree_state(
        state_path,
        {
            "root_folder_id": "ROOT",
            "folders": {
                "A": {
                    "folder_id": "A",
                    "folder_name": "大美妞儿",
                    "parent_folder_id": "ROOT",
                    "item_count": 58,
                    "status": "completed",
                    "manifest_path": "runtime/runs/a/latest.json",
                }
            },
        },
    )
    targets = [
        FolderTarget(folder_id="A", folder_name="大美妞儿", parent_folder_id="ROOT", item_count=58),
        FolderTarget(folder_id="B", folder_name="写真 1", parent_folder_id="ROOT", item_count=12),
    ]

    merged = merge_tree_state(load_tree_state(state_path), targets)

    assert merged["folders"]["A"]["status"] == "completed"
    assert merged["folders"]["A"]["manifest_path"] == "runtime/runs/a/latest.json"
    assert merged["folders"]["B"] == {
        "folder_id": "B",
        "folder_name": "写真 1",
        "parent_folder_id": "ROOT",
        "item_count": 12,
        "status": "pending",
        "manifest_path": None,
        "error": None,
    }


def test_process_tree_runs_selected_folders_and_persists_completed_state(tmp_path: Path) -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "A", "name": "大美妞儿", "children": []},
                {"id": "B", "name": "写真 1", "children": []},
            ],
        }
    ]
    counts = {"A": 58, "B": 12}
    analyze_calls: list[tuple[str, Path]] = []
    apply_calls: list[tuple[Path, bool, bool]] = []

    class DummyEagleClient:
        def list_folders(self) -> list[dict]:
            return folder_tree

        def count_items(self, folder_id: str) -> int:
            return counts[folder_id]

    def fake_analyze(*, config: AppConfig, output_root: Path, root_folder_id: str | None = None, limit: int | None = None) -> Path:
        analyze_calls.append((str(root_folder_id), output_root))
        manifest_path = output_root / "latest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"summary": {"total": counts[str(root_folder_id)]}}), encoding="utf-8")
        return manifest_path

    def fake_apply(
        *,
        config: AppConfig,
        manifest_path: Path,
        crop_assets: bool = False,
        allow_warnings: bool = False,
    ) -> dict[str, object]:
        apply_calls.append((manifest_path, crop_assets, allow_warnings))
        return {"total": 1}

    process_tree(
        config=AppConfig(),
        root_folder_id="ROOT",
        output_root=tmp_path,
        crop_assets=True,
        folder_ids=["B"],
        eagle_client=DummyEagleClient(),
        analyze_fn=fake_analyze,
        apply_fn=fake_apply,
        health_check=lambda: None,
    )

    assert [call[0] for call in analyze_calls] == ["B"]
    assert len(apply_calls) == 1
    assert apply_calls[0][1] is True
    assert apply_calls[0][2] is False
    state = load_tree_state(tmp_path / "state.json")
    assert state["folders"]["B"]["status"] == "completed"
    assert state["folders"]["B"]["manifest_path"].endswith("folders\\B\\latest.json")


def test_process_tree_forwards_allow_warnings_to_apply(tmp_path: Path) -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "A", "name": "Folder A", "children": []},
            ],
        }
    ]
    seen: dict[str, bool] = {}

    class DummyEagleClient:
        def list_folders(self) -> list[dict]:
            return folder_tree

        def count_items(self, folder_id: str) -> int:
            return 1

    def fake_analyze(*, config: AppConfig, output_root: Path, root_folder_id: str | None = None, limit: int | None = None) -> Path:
        manifest_path = output_root / "latest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"summary": {"total": 1}}), encoding="utf-8")
        return manifest_path

    def fake_apply(
        *,
        config: AppConfig,
        manifest_path: Path,
        crop_assets: bool = False,
        allow_warnings: bool = False,
    ) -> dict[str, object]:
        seen["allow_warnings"] = allow_warnings
        return {"total": 1}

    process_tree(
        config=AppConfig(),
        root_folder_id="ROOT",
        output_root=tmp_path,
        eagle_client=DummyEagleClient(),
        analyze_fn=fake_analyze,
        apply_fn=fake_apply,
        allow_warnings=True,
        health_check=lambda: None,
    )

    assert seen == {"allow_warnings": True}


def test_process_tree_retries_health_check_until_success(tmp_path: Path) -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "A", "name": "大美妞儿", "children": []},
            ],
        }
    ]
    attempts = {"count": 0}

    class DummyEagleClient:
        def list_folders(self) -> list[dict]:
            return folder_tree

        def count_items(self, folder_id: str) -> int:
            return 58

    def fake_analyze(*, config: AppConfig, output_root: Path, root_folder_id: str | None = None, limit: int | None = None) -> Path:
        manifest_path = output_root / "latest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"summary": {"total": 58}}), encoding="utf-8")
        return manifest_path

    def fake_apply(*, config: AppConfig, manifest_path: Path, crop_assets: bool = False) -> dict[str, object]:
        return {"total": 58}

    def flaky_health_check() -> None:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("Eagle busy")

    process_tree(
        config=AppConfig(),
        root_folder_id="ROOT",
        output_root=tmp_path,
        eagle_client=DummyEagleClient(),
        analyze_fn=fake_analyze,
        apply_fn=fake_apply,
        health_check=flaky_health_check,
        health_check_retry_attempts=3,
        health_check_retry_delay_seconds=0.0,
    )

    assert attempts["count"] == 3


def test_process_tree_marks_folder_failed_when_health_check_exhausts(tmp_path: Path) -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "A", "name": "大美妞儿", "children": []},
            ],
        }
    ]

    class DummyEagleClient:
        def list_folders(self) -> list[dict]:
            return folder_tree

        def count_items(self, folder_id: str) -> int:
            return 58

    summary = process_tree(
        config=AppConfig(),
        root_folder_id="ROOT",
        output_root=tmp_path,
        eagle_client=DummyEagleClient(),
        analyze_fn=lambda **_: tmp_path / "should-not-run.json",
        apply_fn=lambda **_: {"total": 0},
        health_check=lambda: (_ for _ in ()).throw(RuntimeError("service unavailable")),
        health_check_retry_attempts=2,
        health_check_retry_delay_seconds=0.0,
    )

    state = load_tree_state(tmp_path / "state.json")
    assert summary["failed"] == 1
    assert state["folders"]["A"]["status"] == "failed"
    assert "service unavailable" in state["folders"]["A"]["error"]


def test_process_tree_uses_default_client_health_check(tmp_path: Path) -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "A", "name": "大美妞儿", "children": []},
            ],
        }
    ]
    calls: list[str] = []

    class DummyEagleClient:
        def get_app_info(self) -> dict:
            calls.append("get_app_info")
            return {"success": True}

        def list_folders(self) -> list[dict]:
            calls.append("list_folders")
            return folder_tree

        def count_items(self, folder_id: str) -> int:
            return 58

    def fake_analyze(*, config: AppConfig, output_root: Path, root_folder_id: str | None = None, limit: int | None = None) -> Path:
        manifest_path = output_root / "latest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"summary": {"total": 58}}), encoding="utf-8")
        return manifest_path

    process_tree(
        config=AppConfig(),
        root_folder_id="ROOT",
        output_root=tmp_path,
        eagle_client=DummyEagleClient(),
        analyze_fn=fake_analyze,
        apply_fn=lambda **_: {"total": 58},
    )

    assert "get_app_info" in calls


def test_process_tree_releases_resources_and_cools_down_between_folders(tmp_path: Path) -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "A", "name": "Folder A", "children": []},
                {"id": "B", "name": "Folder B", "children": []},
            ],
        }
    ]
    release_calls: list[str] = []
    sleep_calls: list[float] = []

    class DummyEagleClient:
        def list_folders(self) -> list[dict]:
            return folder_tree

        def count_items(self, folder_id: str) -> int:
            return 1

    def fake_analyze(*, config: AppConfig, output_root: Path, root_folder_id: str | None = None, limit: int | None = None) -> Path:
        manifest_path = output_root / "latest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps({"summary": {"total": 1}}), encoding="utf-8")
        return manifest_path

    process_tree(
        config=AppConfig(),
        root_folder_id="ROOT",
        output_root=tmp_path,
        eagle_client=DummyEagleClient(),
        analyze_fn=fake_analyze,
        apply_fn=lambda **_: {"total": 1},
        health_check=lambda: None,
        cooldown_seconds=1.5,
        release_resources_fn=lambda: release_calls.append("release"),
        sleep_fn=lambda seconds: sleep_calls.append(seconds),
    )

    assert release_calls == ["release", "release"]
    assert sleep_calls == [1.5, 1.5]


def test_process_tree_aggregates_manifest_cache_stats(tmp_path: Path) -> None:
    folder_tree = [
        {
            "id": "ROOT",
            "name": "Character reference",
            "children": [
                {"id": "A", "name": "Folder A", "children": []},
                {"id": "B", "name": "Folder B", "children": []},
            ],
        }
    ]

    class DummyEagleClient:
        def list_folders(self) -> list[dict]:
            return folder_tree

        def count_items(self, folder_id: str) -> int:
            return 1

    def fake_analyze(*, config: AppConfig, output_root: Path, root_folder_id: str | None = None, limit: int | None = None) -> Path:
        manifest_path = output_root / "latest.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        if root_folder_id == "A":
            summary = {"total": 1, "cache_hits": 1, "cache_misses": 0}
        else:
            summary = {"total": 2, "cache_hits": 0, "cache_misses": 2}
        manifest_path.write_text(json.dumps({"summary": summary, "items": []}), encoding="utf-8")
        return manifest_path

    summary = process_tree(
        config=AppConfig(),
        root_folder_id="ROOT",
        output_root=tmp_path,
        eagle_client=DummyEagleClient(),
        analyze_fn=fake_analyze,
        apply_fn=lambda **_: {"total": 1},
        health_check=lambda: None,
    )

    assert summary["processed_items"] == 3
    assert summary["cache_hits"] == 1
    assert summary["cache_misses"] == 2
