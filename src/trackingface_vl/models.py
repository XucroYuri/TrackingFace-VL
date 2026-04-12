from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class FaceFinding:
    face_count: int
    face_visible: bool
    face_occluded: bool
    age_range: str | None = None
    gender_presentation: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class BatchDecision:
    action: str
    reason: str
    target_folder: str = "Needs Review"
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class EagleItem:
    item_id: str
    name: str
    ext: str
    width: int
    height: int
    tags: list[str]
    folders: list[str]
    file_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class WatermarkFinding:
    status: str
    crop_bounds: dict[str, int] | None
    coverage_ratio: float = 0.0
    centered: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class AnalysisRecord:
    item_id: str
    file_path: str
    watermark: WatermarkFinding
    face: FaceFinding
    has_person: bool
    content_summary: str
    body_description: str
    decision: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "file_path": self.file_path,
            "watermark": self.watermark.to_dict(),
            "face": self.face.to_dict(),
            "has_person": self.has_person,
            "content_summary": self.content_summary,
            "body_description": self.body_description,
            "decision": self.decision,
        }
