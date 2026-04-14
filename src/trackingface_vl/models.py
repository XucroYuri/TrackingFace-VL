from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(slots=True)
class DecisionExplanation:
    summary: str
    source: str = "decision_engine"
    evidence: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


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
    explanation: DecisionExplanation | None = None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        if self.explanation is not None:
            payload["explanation"] = self.explanation.to_dict()
        return payload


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
    item_name: str | None = None
    source_folder_ids: list[str] = field(default_factory=list)
    decision: str | None = None
    decision_reason: str | None = None
    decision_explanation: DecisionExplanation | None = None
    target_folder: str | None = None
    tags: list[str] = field(default_factory=list)
    annotation: str | None = None
    analysis_error: str | None = None
    warnings: list[str] = field(default_factory=list)
    source_fingerprint: dict[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "item_id": self.item_id,
            "item_name": self.item_name,
            "file_path": self.file_path,
            "watermark": self.watermark.to_dict(),
            "face": self.face.to_dict(),
            "has_person": self.has_person,
            "content_summary": self.content_summary,
            "body_description": self.body_description,
            "source_folder_ids": list(self.source_folder_ids),
            "decision": self.decision,
            "decision_reason": self.decision_reason,
            "decision_explanation": self.decision_explanation.to_dict() if self.decision_explanation else None,
            "target_folder": self.target_folder,
            "tags": list(self.tags),
            "annotation": self.annotation,
            "analysis_error": self.analysis_error,
            "warnings": list(self.warnings),
            "source_fingerprint": dict(self.source_fingerprint) if self.source_fingerprint else None,
        }
