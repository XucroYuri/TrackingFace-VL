from __future__ import annotations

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

