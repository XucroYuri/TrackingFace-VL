from trackingface_vl.models import BatchDecision, FaceFinding


def test_model_defaults_are_serializable() -> None:
    finding = FaceFinding(face_count=0, face_visible=False, face_occluded=False)
    decision = BatchDecision(action="needs_review", reason="missing models")

    assert finding.to_dict()["face_count"] == 0
    assert decision.to_dict()["action"] == "needs_review"
