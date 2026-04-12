from trackingface_vl.models import FaceFinding
from trackingface_vl.vision.analyzer import merge_face_findings
from trackingface_vl.vision.ollama_client import extract_json_object


def test_extract_json_object_from_markdown_fence() -> None:
    payload = extract_json_object("```json\n{\"face_visible\": true}\n```")
    assert payload["face_visible"] is True


def test_merge_face_findings_prefers_detector_count_and_vlm_occlusion() -> None:
    detector_finding = FaceFinding(
        face_count=1,
        face_visible=True,
        face_occluded=False,
        age_range="adult",
        gender_presentation="female",
    )

    merged = merge_face_findings(
        detector_finding,
        {
            "face_visible": True,
            "face_occluded": True,
            "age_range": "young adult",
            "gender_presentation": "woman",
        },
    )

    assert merged.face_count == 1
    assert merged.face_visible is True
    assert merged.face_occluded is True
    assert merged.age_range == "adult"
    assert merged.gender_presentation == "female"
