import subprocess

from trackingface_vl.config import AppConfig
import trackingface_vl.doctor as doctor
from typer.testing import CliRunner

from trackingface_vl.cli import app


def test_probe_onnxruntime_reports_subprocess_result(monkeypatch) -> None:
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout='{"available":["DmlExecutionProvider","CPUExecutionProvider"],"selected":["DmlExecutionProvider","CPUExecutionProvider"]}',
            stderr="",
        )

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)

    result = doctor._probe_onnxruntime()

    assert "available=['DmlExecutionProvider', 'CPUExecutionProvider']" in result
    assert "selected=['DmlExecutionProvider', 'CPUExecutionProvider']" in result


def test_probe_onnxruntime_handles_probe_timeout(monkeypatch) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=kwargs.get("args", args[0]), timeout=5)

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)

    result = doctor._probe_onnxruntime()

    assert result == "ONNX Runtime: unavailable (provider probe timed out)"


def test_probe_transformers_reports_subprocess_cuda_result(monkeypatch) -> None:
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout='{"available": true, "cuda_available": true, "device_name": "NVIDIA GeForce RTX 5060 Ti", "bf16_supported": true}',
            stderr="",
        )

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)

    result = doctor._probe_transformers(AppConfig())

    assert "Transformers VLM: ready" in result
    assert "NVIDIA GeForce RTX 5060 Ti" in result


def test_probe_transformers_handles_probe_timeout(monkeypatch) -> None:
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=kwargs.get("args", args[0]), timeout=5)

    monkeypatch.setattr(doctor.subprocess, "run", fake_run)

    result = doctor._probe_transformers(AppConfig())

    assert result == "Transformers VLM: unavailable (backend probe timed out)"


def test_probe_eagle_uses_configured_tool_url(monkeypatch) -> None:
    seen: dict[str, object] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"data": {"libraryPath": "demo.library", "version": "4.0"}}

    class FakeSession:
        def __init__(self) -> None:
            self.trust_env = False

        def post(self, url: str, json=None, timeout: int = 0):
            seen["url"] = url
            seen["body"] = json
            seen["timeout"] = timeout
            return FakeResponse()

    monkeypatch.setattr(doctor.requests, "Session", FakeSession)

    result = doctor._probe_eagle(AppConfig(eagle_tool_url="http://localhost:50001"))

    assert "Eagle: ready" in result
    assert seen["url"] == "http://localhost:50001/api/tools/call"


def test_probe_ollama_uses_configured_base_url(monkeypatch) -> None:
    seen: dict[str, object] = {}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"models": [{"name": "demo"}]}

    class FakeSession:
        def __init__(self) -> None:
            self.trust_env = False

        def get(self, url: str, timeout: int = 0):
            seen["url"] = url
            seen["timeout"] = timeout
            return FakeResponse()

    monkeypatch.setattr(doctor.requests, "Session", FakeSession)

    result = doctor._probe_ollama(AppConfig(ollama_base_url="http://localhost:50002"))

    assert "Ollama: ready" in result
    assert seen["url"] == "http://localhost:50002/api/tags"


def test_build_doctor_payload_returns_structured_rows(monkeypatch) -> None:
    monkeypatch.setattr(
        doctor,
        "build_doctor_report",
        lambda config=None: [
            "Eagle: ready (version=4.0, library=demo)",
            "Ollama: unavailable (offline)",
        ],
    )

    payload = doctor.build_doctor_payload(AppConfig())

    assert payload["schema_version"]
    assert payload["run_id"]
    assert payload["generated_at"]
    assert payload["summary"]["total_checks"] == 2
    assert payload["summary"]["ready_checks"] == 1
    assert payload["checks"][0]["component"] == "Eagle"
    assert payload["checks"][0]["status"] == "ready"
    assert payload["checks"][1]["status"] == "unavailable"


def test_doctor_command_supports_json_output(monkeypatch) -> None:
    monkeypatch.setattr(
        doctor,
        "build_doctor_payload",
        lambda config=None: {
            "schema_version": "1.0",
            "run_id": "doctor-report-1",
            "generated_at": "2026-04-14T14:30:00+08:00",
            "summary": {"total_checks": 1, "ready_checks": 1},
            "checks": [{"component": "Eagle", "status": "ready", "detail": "ok"}],
        },
    )

    runner = CliRunner()
    result = runner.invoke(app, ["doctor", "--json"])

    assert result.exit_code == 0
    assert '"schema_version":"1.0"' in result.stdout.replace(" ", "")
    assert '"component":"Eagle"' in result.stdout.replace(" ", "")
