import subprocess

from trackingface_vl.config import AppConfig
import trackingface_vl.doctor as doctor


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
