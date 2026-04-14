from typer.testing import CliRunner

from trackingface_vl.cli import app


def test_doctor_command_runs() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 0
    assert "Eagle" in result.stdout


def test_analyze_command_uses_config_path(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "trackingface-config.json"
    config_path.write_text('{"vlm_backend":"ollama","ollama_model":"configured-model"}', encoding="utf-8")
    seen: dict[str, str] = {}

    def fake_analyze(*, config, output_root, root_folder_id=None, limit=None):
        seen["vlm_backend"] = config.vlm_backend
        seen["ollama_model"] = config.ollama_model
        output_root.mkdir(parents=True, exist_ok=True)
        target = output_root / "latest.json"
        target.write_text("{}", encoding="utf-8")
        return target

    monkeypatch.setattr("trackingface_vl.cli.analyze_eagle_items", fake_analyze)

    runner = CliRunner()
    result = runner.invoke(
        app,
        ["analyze", "--config-path", str(config_path), "--output-root", str(tmp_path / "out")],
    )

    assert result.exit_code == 0
    assert seen == {"vlm_backend": "ollama", "ollama_model": "configured-model"}


def test_doctor_command_uses_config_path(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "trackingface-config.json"
    config_path.write_text('{"eagle_base_url":"http://localhost:9999"}', encoding="utf-8")
    seen: dict[str, str] = {}

    def fake_report(config=None):
        assert config is not None
        seen["eagle_base_url"] = config.eagle_base_url
        return ["Eagle: ready (ok)"]

    monkeypatch.setattr("trackingface_vl.cli.build_doctor_report", fake_report)

    runner = CliRunner()
    result = runner.invoke(app, ["doctor", "--config-path", str(config_path)])

    assert result.exit_code == 0
    assert seen == {"eagle_base_url": "http://localhost:9999"}
