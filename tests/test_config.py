import json
from pathlib import Path

from trackingface_vl.config import AppConfig


def test_app_config_from_path_loads_supported_overrides(tmp_path: Path) -> None:
    config_path = tmp_path / "trackingface-config.json"
    config_path.write_text(
        json.dumps(
            {
                "eagle_base_url": "http://localhost:9999",
                "vlm_backend": "ollama",
                "ollama_model": "custom-model",
                "runtime_root": "runtime/custom",
            }
        ),
        encoding="utf-8",
    )

    config = AppConfig.from_path(config_path)

    assert config.eagle_base_url == "http://localhost:9999"
    assert config.vlm_backend == "ollama"
    assert config.ollama_model == "custom-model"
    assert config.runtime_root == Path("runtime/custom")
