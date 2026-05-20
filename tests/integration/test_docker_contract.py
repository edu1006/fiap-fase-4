"""Contract tests for Docker deliverable (structure, no container required)."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.mark.integration
class TestDockerContract:
    def test_dockerfile_exists(self):
        assert (ROOT / "Dockerfile").is_file()

    def test_docker_compose_declares_api_port(self):
        content = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        assert "8000:8000" in content
        assert "api:" in content

    def test_dockerfile_exposes_8000(self):
        content = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        assert "8000" in content
        assert "uvicorn" in content
