"""Offline tests for the Colab notebook, README, CI workflow, Docker, and env template."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_URL = "https://colab.research.google.com/github/Leandro-SM/openbrick-ai/blob/main/notebooks/OpenBrick_AI_Colab.ipynb"


class TestColabNotebook:
    def test_notebook_is_valid_nbformat_v4_with_valid_cells(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "OpenBrick_AI_Colab.ipynb"
        assert nb_path.exists()

        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert isinstance(nb["nbformat_minor"], int) and nb["nbformat_minor"] >= 0
        assert "colab" in nb.get("metadata", {})

        cells = nb["cells"]
        assert len(cells) >= 5

        all_sources = []
        for cell in cells:
            src = "".join(cell["source"]) if isinstance(cell["source"], list) else str(cell["source"])
            all_sources.append(src)
            if cell["cell_type"] == "code":
                # Strip Colab `!pip ...` shell magic lines before parsing Python AST
                py_lines = [line for line in src.splitlines() if not line.lstrip().startswith("!")]
                ast.parse("\n".join(py_lines))

        combined = "\n".join(all_sources)
        assert '"openbrick-ai[ui,ai] @ git+https://github.com/Leandro-SM/openbrick-ai.git"' in combined
        assert "launch_app(" in combined
        assert "OPENBRICK_DEMO_MODE" in combined


class TestRepoArtifacts:
    def test_readme_ptbr_and_colab_link(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        assert COLAB_URL in readme
        assert "Open in Colab" in readme
        for pt_term in ["Funcionalidades Principais", "Guia de Início Rápido", "Governança", "Configuração"]:
            assert pt_term in readme

    def test_docker_compose_and_dockerfile(self) -> None:
        compose_path = REPO_ROOT / "docker-compose.yml"
        compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
        assert "services" in compose
        assert "openbrick-ai" in compose["services"]
        svc = compose["services"]["openbrick-ai"]
        assert "7860:7860" in svc["ports"]

        dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
        assert "EXPOSE 7860" in dockerfile
        assert 'CMD ["python", "app.py"]' in dockerfile

    def test_ci_workflow_valid_yaml(self) -> None:
        ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
        ci = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
        assert "jobs" in ci
        assert "test" in ci["jobs"]
        steps_text = json.dumps(ci["jobs"]["test"]["steps"])
        assert "pytest -v" in steps_text
        assert "openbrick demo" in steps_text

    def test_env_example_contains_expected_keys(self) -> None:
        env_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        for key in [
            "OPENBRICK_DEMO_MODE",
            "OPENBRICK_READ_ONLY",
            "DATABRICKS_HOST",
            "DATABRICKS_HTTP_PATH",
            "DATABRICKS_TOKEN",
            "OPENBRICK_LLM_PROVIDER",
            "GEMINI_API_KEY",
            "OPENAI_API_KEY",
            "OPENBRICK_PORT",
        ]:
            assert f"{key}=" in env_text
