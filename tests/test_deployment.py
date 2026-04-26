"""Verify the staged HF Space directories are self-contained.

These tests catch the most common deployment-time errors:
    - missing files in the staged directory
    - imports that work in dev but break in a fresh path
    - Dockerfile pointing at a CMD that can't be resolved
    - README missing the YAML frontmatter HF expects
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SPACES = ["f1_driver_env", "f1_strategist_env", "f1_hierarchical_env"]


@pytest.mark.parametrize("env_name", SPACES)
def test_space_template_has_required_files(env_name: str):
    space = REPO / "hf_spaces" / env_name
    assert (space / "Dockerfile").is_file()
    assert (space / "README.md").is_file()
    assert (space / "requirements.txt").is_file()
    assert (space / ".dockerignore").is_file()


@pytest.mark.parametrize("env_name", SPACES)
def test_space_readme_has_hf_frontmatter(env_name: str):
    """HF Spaces require YAML frontmatter at the top with `sdk:` and `app_port:`."""
    text = (REPO / "hf_spaces" / env_name / "README.md").read_text(encoding="utf-8")
    assert text.startswith("---\n"), f"{env_name}/README.md missing YAML frontmatter"
    fm_end = text.find("\n---\n", 4)
    assert fm_end > 0, f"{env_name}/README.md frontmatter not closed with '---'"
    fm = text[4:fm_end]
    assert re.search(r"^sdk:\s*docker\s*$", fm, re.MULTILINE), "missing 'sdk: docker'"
    assert re.search(r"^app_port:\s*7860\s*$", fm, re.MULTILINE), "missing 'app_port: 7860'"


@pytest.mark.parametrize("env_name", SPACES)
def test_space_dockerfile_targets_correct_app(env_name: str):
    df = (REPO / "hf_spaces" / env_name / "Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE 7860" in df
    assert "uvicorn" in df
    assert env_name in df  # CMD or ENV references the right env


@pytest.mark.parametrize("env_name", SPACES)
def test_deploy_stages_runnable_dir(tmp_path, env_name: str):
    """Run hf_spaces.deploy as a function (avoiding subprocess on Windows pytest)
    and verify the staged dir contains the expected files.
    """
    from hf_spaces.deploy import stage

    out = tmp_path / "staged"
    stage(env_name, out)

    assert (out / "Dockerfile").is_file()
    assert (out / "README.md").is_file()
    assert (out / "requirements.txt").is_file()
    assert (out / ".dockerignore").is_file()
    assert (out / "core" / "__init__.py").is_file()
    assert (out / "sim" / "__init__.py").is_file()
    assert (out / "envs" / env_name).is_dir()
    assert (out / "envs" / env_name / "server" / "app.py").is_file()
    # Other envs needed for hierarchical / strategist composition must be present too
    if env_name in ("f1_strategist_env", "f1_hierarchical_env"):
        assert (out / "envs" / "f1_driver_env").is_dir()
    if env_name == "f1_hierarchical_env":
        assert (out / "envs" / "f1_strategist_env").is_dir()
