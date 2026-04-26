"""Stage one of the three Hugging Face Spaces from this repo, ready to push.

Usage:
    python -m hf_spaces.deploy --env f1_hierarchical_env --out /tmp/hf_hier
    cd /tmp/hf_hier
    git init && git add -A && git commit -m "init"
    huggingface-cli login
    huggingface-cli repo create <space-name> --type space --space_sdk docker
    git remote add origin https://huggingface.co/spaces/<your-username>/<space-name>
    git push -u origin main

This avoids pushing the whole monorepo (with `runs/`, `data/`, etc.) to HF;
it copies just the files the Space needs and writes them into a fresh dir.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

TOPLEVEL_FILES_TO_COPY: list[str] = []  # README + Dockerfile come from hf_spaces/<env>/

DIRS_TO_COPY = ["core", "sim", "envs"]


def stage(env_name: str, out_dir: Path) -> None:
    src = REPO / "hf_spaces" / env_name
    if not src.is_dir():
        raise SystemExit(f"unknown env: {env_name}")

    if out_dir.exists():
        if any(out_dir.iterdir()):
            raise SystemExit(f"out dir is not empty: {out_dir}")
    else:
        out_dir.mkdir(parents=True)

    # Copy Space-specific files (README, Dockerfile, requirements, .dockerignore)
    for f in src.iterdir():
        shutil.copy2(f, out_dir / f.name)

    # Copy source dirs
    for d in DIRS_TO_COPY:
        shutil.copytree(REPO / d, out_dir / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    print(f"[deploy] staged {env_name} into {out_dir}")
    print(f"[deploy] files: {sum(1 for _ in out_dir.rglob('*') if _.is_file())}")
    print(f"\nNext steps:")
    print(f"  cd {out_dir}")
    print(f"  git init -b main && git add -A && git commit -m 'init {env_name}'")
    print(f"  huggingface-cli login")
    print(f"  huggingface-cli repo create {env_name} --type space --space_sdk docker -y")
    print(f"  git remote add origin https://huggingface.co/spaces/<your-username>/{env_name}")
    print(f"  git push -u origin main")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True,
                    choices=["f1_driver_env", "f1_strategist_env", "f1_hierarchical_env"])
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    stage(args.env, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
