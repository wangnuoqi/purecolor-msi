#!/usr/bin/env python3
"""Collect filesystem evidence for a reproducible ML experiment handoff."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Iterable


def _relative_files(root: Path, repo_root: Path) -> list[str]:
    if not root.exists():
        return []
    return [str(path.relative_to(repo_root)) for path in sorted(root.rglob("*")) if path.is_file()]


def _matching_files(root: Path, repo_root: Path, experiment_name: str) -> list[str]:
    if not root.exists():
        return []
    return [
        str(path.relative_to(repo_root))
        for path in sorted(root.rglob("*"))
        if path.is_file() and experiment_name.lower() in str(path.relative_to(root)).lower()
    ]


def _git_status(repo_root: Path) -> list[str]:
    try:
        completed = subprocess.run(
            ["git", "status", "--short"], cwd=repo_root, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
        )
    except OSError:
        return ["git unavailable"]
    if completed.returncode != 0:
        return ["not a git repository or git status failed"]
    return completed.stdout.splitlines() or ["clean"]


def _history_tail(repo_root: Path, files: Iterable[str]) -> list[str]:
    lines: list[str] = []
    for relative in files:
        if not relative.endswith("history.json"):
            continue
        try:
            payload = json.loads((repo_root / relative).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            lines.append(f"{relative}: unreadable ({error})")
            continue
        if isinstance(payload, list) and payload:
            lines.append(f"{relative}: last={json.dumps(payload[-1], ensure_ascii=True)}")
        else:
            lines.append(f"{relative}: empty or non-list history")
    return lines or ["no matching history.json found"]


def _section(title: str, entries: Iterable[str]) -> list[str]:
    values = list(entries)
    return [f"## {title}", *(f"- `{value}`" for value in values or ["missing"]), ""]


def collect_state(repo_root: Path, experiment_name: str) -> str:
    """Return a Markdown evidence report without inferring experiment quality."""
    repo_root = repo_root.resolve()
    experiment_files = _relative_files(repo_root / "experiments" / experiment_name, repo_root)
    model_files = _matching_files(repo_root / "models", repo_root, experiment_name)
    output_files = _matching_files(repo_root / "awb-output", repo_root, experiment_name)

    lines = [
        "# Experiment Handoff Evidence",
        "",
        f"- Repository: `{repo_root}`",
        f"- Experiment selector: `{experiment_name}`",
        "- This report lists observed artifacts only; it does not infer metrics or completion.",
        "",
    ]
    lines += _section("Git Status", _git_status(repo_root))
    lines += _section("Experiment Files", experiment_files)
    lines += _section("Matching Model Files", model_files)
    lines += _section("Matching Output Files", output_files)
    lines += _section("History Tail", _history_tail(repo_root, [*model_files, *output_files]))
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = collect_state(args.repo_root, args.experiment)
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
