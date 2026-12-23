"""Replace the Hub workspace snapshot after validation."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

from huggingface_hub import HfApi, get_token

from .config import TrainConfig
from .state import StateDB

_SKIP_DIRS = {".hf_upload", ".locks", "__pycache__", "xet", "staging"}
_SKIP_FILE_NAMES = {"token", "stored_tokens", "token.json"}
_SKIP_SUFFIXES = {".tmp", ".partial"}
_STAGE_NAME = ".hf_upload"
_STATUS_NAME = "backup.json"
_ATTEMPTS = 3
_RATE_LIMIT_ATTEMPTS = 6
_RATE_LIMIT_WAIT = 3660


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or get_token()


def _status_path(config: TrainConfig) -> Path:
    return config.project.workspace / "logs" / _STATUS_NAME


def last_backup_step(config: TrainConfig) -> int | None:
    path = _status_path(config)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    step = payload.get("step")
    return step if type(step) is int else None


def _write_status(config: TrainConfig, step: int) -> None:
    path = _status_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    payload = {"step": step, "repo_id": config.backup.repo_id}
    temporary.write_text(json.dumps(payload) + "\n")
    temporary.replace(path)


def _skip_file(relative: Path) -> bool:
    if relative.name in _SKIP_FILE_NAMES:
        return True
    if relative.suffix in _SKIP_SUFFIXES:
        return True
    return any(part in _SKIP_DIRS for part in relative.parts)


def iter_workspace_files(workspace: Path) -> list[Path]:
    files = []
    for dirpath, dirnames, filenames in os.walk(workspace):
        dirnames[:] = [name for name in dirnames if name not in _SKIP_DIRS]
        folder = Path(dirpath)
        for name in filenames:
            relative = (folder / name).relative_to(workspace)
            if not _skip_file(relative):
                files.append(relative)
    return sorted(files)


def _ignore_patterns() -> list[str]:
    return [
        f"{_STAGE_NAME}/**",
        f"{_STAGE_NAME}/*",
        ".locks/**",
        "cache/.locks/**",
        "cache/xet/**",
        "cache/xet/*",
        "**/staging/**",
        "**/__pycache__/**",
        "**/token",
        "**/stored_tokens",
        "**/token.json",
        "**/*.tmp",
        "**/*.partial",
    ]


def _require_write_access(api: HfApi, config: TrainConfig) -> None:
    if not _token():
        raise RuntimeError(
            "Workspace backup needs a Hugging Face token with write access. "
            "Run `hf auth login` or set HF_TOKEN."
        )
    api.whoami()
    api.auth_check(config.backup.repo_id, repo_type=config.backup.repo_type)


def _is_rate_limited(error: BaseException) -> bool:
    text = str(error).lower()
    return "429" in text or "too many requests" in text or "rate limit" in text


def _rate_limit_wait(error: BaseException) -> int:
    text = str(error).lower()
    match = re.search(
        r"retry this action in (?:about )?(\d+)\s*(second|seconds|minute|minutes|hour|hours)",
        text,
    )
    if match:
        amount = int(match.group(1))
        unit = match.group(2)
        if unit.startswith("hour"):
            return amount * 3600 + 60
        if unit.startswith("minute"):
            return amount * 60 + 30
        return amount + 5
    return _RATE_LIMIT_WAIT


def _upload_folder(api: HfApi, config: TrainConfig, step: int) -> list[str]:
    workspace = config.project.workspace
    uploaded = [path.as_posix() for path in iter_workspace_files(workspace)]
    api.upload_folder(
        repo_id=config.backup.repo_id,
        folder_path=workspace,
        path_in_repo=config.backup.path_in_repo,
        repo_type=config.backup.repo_type,
        ignore_patterns=_ignore_patterns(),
        delete_patterns=["*"],
        commit_message=f"Replace workspace at step {step}",
    )
    return uploaded


def _squash_history(api: HfApi, config: TrainConfig, step: int) -> None:
    api.super_squash_history(
        config.backup.repo_id,
        repo_type=config.backup.repo_type,
        commit_message=f"Keep workspace at step {step}",
    )


def _publish(api: HfApi, config: TrainConfig, step: int) -> None:
    leftover = config.project.workspace / _STAGE_NAME
    if leftover.exists():
        shutil.rmtree(leftover, ignore_errors=True)
    # One folder commit. upload_large_folder splits the snapshot into many
    # commits and exhausts the Hub limit of 128 commits per hour.
    _upload_folder(api, config, step)
    try:
        _squash_history(api, config, step)
    except Exception as error:  # noqa: BLE001 — Hub squash is best-effort after a complete tree.
        print(f"backup: history squash failed: {error}", flush=True)


def backup_workspace(
    config: TrainConfig,
    state: StateDB,
    step: int,
    *,
    api: HfApi | None = None,
    force: bool = False,
) -> bool:
    if not config.backup.enabled:
        return False
    if not force and last_backup_step(config) == step:
        return False
    state.checkpoint_wal()
    hub = api or HfApi(token=_token())
    last_error: Exception | None = None
    attempt = 0
    rate_waits = 0
    while attempt < _ATTEMPTS:
        try:
            _require_write_access(hub, config)
            print(
                f"backup: uploading workspace to {config.backup.repo_id} at step {step}",
                flush=True,
            )
            _publish(hub, config, step)
            _write_status(config, step)
            print(f"backup: workspace replaced at step {step}", flush=True)
            return True
        except Exception as error:  # noqa: BLE001 — retry Hub and filesystem failures.
            last_error = error
            if _is_rate_limited(error) and rate_waits < _RATE_LIMIT_ATTEMPTS:
                rate_waits += 1
                wait = _rate_limit_wait(error)
                print(
                    f"backup: Hub commit rate limit, waiting {wait}s "
                    f"({rate_waits}/{_RATE_LIMIT_ATTEMPTS})",
                    flush=True,
                )
                time.sleep(wait)
                continue
            attempt += 1
            print(f"backup: attempt {attempt}/{_ATTEMPTS} failed: {error}", flush=True)
            if attempt < _ATTEMPTS:
                time.sleep(min(30, 5 * attempt))
    raise RuntimeError(f"Workspace backup failed at step {step}") from last_error


def retry_workspace_backup(config: TrainConfig, state: StateDB, step: int) -> bool:
    if not config.backup.enabled or step <= 0:
        return False
    if last_backup_step(config) == step:
        return False
    return backup_workspace(config, state, step, force=True)
