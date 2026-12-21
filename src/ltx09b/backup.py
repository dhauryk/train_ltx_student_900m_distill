"""Replace the Hub workspace snapshot after validation."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from huggingface_hub import CommitOperationDelete, HfApi, get_token

from .config import TrainConfig
from .state import StateDB

_SKIP_DIRS = {".hf_upload", ".locks", "__pycache__"}
_SKIP_FILE_NAMES = {"token", "stored_tokens", "token.json"}
_SKIP_SUFFIXES = {".tmp", ".partial"}
_STAGE_NAME = ".hf_upload"
_STATUS_NAME = "backup.json"
_DELETE_BATCH = 100
_ATTEMPTS = 3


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


def _stage_workspace(workspace: Path, path_in_repo: str) -> tuple[Path, list[str]]:
    stage = workspace / _STAGE_NAME
    if stage.exists():
        shutil.rmtree(stage)
    destination = stage / path_in_repo
    uploaded = []
    try:
        for relative in iter_workspace_files(workspace):
            source = workspace / relative
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
            uploaded.append(relative.as_posix())
    except OSError:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return stage, uploaded


def _ignore_patterns() -> list[str]:
    return [
        f"{_STAGE_NAME}/**",
        f"{_STAGE_NAME}/*",
        ".locks/**",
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


def _upload_staged(api: HfApi, config: TrainConfig, stage: Path) -> None:
    api.upload_large_folder(
        repo_id=config.backup.repo_id,
        folder_path=stage,
        repo_type=config.backup.repo_type,
        ignore_patterns=[".cache/**", "**/.cache/**"],
        print_report=True,
        print_report_every=60,
    )


def _upload_direct(api: HfApi, config: TrainConfig) -> list[str]:
    workspace = config.project.workspace
    uploaded = [path.as_posix() for path in iter_workspace_files(workspace)]
    api.upload_folder(
        repo_id=config.backup.repo_id,
        folder_path=workspace,
        path_in_repo=config.backup.path_in_repo,
        repo_type=config.backup.repo_type,
        ignore_patterns=_ignore_patterns(),
        commit_message="Upload workspace snapshot",
    )
    return uploaded


def _delete_stale(api: HfApi, config: TrainConfig, uploaded: list[str]) -> None:
    prefix = config.backup.path_in_repo.rstrip("/") + "/"
    wanted = {prefix + name for name in uploaded}
    remote = api.list_repo_files(config.backup.repo_id, repo_type=config.backup.repo_type)
    stale = [path for path in remote if path.startswith(prefix) and path not in wanted]
    for offset in range(0, len(stale), _DELETE_BATCH):
        batch = stale[offset:offset + _DELETE_BATCH]
        api.create_commit(
            repo_id=config.backup.repo_id,
            repo_type=config.backup.repo_type,
            operations=[CommitOperationDelete(path_in_repo=path) for path in batch],
            commit_message="Delete previous workspace files",
        )


def _squash_history(api: HfApi, config: TrainConfig, step: int) -> None:
    api.super_squash_history(
        config.backup.repo_id,
        repo_type=config.backup.repo_type,
        commit_message=f"Keep workspace at step {step}",
    )


def _publish(api: HfApi, config: TrainConfig, step: int) -> None:
    workspace = config.project.workspace
    stage = None
    try:
        try:
            stage, uploaded = _stage_workspace(workspace, config.backup.path_in_repo)
        except OSError:
            uploaded = _upload_direct(api, config)
        else:
            _upload_staged(api, config, stage)
        _delete_stale(api, config, uploaded)
        try:
            _squash_history(api, config, step)
        except Exception as error:  # noqa: BLE001 — Hub squash is best-effort after a complete tree.
            print(f"backup: history squash failed: {error}", flush=True)
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        leftover = workspace / _STAGE_NAME
        if leftover.exists():
            shutil.rmtree(leftover, ignore_errors=True)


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
    for attempt in range(1, _ATTEMPTS + 1):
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
