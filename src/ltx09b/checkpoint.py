from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from diffusers import LTXVideoTransformer3DModel


_STEP_GLOB = "step_" + "[0-9]" * 9
_FORMAT_VERSION = 2


@dataclass
class TrainingCursor:
    update: int = 0
    microbatch: int = 0
    pack_id: str | None = None
    record_offset: int = 0
    phase: str = "repair"


@dataclass
class LoadedCheckpoint:
    cursor: TrainingCursor
    path: Path
    payload: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _fsync_tree(root: Path) -> None:
    for folder, _, names in os.walk(root, topdown=False):
        for name in names:
            # Windows requires a writable descriptor for fsync.
            with (Path(folder) / name).open("rb+") as handle:
                os.fsync(handle.fileno())
        _fsync_directory(Path(folder))


def _runtime_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "numpy": np.__version__,
    }
    packages = ("torchvision", "diffusers", "transformers", "accelerate", "datasets", "safetensors")
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _data_files(root: Path) -> dict[str, Path]:
    return {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file() and path not in (root / "COMMITTED", root / "hashes.json")
    }


def _check_pack_cursor(pack_id: str | None, record_offset: int) -> None:
    if pack_id is not None and not isinstance(pack_id, str):
        raise ValueError("Invalid checkpoint pack_id")
    if type(record_offset) is not int or record_offset < 0:
        raise ValueError("Invalid checkpoint record_offset")


class CheckpointManager:
    def __init__(
        self, root: Path, config_digest: str, keep: int = 2, *, read_only: bool = False
    ):
        if keep < 1:
            raise ValueError("keep must be at least one")
        self.root = root
        self.config_digest = config_digest
        self.keep = keep
        self.read_only = read_only
        if not read_only:
            self.root.mkdir(parents=True, exist_ok=True)
            self._recover_transactions()

    def _directories(self, suffix: str = "") -> list[Path]:
        return sorted(p for p in self.root.glob(_STEP_GLOB + suffix) if p.is_dir())

    def _recover_transactions(self) -> None:
        for path in self._directories(".tmp"):
            shutil.rmtree(path)
        (self.root / "LATEST.tmp").unlink(missing_ok=True)
        for backup in self._directories(".old"):
            target = backup.with_suffix("")
            if not target.exists():
                backup.replace(target)
            elif self._valid(target):
                shutil.rmtree(backup)
            elif self._valid(backup):
                shutil.rmtree(target)
                backup.replace(target)
            # If neither is readable for this run, don't guess. Eviction may
            # discard them only after verifying a separate resume point.

    def committed(self) -> list[Path]:
        return [path for path in self._directories() if (path / "COMMITTED").is_file()]

    def latest(self) -> Path | None:
        for path in reversed(self.committed()):
            if self._valid(path):
                return path
        return None

    def _metadata(self, path: Path) -> tuple[dict, dict]:
        raw = (path / "COMMITTED").read_bytes()
        marker = json.loads(raw)
        if not isinstance(marker, dict) or marker.get("config_digest") != self.config_digest:
            raise ValueError("Wrong checkpoint config digest")
        fmt = marker.get("format_version", 1)
        if type(fmt) is not int or fmt not in (1, _FORMAT_VERSION):
            raise ValueError("Unsupported checkpoint format")
        if fmt != 1 or "step" in marker:
            step = marker.get("step")
            if type(step) is not int or f"step_{step:09d}" != path.stem:
                raise ValueError("Checkpoint step does not match directory")
        hashes = json.loads((path / "hashes.json").read_bytes())
        if not isinstance(hashes, dict):
            raise ValueError("Invalid checkpoint manifest")
        # Older Windows writers used native path separators.
        hashes = {name.replace("\\", "/"): digest for name, digest in hashes.items()}
        if "training.pt" not in hashes or not any(name.startswith("student/") for name in hashes):
            raise ValueError("Incomplete checkpoint manifest")
        if fmt == _FORMAT_VERSION:
            if hashes.pop("COMMITTED", None) != hashlib.sha256(raw).hexdigest():
                raise ValueError("Damaged checkpoint marker")
            _check_pack_cursor(marker["pack_id"], marker["record_offset"])
        return marker, hashes

    def _valid(self, path: Path) -> bool:
        try:
            _, hashes = self._metadata(path)
            files = _data_files(path)
            return files.keys() == hashes.keys() and all(
                _sha256(file) == hashes[name] for name, file in files.items()
            )
        except (OSError, ValueError, KeyError):
            return False

    def _reserve_slot(self, target: Path) -> None:
        checkpoints = self._directories()
        unresolved = self._directories(".old")
        # keep=1 still needs a rollback copy until the new generation commits.
        evictions = max(0, len(checkpoints) + 1 - max(2, self.keep))
        if not evictions and not unresolved:
            return

        # Before destroying an alternative, verify the copy we intend to
        # keep. A previously verified checkpoint may since have been damaged.
        # Prefer a distinct step so same-step publication keeps a fallback.
        candidates = [p for p in reversed(checkpoints) if p != target]
        if target in checkpoints:
            candidates.append(target)
        anchor = next((p for p in candidates if self._valid(p)), None)
        if anchor is None:
            raise RuntimeError("Cannot evict checkpoints: no verified rollback checkpoint")
        for backup in unresolved:
            shutil.rmtree(backup)
        victims = sorted((p for p in checkpoints if p != anchor), key=lambda p: (p != target, p))
        for path in victims[:evictions]:
            shutil.rmtree(path)

    def save(
        self,
        student: LTXVideoTransformer3DModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        cursor: TrainingCursor,
        dataset_state: dict,
        *,
        ema: torch.nn.Module | None = None,
    ) -> Path:
        if self.read_only:
            raise PermissionError("Cannot save with a read-only checkpoint manager")
        cursor_state = asdict(cursor)
        step = cursor_state["update"]
        if type(step) is not int or not 0 <= step <= 999_999_999:
            raise ValueError("Invalid checkpoint step")
        _check_pack_cursor(cursor_state["pack_id"], cursor_state["record_offset"])

        target = self.root / f"step_{step:09d}"
        temporary = target.with_suffix(".tmp")
        backup = target.with_suffix(".old")
        self._recover_transactions()
        self._reserve_slot(target)
        temporary.mkdir()
        try:
            self._write_generation(
                temporary, student, optimizer, scheduler, scaler, cursor_state, dataset_state, ema
            )
            replacing = target.exists()
            if replacing:
                target.replace(backup)
            try:
                if replacing:
                    _fsync_directory(self.root)
                temporary.replace(target)  # Publication point; LATEST is only a hint.
            except BaseException:
                if replacing and not target.exists():
                    backup.replace(target)
                    _fsync_directory(self.root)
                raise
            _fsync_directory(self.root)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)

        if backup.exists():
            shutil.rmtree(backup)
        if self.keep == 1:
            for path in self._directories():
                if path != target:
                    shutil.rmtree(path)
        latest_tmp = self.root / "LATEST.tmp"
        try:
            latest_tmp.write_text(target.name, encoding="utf-8")
            latest_tmp.replace(self.root / "LATEST")
        finally:
            latest_tmp.unlink(missing_ok=True)
        return target

    def _write_generation(
        self,
        temporary: Path,
        student: LTXVideoTransformer3DModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        cursor: dict,
        dataset_state: dict,
        ema: torch.nn.Module | None,
    ) -> None:
        student.save_pretrained(
            temporary / "student",
            safe_serialization=True,
        )
        versions = _runtime_versions()
        payload = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "cursor": cursor,
            "dataset_state": dataset_state,
            "config_digest": self.config_digest,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
            "versions": versions,
        }
        if ema is not None:
            # The FP32 average belongs to the same optimizer boundary and
            # integrity manifest as the live student, never to a separate run.
            payload["ema"] = ema.state_dict()
        torch.save(payload, temporary / "training.pt")
        files = _data_files(temporary)
        if "training.pt" not in files or not any(name.startswith("student/") for name in files):
            raise RuntimeError("Checkpoint is missing model or training state")
        hashes = {name: _sha256(path) for name, path in files.items()}
        marker = {
            "format_version": _FORMAT_VERSION,
            "step": cursor["update"],
            "pack_id": cursor["pack_id"],
            "record_offset": cursor["record_offset"],
            "config_digest": self.config_digest,
            "versions": versions,
        }
        raw = json.dumps(marker, indent=2).encode("utf-8")
        hashes["COMMITTED"] = hashlib.sha256(raw).hexdigest()
        (temporary / "hashes.json").write_text(
            json.dumps(hashes, indent=2),
            encoding="utf-8",
        )
        (temporary / "COMMITTED").write_bytes(raw)
        _fsync_tree(temporary)

    def _retention_markers(self) -> Iterator[dict | None]:
        for path in self.committed():
            try:
                marker, _ = self._metadata(path)
            except (OSError, ValueError, KeyError):
                yield None
            else:
                # Legacy markers do not identify their active pack. Don't
                # deserialize training.pt to guess; block GC until they rotate out.
                yield marker if marker.get("format_version") == _FORMAT_VERSION else None

    def referenced_pack_ids(self) -> set[str]:
        """Known active packs; apply the oldest_retained_step cutoff as well."""
        return {
            marker["pack_id"]
            for marker in self._retention_markers()
            if marker is not None and marker["pack_id"] is not None
        }

    def oldest_retained_step(self) -> int:
        """Safe reclamation cutoff, or -1 if any retained cursor is unknown."""
        return min(
            (marker["step"] if marker is not None else -1 for marker in self._retention_markers()),
            default=0,
        )

    def load(
        self,
        student: LTXVideoTransformer3DModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler,
        device: torch.device,
        *,
        ema: torch.nn.Module | None = None,
    ) -> LoadedCheckpoint | None:
        path = self.latest()
        if path is None:
            return None
        restored = student.__class__.from_pretrained(
            path / "student",
            torch_dtype=torch.float32,
            local_files_only=True,
        )
        student.load_state_dict(restored.state_dict())
        del restored
        payload = torch.load(
            path / "training.pt",
            map_location="cpu",
            weights_only=False,
        )
        if payload["config_digest"] != self.config_digest:
            raise RuntimeError("Checkpoint config does not match this run")
        if ema is not None:
            if "ema" not in payload:
                raise RuntimeError("Checkpoint is missing EMA weights for this run")
            ema.load_state_dict(payload.pop("ema"))
        optimizer.load_state_dict(payload["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        scheduler.load_state_dict(payload["scheduler"])
        scaler.load_state_dict(payload["scaler"])
        random.setstate(payload["python_rng"])
        np.random.set_state(payload["numpy_rng"])
        torch.set_rng_state(payload["torch_rng"])
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
        return LoadedCheckpoint(
            cursor=TrainingCursor(**payload["cursor"]),
            path=path,
            payload=payload,
        )
