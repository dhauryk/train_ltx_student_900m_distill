from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import requests
from huggingface_hub import HfApi, get_token, hf_hub_url

from .config import TrainConfig
from .state import StateDB


@dataclass(frozen=True)
class SourceShard:
    source: str
    shard_id: str
    repo_id: str
    revision: str
    remote_path: str
    sha256: str | None


def _token() -> str | None:
    return os.environ.get("HF_TOKEN") or get_token()


def _openvid_shards(config: TrainConfig) -> list[SourceShard]:
    source = config.data.openvid
    api = HfApi(token=_token())
    revision = api.repo_info(
        source.repo_id,
        repo_type="dataset",
        revision=source.revision,
    ).sha
    files = api.list_repo_files(
        source.repo_id,
        repo_type="dataset",
        revision=revision,
    )
    tar_files = sorted(
        path for path in files if path.endswith(".tar") and "train" in path
    )
    manifest_url = hf_hub_url(
        repo_id=source.repo_id,
        filename="manifest.json",
        repo_type="dataset",
        revision=revision,
    )
    headers = {"Authorization": f"Bearer {_token()}"} if _token() else {}
    manifest_response = requests.get(
        manifest_url,
        headers=headers,
        timeout=120,
    )
    manifest_response.raise_for_status()
    manifest = manifest_response.json()
    per_shard = manifest.get("per_shard", {})
    if isinstance(per_shard, dict):
        hashes = {
            Path(name).name: (
                values.get("sha256") if isinstance(values, dict) else values
            )
            for name, values in per_shard.items()
        }
    else:
        hashes = {
            Path(entry.get("name", entry.get("path", ""))).name: entry["sha256"]
            for entry in per_shard
        }
    missing = [path for path in tar_files if Path(path).name not in hashes]
    if missing:
        raise RuntimeError("OpenVid manifest has no SHA-256 for listed shards")
    return [
        SourceShard(
            source="openvid",
            shard_id=Path(path).stem,
            repo_id=source.repo_id,
            revision=revision,
            remote_path=path,
            sha256=hashes.get(Path(path).name),
        )
        for path in tar_files
    ]


def _finevideo_shards(config: TrainConfig) -> list[SourceShard]:
    source = config.data.finevideo
    api = HfApi(token=_token())
    revision = api.repo_info(
        source.repo_id,
        repo_type="dataset",
        revision=source.revision,
    ).sha
    files = api.list_repo_files(
        source.repo_id,
        repo_type="dataset",
        revision=revision,
    )
    parquet_files = sorted(
        path
        for path in files
        if path.startswith("data/") and path.endswith(".parquet")
    )
    return [
        SourceShard(
            source="finevideo",
            shard_id=Path(path).stem,
            repo_id=source.repo_id,
            revision=revision,
            remote_path=path,
            sha256=None,
        )
        for path in parquet_files
    ]


def register_source_catalog(config: TrainConfig, state: StateDB) -> None:
    catalogs = (_openvid_shards(config), _finevideo_shards(config))
    for shards in catalogs:
        if not shards:
            continue
        metadata_key = f"{shards[0].source}_revision"
        frozen_revision = state.get_metadata(metadata_key)
        if frozen_revision is not None and frozen_revision != shards[0].revision:
            raise RuntimeError(
                f"{shards[0].source} revision changed: "
                f"{frozen_revision} -> {shards[0].revision}"
            )
        state.register_shards(
            source=shards[0].source,
            revision=shards[0].revision,
            shards=[
                (shard.shard_id, shard.remote_path, shard.sha256)
                for shard in shards
            ],
        )
        if frozen_revision is None:
            state.set_metadata(metadata_key, shards[0].revision)


def choose_source(config: TrainConfig, state: StateDB) -> str:
    counts = state.get_metadata(
        "source_accepted_counts",
        {"openvid": 0, "finevideo": 0},
    )
    total = sum(counts.values()) + 1
    weight_sum = config.data.openvid.weight + config.data.finevideo.weight
    openvid_target = config.data.openvid.weight / weight_sum
    finevideo_target = config.data.finevideo.weight / weight_sum
    openvid_gap = openvid_target * total - counts["openvid"]
    finevideo_gap = finevideo_target * total - counts["finevideo"]
    source = "openvid" if openvid_gap >= finevideo_gap else "finevideo"
    if state.next_planned_shard(source) is None:
        source = "finevideo" if source == "openvid" else "openvid"
    return source


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_next_shard(
    config: TrainConfig,
    state: StateDB,
) -> tuple[SourceShard, Path]:
    source_name = choose_source(config, state)
    row = state.next_planned_shard(source_name)
    if row is None:
        raise StopIteration("All registered dataset shards were consumed")
    source_config = (
        config.data.openvid if source_name == "openvid" else config.data.finevideo
    )
    shard = SourceShard(
        source=source_name,
        shard_id=row["shard_id"],
        repo_id=source_config.repo_id,
        revision=row["revision"],
        remote_path=row["remote_path"],
        sha256=row["sha256"],
    )
    raw_dir = config.project.workspace / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    suffix = Path(shard.remote_path).suffix
    target = raw_dir / f"{shard.source}-{shard.shard_id}{suffix}"
    partial = target.with_suffix(target.suffix + ".partial")
    state.set_shard_status(shard.source, shard.shard_id, "downloading", partial)
    url = hf_hub_url(
        repo_id=shard.repo_id,
        filename=shard.remote_path,
        repo_type="dataset",
        revision=shard.revision,
    )
    headers = {"Authorization": f"Bearer {_token()}"} if _token() else {}
    with requests.get(url, headers=headers, stream=True, timeout=120) as response:
        response.raise_for_status()
        limit = config.project.raw_staging_gb * 1024**3
        expected = int(response.headers.get("Content-Length") or 0)
        if expected > limit:
            raise RuntimeError(f"{shard.shard_id} exceeds the configured raw staging budget")
        ensure_disk_budget(config, expected)
        written = 0
        with partial.open("wb") as handle:
            for chunk in response.iter_content(8 * 1024 * 1024):
                if chunk:
                    written += len(chunk)
                    if written > limit:
                        raise RuntimeError(f"{shard.shard_id} exceeds the configured raw staging budget")
                    if written > expected:
                        ensure_disk_budget(config, len(chunk))
                    handle.write(chunk)
    local_hash = _sha256(partial)
    if shard.sha256 is not None and local_hash != shard.sha256:
        partial.unlink(missing_ok=True)
        state.set_shard_status(
            shard.source,
            shard.shard_id,
            "failed",
            error="SHA-256 mismatch",
        )
        raise RuntimeError(f"SHA-256 mismatch for {shard.shard_id}")
    partial.replace(target)
    state.set_shard_status(shard.source, shard.shard_id, "verified", target)
    return shard, target


def ensure_disk_budget(config: TrainConfig, required_bytes: int = 0) -> None:
    # Docker's /app/workspace may not be on the filesystem of /app.
    usage = shutil.disk_usage(config.project.workspace)
    reserve = config.project.reserve_gb * 1024**3
    if usage.free - required_bytes < reserve:
        raise RuntimeError(
            f"Only {usage.free / 1024**3:.1f} GiB free on the workspace volume; "
            f"{config.project.reserve_gb} GiB reserve is required"
        )
