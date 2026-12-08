from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SourceItem:
    source: str
    shard_id: str
    sample_id: str
    caption: str
    video_path: Path
    attribution: dict[str, str]
    start_seconds: float | None = None
    end_seconds: float | None = None
    # All scenes of one FineVideo source must land on the same side of the split.
    split_group: str | None = None


@dataclass(frozen=True)
class ClipSpec:
    sample_id: str
    source: str
    caption: str
    height: int
    width: int
    frames: int
    fps: int
    start_seconds: float
    conditioning: str


@dataclass(frozen=True)
class PackLease:
    pack_id: str
    path: Path
    record_offset: int
    record_count: int
