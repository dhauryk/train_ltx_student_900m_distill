from __future__ import annotations

import hashlib
import json
import math
import shutil
import tarfile
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Iterator

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from .config import Bucket
from .sources import SourceShard
from .types import SourceItem


class InvalidClip(ValueError):
    """A source cannot supply the requested view (not an encoder or I/O failure)."""


MEDIA_ERRORS = (
    InvalidClip,
    av.error.InvalidDataError,
    av.error.EOFError,
    av.error.DecoderNotFoundError,
)


def _stable_unit_interval(value: str) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return (int.from_bytes(digest[:8], "big") >> 11) / 2**53


def _caption(metadata: object) -> str:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return metadata.strip()
        if isinstance(metadata, str):
            return metadata.strip()
    if isinstance(metadata, dict):
        for key in (
            "caption",
            "video_caption",
            "text",
            "description",
            "scene_description",
            "title",
        ):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        for value in metadata.values():
            if isinstance(value, (dict, list)):
                result = _caption(value)
                if result:
                    return result
    if isinstance(metadata, list):
        for value in metadata:
            result = _caption(value)
            if result:
                return result
    return ""


def _finevideo_caption(metadata: object) -> str:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return metadata
    if not isinstance(metadata, dict):
        return ""
    content = metadata.get("content_metadata", {})
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            content = {}
    if isinstance(content, dict):
        for key in ("description", "summary", "title"):
            value = content.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    for key in ("description", "summary", "title"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _seconds(timestamp: str) -> float:
    hours, minutes, seconds = timestamp.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _finevideo_scenes(
    metadata: object, sample_id: str
) -> list[tuple[int, dict, float, float]]:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except json.JSONDecodeError:
            return []
    if not isinstance(metadata, dict):
        return []
    content = metadata.get("content_metadata", {})
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except json.JSONDecodeError:
            return []
    scenes = content.get("scenes", []) if isinstance(content, dict) else []
    if not isinstance(scenes, list):
        return []
    usable = []
    for index, scene in enumerate(scenes):
        if not isinstance(scene, dict):
            continue
        stamps = scene.get("timestamps")
        if not isinstance(stamps, dict):
            continue
        try:
            start = _seconds(stamps["start_timestamp"])
            end = _seconds(stamps["end_timestamp"])
        except (KeyError, AttributeError, TypeError, ValueError):
            continue
        if math.isfinite(end) and 0 <= start < end:
            usable.append((index, scene, start, end))
    if not usable:
        return []
    offset = int(_stable_unit_interval(sample_id + ":scene") * len(usable))
    return [usable[(offset + i) % len(usable)] for i in range(min(2, len(usable)))]


def iter_openvid_items(
    shard: SourceShard,
    path: Path,
    temp_dir: Path,
) -> Iterator[SourceItem]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "r") as archive:
        members = {
            (Path(member.name).stem, Path(member.name).suffix): member
            for member in archive.getmembers()
            if member.isfile()
        }
        keys = sorted(
            key
            for key, suffix in members
            if suffix == ".mp4"
        )
        for key in keys:
            video_member = members[(key, ".mp4")]
            json_member = members.get((key, ".json"))
            video_path = temp_dir / f"{shard.shard_id}-{key}.mp4"
            with archive.extractfile(video_member) as source, video_path.open("wb") as target:
                shutil.copyfileobj(source, target)
            metadata = {}
            if json_member is not None:
                with archive.extractfile(json_member) as handle:
                    try:
                        metadata = json.load(handle)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        pass  # The video can still supply an unconditional view.
            try:
                upstream = metadata.get("source") if isinstance(metadata, dict) else None
                yield SourceItem(
                    source="openvid",
                    shard_id=shard.shard_id,
                    sample_id=f"openvid:{shard.shard_id}:{key}",
                    caption=_caption(metadata),
                    video_path=video_path,
                    attribution={"upstream": str(upstream or "OpenVid-1M")},
                )
            finally:
                video_path.unlink(missing_ok=True)


def iter_finevideo_items(
    shard: SourceShard,
    path: Path,
    temp_dir: Path,
) -> Iterator[SourceItem]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    parquet = pq.ParquetFile(path)
    columns = [
        name
        for name in ("mp4", "json")
        if name in parquet.schema_arrow.names
    ]
    row_index = 0
    for batch in parquet.iter_batches(batch_size=1, columns=columns):
        row = batch.to_pylist()[0]
        video_bytes = row["mp4"]
        metadata = row.get("json", {})
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                pass
        video_path = temp_dir / f"{shard.shard_id}-{row_index:05d}.mp4"
        video_path.write_bytes(video_bytes)
        sample_id = f"finevideo:{shard.shard_id}:{row_index}"
        row_index += 1
        try:
            youtube_id = metadata.get("youtube_id") if isinstance(metadata, dict) else None
            split_group = f"finevideo:youtube:{youtube_id}" if youtube_id else sample_id
            video_caption = _finevideo_caption(metadata)
            scenes = _finevideo_scenes(metadata, sample_id) or [(0, {}, None, None)]
            for scene_index, scene, start_seconds, end_seconds in scenes:
                activities = scene.get("activities")
                descriptions = [
                    activity["description"].strip()
                    for activity in (activities if isinstance(activities, list) else [])
                    if isinstance(activity, dict) and isinstance(activity.get("description"), str)
                ]
                title = scene.get("title")
                caption = " ".join(filter(None, descriptions)) or (
                    title.strip() if isinstance(title, str) else ""
                ) or video_caption
                yield SourceItem(
                    source="finevideo",
                    shard_id=shard.shard_id,
                    sample_id=f"{sample_id}:scene:{scene_index}",
                    caption=caption,
                    video_path=video_path,
                    attribution={"upstream": "FineVideo / YouTube Commons CC-BY"},
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    split_group=split_group,
                )
        finally:
            video_path.unlink(missing_ok=True)


def iter_source_items(
    shard: SourceShard,
    path: Path,
    temp_dir: Path,
) -> Iterator[SourceItem]:
    if shard.source == "openvid":
        yield from iter_openvid_items(shard, path, temp_dir)
    else:
        yield from iter_finevideo_items(shard, path, temp_dir)


_TIME_EPS = 1e-6


@dataclass(frozen=True)
class VideoWindow:
    start: float
    last: float  # Last sample time, not the exclusive end of the stream.
    aspect_ratio: float
    pixel_aspect: float
    rotation: int = 0


def _video_stream(container):
    if not container.streams.video:
        raise InvalidClip("Source has no video stream")
    return container.streams.video[0]


def _frame_interval(stream) -> float | None:
    rate = stream.average_rate or stream.guessed_rate
    return 1 / float(rate) if rate and rate > 0 else None


def _timed_frames(container, stream, start: float):
    """Source-relative presentation times. Never invent frames beyond decoder EOF."""
    time_base = stream.time_base
    origin = stream.start_time
    origin_seconds = float(origin * time_base) if time_base and origin is not None else None
    seek = start > 0 and time_base and stream.start_time is not None
    if seek:
        container.seek(origin + int(start / time_base), stream=stream, backward=True)
    interval = _frame_interval(stream)
    previous = None
    for frame in container.decode(stream):
        frame_base = frame.time_base or time_base
        if frame.pts is not None and frame_base:
            absolute = float(frame.pts * frame_base)
            if origin_seconds is None:
                # Without a stream start_time we decode from the beginning. Its
                # first PTS need not be zero (e.g. cut elementary streams).
                origin_seconds = absolute - (previous + (interval or 0) if previous is not None else 0)
            timestamp = absolute - origin_seconds
        elif previous is not None and interval is not None:
            timestamp = previous + interval
        elif previous is None and not seek:
            timestamp = 0.0  # A single real frame is already sufficient for an image.
        else:
            raise InvalidClip("Cannot locate decoded frames on the video timeline")
        if previous is not None and timestamp < previous - _TIME_EPS:
            raise InvalidClip("Non-monotonic presentation timestamps")
        previous = timestamp
        yield timestamp, frame


def probe_video(
    path: Path,
    start_seconds: float | None,
    end_seconds: float | None,
    max_span: float,
) -> VideoWindow:
    """Bound the scene by the video stream, not by an audio/container duration."""
    start = 0.0 if start_seconds is None else start_seconds
    if not math.isfinite(start) or start < 0 or (
        end_seconds is not None and (not math.isfinite(end_seconds) or end_seconds <= start)
    ):
        raise InvalidClip("Invalid scene bounds")
    with av.open(str(path)) as container:
        stream = _video_stream(container)
        timed = _timed_frames(container, stream, start)
        first = next(timed, None)
        if first is None:
            raise InvalidClip("No decoded frames in the scene")
        frame = first[1]
        pixel_aspect = float(stream.sample_aspect_ratio or 1)
        if pixel_aspect <= 0:
            pixel_aspect = 1.0
        aspect_ratio = frame.width * pixel_aspect / frame.height
        rotation = frame.rotation % 360
        if rotation in (90, 270):
            aspect_ratio, pixel_aspect = 1 / aspect_ratio, 1 / pixel_aspect
        interval = _frame_interval(stream)
        if stream.duration and stream.duration > 0 and stream.time_base:
            last = max(0.0, float(stream.duration * stream.time_base) - (interval or 0.0))
        elif stream.frames and stream.frames > 0 and interval is not None:
            last = (stream.frames - 1) * interval
        else:
            # Missing/unknown duration: inspect only enough timestamps to fit the
            # longest requested bucket. No RGB materialization or full-file scan.
            last = None
            for timestamp, _ in chain((first,), timed):
                if end_seconds is not None and timestamp >= end_seconds:
                    break
                if timestamp + _TIME_EPS < start:
                    continue
                last = timestamp
                if timestamp + _TIME_EPS >= start + max_span:
                    break
            if last is None:
                raise InvalidClip("No decoded frames in the scene")
        if last + _TIME_EPS < start:
            raise InvalidClip("Scene starts past the end of the video")
        if end_seconds is not None:
            # Last nominal frame *inside* the half-open scene. Never subtract
            # an entire extra frame from an unaligned but valid scene ending.
            scene_last = end_seconds - _TIME_EPS
            if interval is not None:
                scene_last = math.floor((end_seconds - _TIME_EPS) / interval) * interval
            last = min(last, max(start, scene_last))
        return VideoWindow(start, last, aspect_ratio, pixel_aspect, rotation)


def _center_crop(
    frame: Image.Image, width: int, height: int, pixel_aspect: float = 1.0
) -> Image.Image:
    source_ratio = frame.width * pixel_aspect / frame.height
    target_ratio = width / height
    if source_ratio > target_ratio:
        crop_width = max(1, round(frame.height * target_ratio / pixel_aspect))
        left = (frame.width - crop_width) // 2
        frame = frame.crop((left, 0, left + crop_width, frame.height))
    else:
        crop_height = max(1, round(frame.width * pixel_aspect / target_ratio))
        top = (frame.height - crop_height) // 2
        frame = frame.crop((0, top, frame.width, top + crop_height))
    return frame.resize((width, height), Image.Resampling.LANCZOS)


def decode_clip(
    path: Path,
    bucket: Bucket,
    target_fps: int,
    sample_id: str,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    *,
    window: VideoWindow | None = None,
) -> torch.Tensor:
    span = (bucket.frames - 1) / target_fps
    if window is None:
        window = probe_video(path, start_seconds, end_seconds, span)
    if window.last - window.start + _TIME_EPS < span:
        raise InvalidClip("Source is too short for the requested clip")
    start = window.start + _stable_unit_interval(sample_id) * max(
        0.0, window.last - window.start - span
    )
    frames: list[np.ndarray] = []
    rendered_frame = None
    rendered_rgb = None
    distinct_frames = 0
    transpose = {
        90: Image.Transpose.ROTATE_90,
        180: Image.Transpose.ROTATE_180,
        270: Image.Transpose.ROTATE_270,
    }.get(window.rotation)

    def append(frame):
        nonlocal rendered_frame, rendered_rgb, distinct_frames
        if frame is not rendered_frame:
            image = frame.to_image().convert("RGB")
            if transpose is not None:
                image = image.transpose(transpose)
            rendered_rgb = np.asarray(
                _center_crop(image, bucket.width, bucket.height, window.pixel_aspect)
            )
            rendered_frame = frame
            distinct_frames += 1
        frames.append(rendered_rgb)

    with av.open(str(path)) as container:
        stream = _video_stream(container)
        tolerance = max(1 / target_fps, _frame_interval(stream) or 0.0) + _TIME_EPS
        previous = None
        for timestamp, frame in _timed_frames(container, stream, start):
            if timestamp + _TIME_EPS < window.start:
                continue
            if end_seconds is not None and timestamp >= end_seconds:
                break
            while len(frames) < bucket.frames:
                target = start + len(frames) / target_fps
                if timestamp + _TIME_EPS < target:
                    break
                closest = (timestamp, frame)
                if previous is not None and abs(previous[0] - target) <= abs(timestamp - target):
                    closest = previous
                if bucket.frames > 1 and abs(closest[0] - target) > tolerance:
                    raise InvalidClip("Gap in decoded timestamps within the requested clip")
                append(closest[1])
            if len(frames) == bucket.frames:
                break
            previous = timestamp, frame
        if bucket.frames == 1 and not frames and previous is not None:
            append(previous[1])  # A real in-scene still; never pad a video this way.
    if len(frames) != bucket.frames or (bucket.frames > 1 and distinct_frames < 2):
        raise InvalidClip("Decoded video does not cover the requested frame times")
    tensor = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()
    # Diffusers' PIL path: float32 RGB / 255, then 2*x - 1.
    return tensor.div_(255).mul_(2).sub_(1)


def image_view(video: torch.Tensor) -> torch.Tensor:
    middle = video.shape[0] // 2
    return video[middle : middle + 1]
