from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import torch

from .config import Bucket, TrainConfig
from .sources import SourceShard, download_next_shard, ensure_disk_budget
from .state import StateDB
from .types import SourceItem
from .video import MEDIA_ERRORS, InvalidClip, decode_clip, iter_source_items, probe_video

if TYPE_CHECKING:
    from diffusers import LTXImageToVideoPipeline


DATA_VERSION = 3
# Do not fill the disk preparing a pathological holdout (e.g. all clips too short).
MAX_VALIDATION_SHARDS = 32


def _read_artifact(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("version") != DATA_VERSION:
        raise ValueError(f"Incompatible data in {path}; start a fresh workspace for v{DATA_VERSION}")
    return payload


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _publish_artifact(
    path: Path, payload: dict, config: TrainConfig, remaining_bytes: int | None = None,
) -> tuple[int, str]:
    ensure_disk_budget(config)
    partial = path.with_suffix(".pt.partial")
    try:
        with partial.open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        size = partial.stat().st_size
        if remaining_bytes is not None and size > remaining_bytes:
            raise RuntimeError("Derived packs would exceed the configured pack ring")
        ensure_disk_budget(config)
        digest = file_sha256(partial)
        partial.replace(path)
        return size, digest
    finally:
        partial.unlink(missing_ok=True)


def stable_integer(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8], "big")


def _held_out(config: TrainConfig, item: SourceItem) -> bool:
    # Split before cropping: every scene of one source video stays on the same side.
    return stable_integer(item.split_group or item.sample_id) % 100 < config.validation.holdout_percent


def tensor_bytes(value: torch.Tensor) -> int:
    return value.numel() * value.element_size()


@dataclass
class DerivedRecord:
    sample_id: str
    split_group: str
    source: str
    caption: str
    split: str
    mode: str
    height: int
    width: int
    frames: int
    latents: torch.Tensor
    prompt_embeds: torch.Tensor
    prompt_mask: torch.Tensor
    attribution: dict[str, str]
    image_latent: torch.Tensor | None = None

    def size_bytes(self) -> int:
        return (
            tensor_bytes(self.latents)
            + tensor_bytes(self.prompt_embeds)
            + tensor_bytes(self.prompt_mask)
            + (tensor_bytes(self.image_latent) if self.image_latent is not None else 0)
        )

    def serialize(self) -> dict:
        fields = vars(self).copy()
        if self.mode == "i2v":
            expected = (self.latents.shape[0], 1, *self.latents.shape[2:])
            if self.image_latent is None or self.image_latent.shape != expected:
                raise ValueError(f"I2V record requires a separate image_latent of shape {expected}")
        elif fields.pop("image_latent") is not None:
            raise ValueError("Only I2V records have an image_latent")
        return fields


class PackWriter:
    def __init__(
        self,
        config: TrainConfig,
        state: StateDB,
        shard: SourceShard,
    ):
        self.config = config
        self.state = state
        self.shard = shard
        self.records: list[dict] = []
        self.bytes = 0
        self.index = 0
        self.staged: list[dict] = []
        self.target_bytes = config.data.pack_target_mb * 1024**2
        self.pack_dir = config.project.workspace / "packs"
        self.pack_dir.mkdir(parents=True, exist_ok=True)
        self.on_disk = sum(p.stat().st_size for p in self.pack_dir.glob("*.pt"))
        self.ring_limit = config.project.pack_ring_gb * 1024**3

    def add(self, record: DerivedRecord) -> None:
        self.records.append(record.serialize())
        self.bytes += record.size_bytes()
        if self.bytes >= self.target_bytes:
            self.flush()

    def flush(self) -> None:
        if not self.records:
            return
        pack_id = f"{self.shard.source}-{self.shard.shard_id}-{self.index:04d}"
        path = self.pack_dir / f"{pack_id}.pt"
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite derived pack {path}")
        if self.on_disk + self.bytes > self.ring_limit:
            raise RuntimeError("Derived packs would exceed the configured pack ring")
        payload = {
            "version": DATA_VERSION,
            "source": self.shard.source,
            "shard_id": self.shard.shard_id,
            "records": self.records,
        }
        size, digest = _publish_artifact(path, payload, self.config, self.ring_limit - self.on_disk)
        self.on_disk += size
        self.staged.append(
            {
                "pack_id": pack_id,
                "path": path,
                "sha256": digest,
                "records": len(self.records),
                "bytes": size,
            }
        )
        self.records = []
        self.bytes = 0
        self.index += 1

    def commit(self, accepted_records: int) -> None:
        self.flush()
        self.state.commit_shard_packs(
            self.shard.source,
            self.shard.shard_id,
            self.staged,
            accepted_records,
        )


class LatentEncoder:
    def __init__(
        self,
        pipe: LTXImageToVideoPipeline,
        config: TrainConfig,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.pipe = pipe
        self.config = config
        self.device = device
        self.dtype = dtype
        # Captured by the pipeline at construction, before a caller can override
        # tokenizer.model_max_length. The pinned tokenizer and serving default are 128.
        self.caption_length = min(config.data.max_caption_tokens, pipe.tokenizer_max_length)
        if self.caption_length < 1:
            raise ValueError("A positive T5 sequence length is required")

    @torch.no_grad()
    def encode_video(
        self, video: torch.Tensor, sample_id: str, *, conditioning_image: bool = False
    ) -> torch.Tensor:
        if conditioning_image and video.shape[0] != 1:
            raise ValueError("An I2V conditioning encode must have exactly one RGB frame")
        kind = "image-condition" if conditioning_image else "clean"
        generator = torch.Generator(device=self.device).manual_seed(
            stable_integer(f"{self.config.project.seed}:{sample_id}:vae:{kind}")
        )
        pixels = video.permute(1, 0, 2, 3).unsqueeze(0).to(self.device, self.dtype)
        vae = self.pipe.vae
        sample = vae.encode(pixels).latent_dist.sample(generator=generator)
        # Diffusers 0.36 prepare_latents casts to float32 before normalization and
        # uses unit scale for the image. Clean targets invert the pipeline decoder's
        # denormalization; the pinned VAE's config.scaling_factor is also 1.0.
        normalized = self.pipe._normalize_latents(
            sample.float(), vae.latents_mean, vae.latents_std,
            1.0 if conditioning_image else vae.config.scaling_factor,
        )
        storage_dtype = torch.float32 if conditioning_image else torch.bfloat16
        return normalized[0].to("cpu", storage_dtype).contiguous()

    @torch.no_grad()
    def encode_caption(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        embeds, mask, _, _ = self.pipe.encode_prompt(
            prompt=[caption],
            do_classifier_free_guidance=False,
            num_videos_per_prompt=1,
            max_sequence_length=self.caption_length,
            device=self.device,
            dtype=self.dtype,
        )
        # Drop only masked keys *after* encoding with the serving T5 padding length.
        # Advanced indexing also avoids serializing the backing padded storage on CPU.
        tokens = embeds[0, mask[0].bool()].to("cpu", torch.bfloat16)
        return tokens, torch.ones(tokens.shape[0], dtype=torch.bool)

    def encode_record(self, item: SourceItem, mode: str, video: torch.Tensor) -> DerivedRecord:
        latents = self.encode_video(video, item.sample_id)
        image_latent = (
            self.encode_video(video[:1], item.sample_id, conditioning_image=True)
            if mode == "i2v" else None
        )
        prompt_embeds, prompt_mask = self.encode_caption(item.caption)
        return DerivedRecord(
            sample_id=item.sample_id, source=item.source, caption=item.caption,
            split_group=item.split_group or item.sample_id,
            split="validation" if _held_out(self.config, item) else "train",
            mode=mode, height=video.shape[2], width=video.shape[3], frames=video.shape[0],
            latents=latents, prompt_embeds=prompt_embeds, prompt_mask=prompt_mask,
            attribution=item.attribution, image_latent=image_latent,
        )

    def save_empty_prompt(self) -> None:
        path = self.config.project.workspace / "empty_prompt.pt"
        if path.exists():
            cached = _read_artifact(path)
            if cached["max_sequence_length"] != self.caption_length:
                raise ValueError("Existing empty prompt uses a different T5 sequence length")
            return
        embeds, mask = self.encode_caption("")
        _publish_artifact(path, {
            "version": DATA_VERSION, "max_sequence_length": self.caption_length,
            "prompt_embeds": embeds, "prompt_mask": mask,
        }, self.config)


def choose_bucket(
    config: TrainConfig,
    sample_id: str,
    available_seconds: float | None = None,
    aspect_ratio: float | None = None,
    *,
    image: bool = False,
) -> Bucket:
    buckets = config.data.buckets
    if not buckets or config.data.target_fps <= 0 or any(
        min(b.height, b.width, b.frames) < 1 for b in buckets
    ):
        raise ValueError("Positive bucket dimensions and target FPS are required")
    if image:
        buckets = tuple(dict.fromkeys(Bucket(b.height, b.width, 1) for b in buckets))
    else:
        buckets = tuple(b for b in buckets if b.frames > 1)
        if not buckets:
            raise ValueError("Video conditioning requires at least one multi-frame bucket")
    if available_seconds is not None and not image:
        buckets = tuple(
            bucket
            for bucket in buckets
            if (bucket.frames - 1) / config.data.target_fps
            <= available_seconds + 1e-6
        )
        if not buckets:
            raise InvalidClip("Scene is shorter than every configured video bucket")
    if aspect_ratio is not None:
        # Retained fraction of source area after a center crop. Keep variation
        # in resolution/length among near-equivalent framings, not portrait-to-landscape.
        def retained(bucket: Bucket) -> float:
            ratio = (bucket.width / bucket.height) / aspect_ratio
            return min(ratio, 1 / ratio)

        threshold = max(map(retained, buckets)) * 0.95
        buckets = tuple(bucket for bucket in buckets if retained(bucket) >= threshold)
    return buckets[stable_integer(sample_id + ":bucket") % len(buckets)]


def _conditioning_weights(config: TrainConfig) -> tuple[float, float, float]:
    image = config.data.image_view_weight
    t2v, i2v = config.data.t2v_probability, config.data.i2v_probability
    if not 0 <= image <= 1 or not all(math.isfinite(x) and x >= 0 for x in (t2v, i2v)):
        raise ValueError("Invalid image/video conditioning probabilities")
    if image < 1 and t2v + i2v == 0:
        raise ValueError("At least one video conditioning probability must be positive")
    return image, t2v, i2v


def choose_mode(config: TrainConfig, sample_id: str) -> str:
    image, t2v, i2v = _conditioning_weights(config)
    unit = (stable_integer(sample_id + ":mode") >> 11) / 2**53
    if unit < image:
        return "image"
    video_unit = (unit - image) / (1.0 - image)
    return "t2v" if video_unit < t2v / (t2v + i2v) else "i2v"


def decode_training_view(config: TrainConfig, item: SourceItem, mode: str) -> torch.Tensor:
    fps = config.data.target_fps
    max_span = 0.0 if mode == "image" else max((b.frames - 1) / fps for b in config.data.buckets)
    window = probe_video(item.video_path, item.start_seconds, item.end_seconds, max_span)
    serving_view = stable_integer(item.sample_id + ":serving") / 2**64
    if mode == "i2v" and (
        _held_out(config, item) or serving_view < config.data.generation_bucket_probability
    ):
        bucket = config.generation.bucket
    else:
        bucket = choose_bucket(
            config, item.sample_id, window.last - window.start, window.aspect_ratio,
            image=mode == "image",
        )
    return decode_clip(
        item.video_path, bucket, fps, item.sample_id,
        item.start_seconds, item.end_seconds, window=window,
    )


def encode_source_shard(
    config: TrainConfig,
    state: StateDB,
    pipe: LTXImageToVideoPipeline,
    device: torch.device,
    dtype: torch.dtype,
) -> int:
    ensure_disk_budget(config)
    shard, raw_path = download_next_shard(config, state)
    state.set_shard_status(shard.source, shard.shard_id, "encoding", raw_path)
    writer = PackWriter(config, state, shard)
    encoder = LatentEncoder(pipe, config, device, dtype)
    encoder.save_empty_prompt()
    temp_dir = config.project.workspace / "raw" / "samples"
    accepted = 0
    rejection_path = (
        config.project.workspace / "logs" / "rejections.jsonl"
    )
    rejection_path.parent.mkdir(parents=True, exist_ok=True)

    for item in iter_source_items(shard, raw_path, temp_dir):
        mode = "i2v" if _held_out(config, item) else choose_mode(config, item.sample_id)
        try:
            if mode == "i2v" and not item.caption.strip():
                raise InvalidClip("Image-to-video requires a nonempty caption")
            video = decode_training_view(config, item, mode)
        except MEDIA_ERRORS as error:
            with rejection_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "sample_id": item.sample_id,
                            "error": str(error),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            continue
        # Fail the shard on encoder, tensor, disk or journal errors. The shard
        # stays recoverable and no partially written pack can be registered.
        writer.add(encoder.encode_record(item, mode, video))
        accepted += 1
    writer.commit(accepted)
    raw_path.unlink(missing_ok=True)
    state.set_shard_status(shard.source, shard.shard_id, "deleted")
    gc.collect()
    torch.cuda.empty_cache()
    return accepted


def load_pack(path: Path) -> list[dict]:
    return _read_artifact(path)["records"]


def iter_pack_records(path: Path, start: int = 0) -> Iterator[tuple[int, dict]]:
    records = load_pack(path)
    for index in range(start, len(records)):
        yield index, records[index]


def ready_pack_bytes(state: StateDB) -> int:
    return sum(row["bytes"] for row in state.ready_packs())


def _selection_record(config: TrainConfig, record: dict) -> bool:
    target = config.generation.bucket
    return (
        record["split"] == "validation" and record["mode"] == "i2v"
        and bool(record["caption"].strip()) and record.get("image_latent") is not None
        and (record["height"], record["width"], record["frames"])
        == (target.height, target.width, target.frames)
    )


def _validation_videos(config: TrainConfig, candidates: Iterator[dict]) -> list[dict]:
    """Stable, source-balanced I2V set, at most one scene per original video."""
    count = config.validation.samples
    pools = defaultdict(dict)
    for record in candidates:
        if not _selection_record(config, record):
            continue
        sample_id = record["sample_id"]
        rank = stable_integer(f"{config.project.seed}:validation:{sample_id}"), sample_id
        pool = pools[record["source"]]
        group = record["split_group"]
        if group not in pool or rank < pool[group][0]:
            pool[group] = rank, record
        # Bound live tensor storage even when scanning a large ready ring.
        if len(pool) > count:
            del pool[max(pool, key=lambda key: pool[key][0])]

    # Interleave the first, second, ... best-ranked group from each source.
    ranked = [
        (index, rank, record)
        for pool in pools.values()
        for index, (rank, record) in enumerate(sorted(pool.values(), key=lambda value: value[0]))
    ]
    ranked.sort(key=lambda item: item[:2])
    return [record for _, _, record in ranked[:count]]


def ensure_validation_pack(
    config: TrainConfig,
    state: StateDB,
) -> list[dict]:
    path = config.project.workspace / "validation.pt"
    count = config.validation.samples
    if path.exists():
        records = load_pack(path)
        if (len(records) != count or len({r["split_group"] for r in records}) != count
                or not all(_selection_record(config, r) for r in records)):
            raise ValueError(f"{path} does not match the fixed I2V validation set")
        return records
    packs = state.ready_packs()
    candidates = (r for p in packs for _, r in iter_pack_records(Path(p["path"])))
    records = _validation_videos(config, candidates)
    if len(records) < count:
        shard_count = len({(p["source"], p["shard_id"]) for p in packs})
        if (
            shard_count >= MAX_VALIDATION_SHARDS
            or sum(p["bytes"] for p in packs) >= config.project.pack_ring_gb * 1024**3
            or not any(state.next_planned_shard(s) is not None for s in ("openvid", "finevideo"))
        ):
            raise RuntimeError(
                f"Cannot build fixed validation within the available shards/pack budget: "
                f"{len(records)}/{count} independent I2V clips for {config.generation.bucket}. "
                "Check captions, holdout_percent and validation size."
            )
        return []
    _publish_artifact(path, {"version": DATA_VERSION, "records": records}, config)
    return records
