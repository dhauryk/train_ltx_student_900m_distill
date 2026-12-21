from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Bucket:
    height: int
    width: int
    frames: int


@dataclass(frozen=True)
class ProjectConfig:
    workspace: Path
    seed: int
    disk_limit_gb: int
    reserve_gb: int
    raw_staging_gb: int
    pack_ring_gb: int


@dataclass(frozen=True)
class TeacherConfig:
    model_id: str
    revision: str
    dtype: str


@dataclass(frozen=True)
class StudentConfig:
    num_layers: int
    num_attention_heads: int
    attention_head_dim: int
    cross_attention_dim: int
    caption_channels: int
    calibration_samples: int
    initialization_path: Path


@dataclass(frozen=True)
class SourceConfig:
    repo_id: str
    revision: str
    weight: float


@dataclass(frozen=True)
class DataConfig:
    openvid: SourceConfig
    finevideo: SourceConfig
    image_view_weight: float
    t2v_probability: float
    i2v_probability: float
    generation_bucket_probability: float
    pack_target_mb: int
    shuffle_seed: int
    max_caption_tokens: int
    target_fps: int
    buckets: tuple[Bucket, ...]


@dataclass(frozen=True)
class OptimizationConfig:
    repair_updates: int
    max_updates: int
    batch_size: int
    gradient_accumulation: int
    learning_rate: float
    min_learning_rate_ratio: float
    warmup_updates: int
    weight_decay: float
    max_grad_norm: float
    ema_decay: float
    task_loss_weight_repair: float
    task_loss_weight_main: float
    caption_dropout: float
    checkpoint_every: int
    validate_every: int
    log_every: int
    num_workers: int
    rollout_probability: float = 0.25
    rollout_ramp_updates: int = 2000
    rollout_window: int = 3
    rollout_first_probability: float = 0.25
    rollout_last_probability: float = 0.25
    student_prefix_probability: float = 0.5
    rollout_cfg: tuple[float, float] = (1.0, 3.0)
    cfg_delta_weight: float = 1.0
    trajectory_weight: float = 1.0
    temporal_weight: float = 0.15


@dataclass(frozen=True)
class ValidationConfig:
    samples: int
    holdout_percent: int
    seeds_per_sample: int
    guidance_scale: float
    inference_steps: int


@dataclass(frozen=True)
class GenerationConfig:
    image: Path
    prompt: str
    negative_prompt: str
    width: int
    height: int
    frames: int
    fps: int
    inference_steps: int
    guidance_scale: float
    seed: int

    @property
    def bucket(self) -> Bucket:
        return Bucket(self.height, self.width, self.frames)


@dataclass(frozen=True)
class PreviewConfig:
    name: str
    image: Path
    prompt: str
    seed: int


@dataclass(frozen=True)
class BackupConfig:
    enabled: bool = True
    repo_id: str = "dhauryk/workspace_LTX_General_Video_0.9B"
    repo_type: str = "dataset"
    path_in_repo: str = "workspace"

    def __post_init__(self) -> None:
        if self.repo_type not in ("dataset", "model"):
            raise ValueError("backup.repo_type must be dataset or model")
        if "/" not in self.repo_id or self.repo_id.startswith("/") or self.repo_id.endswith("/"):
            raise ValueError("backup.repo_id must look like owner/name")
        path = self.path_in_repo.strip("/")
        if not path or path != self.path_in_repo or ".." in path.split("/"):
            raise ValueError("backup.path_in_repo must be a relative folder name")


@dataclass(frozen=True)
class TrainConfig:
    root: Path
    project: ProjectConfig
    teacher: TeacherConfig
    student: StudentConfig
    data: DataConfig
    training: OptimizationConfig
    validation: ValidationConfig
    generation: GenerationConfig
    previews: tuple[PreviewConfig, ...] = ()
    backup: BackupConfig = BackupConfig()

    def digest(self) -> str:
        # Fixed visual controls are deliberately excluded: they never enter
        # calibration, training, validation scores or checkpoint selection.
        student = asdict(self.student)
        student.pop("initialization_path")
        payload = {
            "schema": "i2v-cfg-ema-v3",
            "seed": self.project.seed,
            "teacher": asdict(self.teacher),
            "student": student,
            "data": asdict(self.data),
            "training": asdict(self.training),
            "validation": asdict(self.validation),
            "generation_bucket": asdict(self.generation.bucket),
            "cfg_negative_prompt": self.generation.negative_prompt,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()


def _source(raw: dict[str, Any]) -> SourceConfig:
    return SourceConfig(**raw)


def _backup(raw: dict[str, Any] | None) -> BackupConfig:
    if not raw:
        return BackupConfig()
    payload = dict(raw)
    if "enabled" in payload and type(payload["enabled"]) is not bool:
        raise ValueError("backup.enabled must be true or false")
    return BackupConfig(**payload)


def _previews(root: Path, entries: list[dict], default_seed: int) -> tuple[PreviewConfig, ...]:
    previews = []
    names = set()
    for entry in entries:
        name = entry["name"]
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) or name.casefold() in names:
            raise ValueError(f"Invalid or duplicate preview name: {name!r}")
        names.add(name.casefold())
        prompt = entry["prompt"].strip()
        seed = entry.get("seed", default_seed)
        if not prompt or type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError(f"Invalid preview prompt or seed for {name}")
        previews.append(PreviewConfig(name, root / entry["image"], prompt, seed))
    return tuple(previews)


def load_config(path: str | Path) -> TrainConfig:
    config_path = Path(path).resolve()
    root = config_path.parent.parent
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    project_raw = dict(raw["project"])
    project_raw["workspace"] = root / project_raw["workspace"]
    student_raw = dict(raw["student"])
    student_raw["initialization_path"] = root / student_raw["initialization_path"]
    generation_raw = dict(raw["generation"])
    generation_raw["image"] = root / generation_raw["image"]
    data_raw = dict(raw["data"])
    data = DataConfig(
        openvid=_source(data_raw["openvid"]),
        finevideo=_source(data_raw["finevideo"]),
        image_view_weight=float(data_raw["image_view_weight"]),
        t2v_probability=float(data_raw["t2v_probability"]),
        i2v_probability=float(data_raw["i2v_probability"]),
        generation_bucket_probability=float(data_raw["generation_bucket_probability"]),
        pack_target_mb=int(data_raw["pack_target_mb"]),
        shuffle_seed=int(data_raw["shuffle_seed"]),
        max_caption_tokens=int(data_raw["max_caption_tokens"]),
        target_fps=int(data_raw["target_fps"]),
        buckets=tuple(Bucket(*values) for values in data_raw["buckets"]),
    )
    config = TrainConfig(
        root=root,
        project=ProjectConfig(**project_raw),
        teacher=TeacherConfig(**raw["teacher"]),
        student=StudentConfig(**student_raw),
        data=data,
        training=OptimizationConfig(**raw["training"]),
        validation=ValidationConfig(**raw["validation"]),
        generation=GenerationConfig(**generation_raw),
        previews=_previews(root, raw.get("previews", []), generation_raw["seed"]),
        backup=_backup(raw.get("backup")),
    )
    training = config.training
    val, gen = config.validation, config.generation
    if not 0 <= data.generation_bucket_probability <= 1:
        raise ValueError("generation_bucket_probability must be in [0, 1]")
    if not (0 < data.i2v_probability <= 1 and 0 <= data.t2v_probability <= 1
            and 0 <= data.image_view_weight < 1):
        raise ValueError("I2V training requires image-conditioned video examples")
    if (
        gen.bucket not in data.buckets or gen.frames <= 1 or (gen.frames - 1) % 8
        or min(gen.width, gen.height, gen.fps) <= 0 or gen.width % 32 or gen.height % 32
    ):
        raise ValueError("Generation must use an LTX video bucket (32-aligned, 8k+1 frames)")
    if (
        gen.fps != data.target_fps or gen.inference_steps != val.inference_steps
        or gen.guidance_scale != val.guidance_scale
    ):
        raise ValueError("Training FPS, validation steps and CFG must match generation")
    counts = (val.samples, val.seeds_per_sample, val.holdout_percent)
    if not all(type(x) is int and x > 0 for x in counts) or val.holdout_percent >= 100:
        raise ValueError("Validation needs positive samples/seeds and holdout_percent in [1, 99]")
    if not 1 <= training.rollout_window <= config.validation.inference_steps:
        raise ValueError("rollout_window must fit the denoising schedule")
    if not 0 <= training.rollout_probability <= 1 or not 0 <= training.student_prefix_probability <= 1:
        raise ValueError("rollout probabilities must be in [0, 1]")
    first, last = training.rollout_first_probability, training.rollout_last_probability
    if not (0 <= first <= 1 and 0 <= last <= 1 and first + last <= 1):
        raise ValueError("First and last rollout probabilities must be nonnegative and sum to at most 1")
    if not 0 <= training.ema_decay < 1:
        raise ValueError("ema_decay must be in [0, 1)")
    weights = (training.cfg_delta_weight, training.trajectory_weight, training.temporal_weight)
    if not all(math.isfinite(w) and w >= 0 for w in weights):
        raise ValueError("Rollout loss weights must be finite and nonnegative")
    lo, hi = training.rollout_cfg
    if not 1 <= lo <= gen.guidance_scale <= hi or not math.isfinite(hi):
        raise ValueError("rollout_cfg must contain the generation CFG and have min >= 1")
    return config
