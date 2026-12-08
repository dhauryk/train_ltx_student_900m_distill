from __future__ import annotations

import hashlib
import json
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
    student_prefix_probability: float = 0.5
    rollout_cfg: tuple[float, float] = (1.0, 3.0)
    trajectory_weight: float = 1.0
    temporal_weight: float = 0.15


@dataclass(frozen=True)
class ValidationConfig:
    samples: int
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

    def digest(self) -> str:
        # A bind mount (/app vs ~/...) or different preview image is not a new
        # training run. Conditioning format, objective and training options are.
        student = asdict(self.student)
        student.pop("initialization_path")
        payload = {
            "schema": "standalone-i2v-trajectory-v2",
            "seed": self.project.seed,
            "teacher": asdict(self.teacher),
            "student": student,
            "data": asdict(self.data),
            "training": asdict(self.training),
            "validation": asdict(self.validation),
            "cfg_negative_prompt": self.generation.negative_prompt,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()


def _source(raw: dict[str, Any]) -> SourceConfig:
    return SourceConfig(**raw)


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
    )
    training = config.training
    if not 1 <= training.rollout_window <= config.validation.inference_steps:
        raise ValueError("rollout_window must fit the denoising schedule")
    if not 0 <= training.rollout_probability <= 1 or not 0 <= training.student_prefix_probability <= 1:
        raise ValueError("rollout probabilities must be in [0, 1]")
    lo, hi = training.rollout_cfg
    if not 1 <= lo <= hi:
        raise ValueError("rollout_cfg must be [min, max], with min >= 1")
    return config
