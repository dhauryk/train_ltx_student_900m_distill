from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn as nn
from diffusers import LTXVideoTransformer3DModel
from diffusers.models.transformers.transformer_ltx import LTXVideoRotaryPosEmbed
from safetensors.torch import load_file, save_file

from .config import StudentConfig


TEACHER_WIDTH = 2048
TEACHER_HEADS = 32
HEAD_DIM = 64
TEACHER_FFN = TEACHER_WIDTH * 4


def evenly_spaced_layers(student_layers: int, source_layers: int) -> list[int]:
    if student_layers == 1:
        return [source_layers - 1]
    return [
        round(index * (source_layers - 1) / (student_layers - 1))
        for index in range(student_layers)
    ]


def student_config(
    teacher: LTXVideoTransformer3DModel,
    config: StudentConfig,
) -> dict:
    result = dict(teacher.config)
    # from_config otherwise drops our overrides for keys the teacher initialized by default.
    result.pop("_use_default_values", None)
    result.update(
        {
            "num_layers": config.num_layers,
            "num_attention_heads": config.num_attention_heads,
            "attention_head_dim": config.attention_head_dim,
            "cross_attention_dim": config.cross_attention_dim,
            "caption_channels": config.caption_channels,
        }
    )
    return result


def build_student(
    teacher: LTXVideoTransformer3DModel,
    config: StudentConfig,
) -> LTXVideoTransformer3DModel:
    return teacher.__class__.from_config(student_config(teacher, config))


def _head_channels(
    heads: Sequence[int],
    head_dim: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    starts = torch.tensor(heads, dtype=torch.long, device=device) * head_dim
    return (starts[:, None] + torch.arange(head_dim, device=device)).flatten()


class _SelectedHeadRoPE(nn.Module):
    """Gather complete pairs from stock LTX's flattened, teacher-width 3D RoPE."""

    def __init__(
        self,
        base: LTXVideoRotaryPosEmbed,
        source_width: int,
        heads: tuple[int, ...],
        head_dim: int,
        device: torch.device,
    ):
        super().__init__()
        self.base = base  # The student's parameterless stock RoPE, not the teacher model.
        self.base.dim = source_width
        self.heads = heads
        self.dim = len(heads) * head_dim
        self.register_buffer("channels", _head_channels(heads, head_dim, device), persistent=False)

    def forward(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = self.base(*args, **kwargs)
        channels = self.channels.to(cos.device)
        return cos.index_select(-1, channels), sin.index_select(-1, channels)


def restore_student(model: LTXVideoTransformer3DModel) -> LTXVideoTransformer3DModel:
    """Reattach the saved RoPE selection after stock from_pretrained; return the same model.

    Without metadata, stock and pre-migration models retain their original basis.
    A weights-only resume must also use the checkpoint's matching config on the live model.
    """
    spec = getattr(model, "config", {}).get("_ltx09b_rope")
    rope = getattr(model, "rope", None)
    if spec is None:
        if isinstance(rope, _SelectedHeadRoPE):
            rope.base.dim = rope.dim
            model.rope = rope.base
        return model

    head_dim = model.config.attention_head_dim
    num_heads = model.config.num_attention_heads
    source_width = spec.get("source_width") if isinstance(spec, dict) else None
    if (
        type(source_width) is not int or source_width <= 0
        or head_dim <= 0 or head_dim % 2 or source_width % head_dim
    ):
        raise ValueError("Invalid _ltx09b_rope width: expected complete rotary pairs and heads")
    heads = spec.get("selected_heads")
    if (
        not isinstance(heads, (list, tuple)) or len(heads) != num_heads
        or any(type(h) is not int or not 0 <= h < source_width // head_dim for h in heads)
        or len(set(heads)) != num_heads
    ):
        raise ValueError("Invalid _ltx09b_rope selected_heads for this transformer")
    heads = tuple(heads)  # Order must match the rows of the sliced Q/K projections.
    width = num_heads * head_dim
    if isinstance(rope, _SelectedHeadRoPE):
        if rope.base.dim == source_width and rope.heads == heads and rope.dim == width:
            return model
        rope = rope.base
    if source_width == width and heads == tuple(range(num_heads)):
        rope.dim = source_width
        model.rope = rope
    else:
        device = model.device
        if device.type == "meta":
            device = torch.device("cpu")  # Offloaded weights needn't be materialized for RoPE.
        model.rope = _SelectedHeadRoPE(rope, source_width, heads, head_dim, device)
        model.rope.train(model.training)
    return model


class ActivationCalibrator:
    """Collect a single global residual-channel importance vector."""

    def __init__(self, teacher: LTXVideoTransformer3DModel):
        self.teacher = teacher
        self.sum_squares = torch.zeros(
            teacher.config.num_attention_heads
            * teacher.config.attention_head_dim,
            dtype=torch.float64,
            device=teacher.device if teacher.device.type == "cuda" else "cpu",
        )
        self.count = 0
        self.handles = [
            block.register_forward_hook(self._capture)
            for block in teacher.transformer_blocks
        ]

    def _capture(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        values = output.detach().float()
        # A CUDA teacher transfers one vector in close(), not one per block per sample.
        self.sum_squares.add_(values.square().sum(dim=(0, 1)).to(self.sum_squares.device))
        self.count += values.shape[0] * values.shape[1]

    def close(self) -> torch.Tensor:
        for handle in self.handles:
            handle.remove()
        return (self.sum_squares / max(1, self.count)).float().cpu()


def save_calibration(path: Path, residual_scores: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {"residual_scores": residual_scores.contiguous().cpu()},
        str(path),
    )


def load_calibration(path: Path) -> torch.Tensor:
    return load_file(str(path), device="cpu")["residual_scores"]


def weight_channel_scores(
    teacher: LTXVideoTransformer3DModel,
) -> torch.Tensor:
    """Fallback used before activation calibration is available."""
    state = teacher.state_dict()
    score = state["proj_in.weight"].float().square().sum(dim=1)
    score += state["proj_out.weight"].float().square().sum(dim=0)
    for layer in range(len(teacher.transformer_blocks)):
        prefix = f"transformer_blocks.{layer}"
        score += state[f"{prefix}.attn1.to_out.0.weight"].float().square().sum(dim=1)
        score += state[f"{prefix}.ff.net.2.weight"].float().square().sum(dim=1)
    return score.cpu()


def select_residual_channels(
    scores: torch.Tensor,
    student_width: int,
) -> torch.Tensor:
    return torch.topk(
        scores,
        k=student_width,
        largest=True,
    ).indices.sort().values.long()


def select_attention_channels(
    state: dict[str, torch.Tensor],
    source_layers: list[int],
    student_heads: int,
    head_dim: int = HEAD_DIM,
    source_heads: int = TEACHER_HEADS,
) -> tuple[torch.Tensor, list[int]]:
    head_scores = torch.zeros(source_heads, dtype=torch.float64)
    for layer in source_layers:
        prefix = f"transformer_blocks.{layer}"
        for attention in ("attn1", "attn2"):
            for projection in ("to_q", "to_k", "to_v"):
                weight = state[
                    f"{prefix}.{attention}.{projection}.weight"
                ].float()
                score = weight.square().sum(dim=1).reshape(
                    source_heads,
                    head_dim,
                )
                head_scores += score.sum(dim=1).cpu().double()
    selected_heads = torch.topk(
        head_scores,
        k=student_heads,
        largest=True,
    ).indices.sort().values.tolist()
    return _head_channels(selected_heads, head_dim), selected_heads


def _ffn_indices(
    state: dict[str, torch.Tensor],
    source_layer: int,
    target_size: int,
) -> torch.Tensor:
    prefix = f"transformer_blocks.{source_layer}.ff"
    incoming = state[f"{prefix}.net.0.proj.weight"].float()
    outgoing = state[f"{prefix}.net.2.weight"].float()
    scores = incoming.square().sum(dim=1) + outgoing.square().sum(dim=0)
    return torch.topk(scores, target_size, largest=True).indices.sort().values.cpu()


def _grouped(indices: torch.Tensor, groups: int, source_width: int) -> torch.Tensor:
    return torch.cat([indices + group * source_width for group in range(groups)])


def _axis_indices(
    name: str,
    axis: int,
    source_size: int,
    target_size: int,
    residual: torch.Tensor,
    attention: torch.Tensor,
    ffn: torch.Tensor,
    source_width: int = TEACHER_WIDTH,
) -> torch.Tensor | None:
    student_width = len(residual)
    if source_size == target_size:
        return None
    if source_size == source_width and target_size == student_width:
        is_qkv = any(
            token in name for token in (".to_q.", ".to_k.", ".to_v.")
        )
        if is_qkv and axis == 0:
            return attention
        if ".norm_q." in name or ".norm_k." in name:
            return attention
        if ".to_out.0." in name and axis == 1:
            return attention
        return residual
    if source_size == 4 * source_width and target_size == len(ffn):
        return ffn
    for groups in (2, 6):
        if (
            source_size == groups * source_width
            and target_size == groups * student_width
        ):
            return _grouped(residual, groups, source_width)
    raise ValueError(f"Unsupported structured slice: {source_size} -> {target_size}")


def _slice_tensor(
    name: str,
    source: torch.Tensor,
    target_shape: torch.Size,
    residual: torch.Tensor,
    attention: torch.Tensor,
    ffn: torch.Tensor,
    source_width: int = TEACHER_WIDTH,
) -> torch.Tensor:
    result = source
    for axis, (source_size, target_size) in enumerate(
        zip(source.shape, target_shape)
    ):
        indices = _axis_indices(
            name,
            axis,
            source_size,
            target_size,
            residual,
            attention,
            ffn,
            source_width,
        )
        if indices is not None:
            result = result.index_select(axis, indices.to(result.device))
    if result.shape != target_shape:
        raise ValueError(f"Slice produced {result.shape}, expected {target_shape}")
    return result


@dataclass(frozen=True)
class ConversionReport:
    source_layers: int
    student_layers: int
    layer_mapping: list[int]
    selected_heads: list[int]
    residual_channels: list[int]
    attention_channels: list[int]
    parameter_count: int

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(self.__dict__, indent=2),
            encoding="utf-8",
        )


@torch.no_grad()
def convert_teacher_to_student(
    teacher: LTXVideoTransformer3DModel,
    student: LTXVideoTransformer3DModel,
    residual_scores: torch.Tensor | None = None,
) -> ConversionReport:
    """Slice a stock LTX teacher and install its selected rotations before first use."""
    source_heads = teacher.config.num_attention_heads
    student_heads = student.config.num_attention_heads
    head_dim = teacher.config.attention_head_dim
    if head_dim != student.config.attention_head_dim or (
        student_heads != source_heads and head_dim % 2
    ):
        raise ValueError("Pruning must keep whole teacher heads with an even head dimension")
    source_width = source_heads * head_dim
    source_layers = len(teacher.transformer_blocks)
    target_layers = len(student.transformer_blocks)
    mapping = evenly_spaced_layers(target_layers, source_layers)
    scores = residual_scores
    if scores is None:
        scores = weight_channel_scores(teacher)
    student_width = student_heads * head_dim
    residual = select_residual_channels(scores, student_width)
    source_state = teacher.state_dict()
    attention, heads = select_attention_channels(
        source_state,
        mapping,
        student_heads,
        head_dim,
        source_heads,
    )
    target_state = student.state_dict()
    converted: dict[str, torch.Tensor] = {}
    ffn_cache: dict[int, torch.Tensor] = {}

    for target_name, target_tensor in target_state.items():
        source_name = target_name
        source_layer = 0
        if target_name.startswith("transformer_blocks."):
            parts = target_name.split(".")
            source_layer = mapping[int(parts[1])]
            parts[1] = str(source_layer)
            source_name = ".".join(parts)
        source_tensor = source_state[source_name]
        if source_layer not in ffn_cache:
            ffn_cache[source_layer] = _ffn_indices(
                source_state,
                source_layer,
                student_width * 4,
            )
        converted[target_name] = _slice_tensor(
            target_name,
            source_tensor,
            target_tensor.shape,
            residual,
            attention,
            ffn_cache[source_layer],
            source_width,
        ).to(dtype=target_tensor.dtype, device=target_tensor.device)

    student.load_state_dict(converted, strict=True)
    if source_width != student_width:
        student.register_to_config(
            _ltx09b_rope={"source_width": source_width, "selected_heads": heads.copy()}
        )
    elif student.config.get("_ltx09b_rope") is not None:
        student.register_to_config(_ltx09b_rope=None)
    restore_student(student)
    return ConversionReport(
        source_layers=source_layers,
        student_layers=target_layers,
        layer_mapping=mapping,
        selected_heads=heads,
        residual_channels=residual.tolist(),
        attention_channels=attention.tolist(),
        parameter_count=sum(parameter.numel() for parameter in student.parameters()),
    )


@torch.no_grad()
def output_mse(
    teacher: LTXVideoTransformer3DModel,
    student: LTXVideoTransformer3DModel,
    batches: Iterable[dict[str, torch.Tensor]],
) -> float:
    total = 0.0
    count = 0
    for kwargs in batches:
        teacher_output = teacher(**kwargs, return_dict=False)[0].float()
        student_output = student(**kwargs, return_dict=False)[0].float()
        total += torch.mean((teacher_output - student_output) ** 2).item()
        count += 1
    return total / max(1, count)


def save_initial_student(
    student: LTXVideoTransformer3DModel,
    report: ConversionReport,
    directory: Path,
) -> None:
    temporary = directory.with_name(directory.name + ".tmp")
    backup = directory.with_name(directory.name + ".old")
    shutil.rmtree(temporary, ignore_errors=True)
    shutil.rmtree(backup, ignore_errors=True)
    student.save_pretrained(temporary, safe_serialization=True)
    report.save(temporary / "conversion_report.json")
    (temporary / "COMMITTED").write_text("ok", encoding="utf-8")
    if directory.exists():
        directory.replace(backup)
    temporary.replace(directory)
    shutil.rmtree(backup, ignore_errors=True)
