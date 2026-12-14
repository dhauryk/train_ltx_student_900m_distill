"""Packed 128-channel LTX latents. Keep Euler states/targets in FP32."""

import random
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F


def pack_latents(latents: torch.Tensor) -> torch.Tensor:
    return latents.permute(0, 2, 3, 4, 1).flatten(1, 3)


def unpack_latents(tokens: torch.Tensor, frames: int, height: int, width: int) -> torch.Tensor:
    return tokens.reshape(tokens.shape[0], frames, height, width, -1).permute(0, 4, 1, 2, 3)


def condition(latents: torch.Tensor, record: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Same first-frame clamp and zero timestep as LTXImageToVideoPipeline."""
    mask = latents.new_ones((latents.size(0), *latents.shape[2:]))
    if record["mode"] == "i2v":
        anchor = record["image_latent"].to(latents).unsqueeze(0)
        latents = torch.cat((anchor, latents[:, :, 1:]), dim=2)
        mask[:, 0] = 0
    return pack_latents(latents), mask.flatten(1)


def masked_mean(elementwise: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (elementwise * mask.unsqueeze(-1)).sum() / (
        mask.sum().clamp_min(1) * elementwise.size(-1)
    )


def euler_step(state, velocity, delta_sigma, mask):
    return state + delta_sigma * velocity.float() * mask.unsqueeze(-1)


class Prediction(NamedTuple):
    velocity: torch.Tensor
    cfg_delta: torch.Tensor  # positive minus negative, before guidance scaling


Field = Callable[[torch.Tensor, int], Prediction]


def sample_window_start(
    rng: random.Random, last_start: int, first_probability: float, last_probability: float,
) -> int:
    """Give both ends explicit mass; do not draw them again from the interior."""
    if last_start == 0:
        return 0
    draw = rng.random()
    if draw < first_probability:
        return 0
    if draw < first_probability + last_probability:
        return last_start
    return rng.randrange(1, last_start) if last_start > 1 else rng.randrange(2)


def rollout_window(
    initial: torch.Tensor,
    mask: torch.Tensor,
    sigmas: torch.Tensor,
    student: Field,
    teacher: Field,
    *,
    start: int,
    length: int,
    student_prefix: bool,
    spatial_tokens: int,
) -> dict[str, torch.Tensor]:
    """Compare two trajectories from the SAME noise, not velocities at different states.

    The frozen teacher always follows its own path. The student's window starts
    either on that path or after its own (detached) prefix. Backprop only through
    the short window; a window ending at sigma=0 supervises the clean endpoint.
    """
    stop = start + length
    target = state = initial.detach()
    with torch.no_grad():
        for i in range(start):
            dt = sigmas[i + 1] - sigmas[i]
            target = euler_step(target, teacher(target, i).velocity, dt, mask)
            if student_prefix:
                state = euler_step(state, student(state, i).velocity, dt, mask)
        if not student_prefix:
            state = target

    local, guidance = [], []
    for i in range(start, stop):
        dt = sigmas[i + 1] - sigmas[i]
        with torch.no_grad():
            reference = teacher(target, i)
            # The teacher trajectory must stay independent. Supervise velocity
            # and prompt response on the student's *actual* input at each step.
            correction = reference if state is target else teacher(state.detach(), i)
            target = euler_step(target, reference.velocity, dt, mask)
        prediction = student(state, i)
        local.append(masked_mean((prediction.velocity - correction.velocity).square(), mask))
        guidance.append(masked_mean((prediction.cfg_delta - correction.cfg_delta).square(), mask))
        state = euler_step(state, prediction.velocity, dt, mask)

    # The first three steps can span just 0.027 in sigma. Normalize by the
    # actual span; Huber bounds outliers without suppressing early windows.
    error = (state - target) / (sigmas[start] - sigmas[stop]).clamp_min(1e-6)
    path = masked_mean(F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none"), mask)
    difference = error[:, spatial_tokens:] - error[:, :-spatial_tokens]
    temporal = masked_mean(
        F.smooth_l1_loss(difference, torch.zeros_like(difference), reduction="none"),
        mask[:, spatial_tokens:],
    )
    return {
        "rollout_kd": torch.stack(local).mean(),
        "cfg_delta": torch.stack(guidance).mean(),
        "path": path,
        "temporal": temporal,
    }
