"""Packed 128-channel LTX latents. Keep Euler states/targets in FP32."""

from collections.abc import Callable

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


Field = Callable[[torch.Tensor, int], torch.Tensor]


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
            target = euler_step(target, teacher(target, i), dt, mask)
            if student_prefix:
                state = euler_step(state, student(state, i), dt, mask)
        if not student_prefix:
            state = target

    for i in range(start, stop):
        dt = sigmas[i + 1] - sigmas[i]
        with torch.no_grad():
            target_velocity = teacher(target, i)
            # Local KD is only meaningful on the same input. On a student's
            # off-trajectory input, ask the teacher how to recover there, too.
            if i == start:
                correction = (
                    teacher(state.detach(), i) if student_prefix and start else target_velocity
                )
            target = euler_step(target, target_velocity, dt, mask)
        velocity = student(state, i)
        if i == start:
            local = masked_mean((velocity.float() - correction.float()).square(), mask)
        state = euler_step(state, velocity, dt, mask)

    # Compensate for small Euler steps: an unscaled next-state MSE nearly
    # vanishes even for a poor velocity predictor. Huber limits outliers.
    error = (state - target) / (sigmas[start] - sigmas[stop]).clamp_min(0.1)
    path = masked_mean(F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none"), mask)
    difference = error[:, spatial_tokens:] - error[:, :-spatial_tokens]
    temporal = masked_mean(
        F.smooth_l1_loss(difference, torch.zeros_like(difference), reduction="none"),
        mask[:, spatial_tokens:],
    )
    return {"rollout_kd": local, "path": path, "temporal": temporal}
