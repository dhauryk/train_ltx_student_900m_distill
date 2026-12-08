"""CPU tests, no pretrained weights, HF access or shared workspace required."""

import copy
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    LTXImageToVideoPipeline,
    LTXPipeline,
    LTXVideoTransformer3DModel,
)

from ltx09b.config import load_config
from ltx09b.distill import condition, pack_latents, rollout_window
from ltx09b.trainer import DistillationTrainer


@pytest.fixture
def mini():
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        obj = DistillationTrainer.__new__(DistillationTrainer)
        obj.config = load_config(Path(__file__).resolve().parents[1] / "config/train.yaml")
        obj.config = replace(
            obj.config, validation=replace(obj.config.validation, inference_steps=4)
        )
        obj.device, obj.dtype = torch.device("cpu"), torch.float32
        obj.teacher = (
            LTXVideoTransformer3DModel(
                in_channels=4,
                out_channels=4,
                num_layers=1,
                num_attention_heads=2,
                attention_head_dim=8,
                cross_attention_dim=16,
                caption_channels=12,
            )
            .eval()
            .requires_grad_(False)
        )
        obj.student = copy.deepcopy(obj.teacher).requires_grad_(True).train()
        obj.student.enable_gradient_checkpointing()
        obj.pipe = LTXImageToVideoPipeline(
            scheduler=FlowMatchEulerDiscreteScheduler(
                use_dynamic_shifting=True,
                base_shift=0.95,
                max_shift=2.05,
                base_image_seq_len=1024,
                max_image_seq_len=4096,
                shift_terminal=0.1,
            ),
            vae=None,
            transformer=obj.teacher,
            tokenizer=None,
            text_encoder=None,
        )
        obj.pipe.set_progress_bar_config(disable=True)
        obj.scheduler_config = {
            "base_sequence_length": 1024,
            "max_sequence_length": 4096,
            "base_shift": 0.95,
            "max_shift": 2.05,
        }
        obj._schedules = {}
        obj.cursor = SimpleNamespace(update=2000)
        obj.cfg_negative = {
            "prompt_embeds": torch.randn(4, 12),
            "prompt_mask": torch.ones(4, dtype=torch.bool),
        }
        obj.empty_prompt = {
            "prompt_embeds": torch.randn(1, 12),
            "prompt_mask": torch.ones(1, dtype=torch.bool),
        }
        record = {
            "sample_id": "clip_test",
            "mode": "i2v",
            "latents": torch.randn(4, 3, 2, 2),
            "image_latent": torch.randn(4, 1, 2, 2),
            "prompt_embeds": torch.randn(2, 12),
            "prompt_mask": torch.ones(2, dtype=torch.bool),
        }
        try:
            yield obj, record
        finally:
            torch.set_num_threads(old_threads)


@pytest.mark.parametrize("mode,scale,steps", [("i2v", 1.0, 4), ("i2v", 2.0, 25), ("t2v", 2.0, 25)])
def test_training_endpoint_equals_native_pipeline(mini, mode, scale, steps):
    trainer, rec = mini
    rec = dict(rec, mode=mode)
    trainer.config = replace(
        trainer.config, validation=replace(trainer.config.validation, guidance_scale=scale, inference_steps=steps)
    )
    noise = torch.randn(1, 4, 3, 2, 2)
    packed, mask = condition(noise, rec)
    pipe = trainer.pipe
    if mode == "i2v":
        assert torch.equal(packed[:, :4], pack_latents(rec["image_latent"][None]))
        assert not mask[:, :4].any() and mask[:, 4:].all()
    else:
        assert mask.all() and torch.equal(packed, pack_latents(noise))
        pipe = LTXPipeline(scheduler=copy.deepcopy(pipe.scheduler), vae=None, transformer=trainer.teacher,
                           text_encoder=None, tokenizer=None)
        pipe.set_progress_bar_config(disable=True)
    pos, pmask, neg, nmask = trainer._padded_prompts(rec)
    expected = pipe(
        latents=packed.clone(),
        prompt_embeds=pos,
        prompt_attention_mask=pmask,
        negative_prompt_embeds=neg,
        negative_prompt_attention_mask=nmask,
        height=64,
        width=64,
        num_frames=17,
        frame_rate=25,
        guidance_scale=scale,
        num_inference_steps=steps,
        output_type="latent",
    ).frames
    actual = pack_latents(trainer._endpoint(trainer.teacher, rec, noise))
    torch.testing.assert_close(actual, expected)


def test_rollout_follows_independent_teacher_and_backprops_through_window():
    initial = torch.ones(1, 3, 1)
    mask = torch.tensor([[0.0, 1.0, 1.0]])
    sigmas = torch.linspace(1.0, 0.0, 5)
    slopes = torch.nn.Parameter(torch.tensor([0.3, 0.4, 0.5, 0.6]))
    seen = []

    def teacher(z, i):
        assert not torch.is_grad_enabled()
        seen.append((i, z.detach().clone()))
        return torch.zeros_like(z)

    def student(z, i):
        assert z[0, 0, 0].item() == 1  # condition kept exact at every Euler step
        return z * slopes[i]

    terms = rollout_window(
        initial,
        mask,
        sigmas,
        student,
        teacher,
        start=1,
        length=3,
        student_prefix=True,
        spatial_tokens=1,
    )
    assert terms["path"].item() > 0
    terms["path"].backward()
    assert slopes.grad[0] == 0 and torch.all(slopes.grad[1:].abs() > 0)
    assert any(
        i == 1 and not torch.equal(z, initial) for i, z in seen
    )  # correction on student input
    assert torch.equal(seen[-1][1], initial)  # unperturbed reference, not re-anchored at last step


@pytest.mark.parametrize("mode", ["i2v", "t2v"])
def test_mixed_training_losses_and_deterministic_validation(mini, mode):
    trainer, rec = mini
    rec = dict(rec, mode=mode)
    if mode == "t2v":
        del rec["image_latent"]
    with torch.no_grad():
        trainer.student.proj_out.weight.add_(0.1)
    opt = trainer.config.training
    for probability, expected in [(0.0, "task"), (1.0, "path")]:
        trainer.config = replace(
            trainer.config, training=replace(opt, rollout_probability=probability)
        )
        metrics = trainer.compute_loss(rec)
        assert expected in metrics and metrics["loss"].isfinite()
        metrics["loss"].backward()
        assert trainer.student.proj_out.weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in trainer.teacher.parameters())
        trainer.student.zero_grad(set_to_none=True)
    kd = trainer.compute_loss(rec, validation=True)["kd"]
    trainer.cursor.update += 20000
    torch.testing.assert_close(kd, trainer.compute_loss(rec, validation=True)["kd"])


def test_equal_models_zero_trajectory_loss_and_images_keep_flow(mini):
    trainer, rec = mini
    terms = trainer._rollout_loss(rec, torch.randn(1, 4, 3, 2, 2), random.Random(42))
    for key in ("rollout_kd", "path", "temporal"):
        assert terms[key].item() == pytest.approx(0, abs=1e-10)
    rec = dict(rec, mode="image", latents=rec["latents"][:, :1])
    trainer.config = replace(
        trainer.config, training=replace(trainer.config.training, rollout_probability=1.0)
    )
    assert "task" in trainer.compute_loss(rec)


def test_window_training_can_repair_a_known_error_in_the_complete_sampler(mini):
    trainer, rec = mini
    noise = torch.randn(1, 4, 3, 2, 2)
    target = trainer._endpoint(trainer.teacher, rec, noise)
    trainer.student.requires_grad_(False)
    bias = trainer.student.proj_out.bias.requires_grad_(True)
    with torch.no_grad():
        bias.add_(0.15)
    opt = torch.optim.SGD([bias], lr=0.25)
    before = (trainer._endpoint(trainer.student, rec, noise) - target).square().mean()
    for i in range(5):
        opt.zero_grad()
        trainer._rollout_loss(rec, noise, random.Random(i))["loss"].backward()
        opt.step()
    after = (trainer._endpoint(trainer.student, rec, noise) - target).square().mean()
    assert after < before


def test_digest_is_independent_of_mount_but_tracks_training(mini, tmp_path):
    cfg = mini[0].config
    moved = replace(
        cfg,
        root=tmp_path,
        project=replace(cfg.project, workspace=tmp_path),
        student=replace(cfg.student, initialization_path=tmp_path / "initial"),
        generation=replace(cfg.generation, image=tmp_path / "another.jpg", seed=3),
    )
    assert moved.digest() == cfg.digest()
    assert replace(cfg, training=replace(cfg.training, rollout_window=1)).digest() != cfg.digest()


def test_validation_scores_both_video_modes_at_fixed_seed(mini, tmp_path):
    trainer, rec = mini

    class Decode(torch.nn.Module):
        config = SimpleNamespace(scaling_factor=1.0, timestep_conditioning=False)
        latents_mean, latents_std = torch.zeros(4), torch.ones(4)
        spatial_compression_ratio, temporal_compression_ratio = 32, 8

        def decode(self, value, timestep, return_dict):
            return (value[:, :3] * 0.1,)

    class Distance(torch.nn.Module):
        def forward(self, a, b):
            return (a - b).abs().mean()

    trainer.config = replace(
        trainer.config, project=replace(trainer.config.project, workspace=tmp_path)
    )
    trainer.pipe.vae = Decode()
    trainer.lpips = Distance()
    trainer.validation_records = [
        rec,
        dict(rec, mode="t2v", sample_id="txt"),
        dict(rec, mode="image"),
    ]
    trainer._teacher_references = {}
    trainer.best_validation = float("inf")
    values = trainer.validate()
    assert values["i2v_count"] == values["t2v_count"] == 1
    assert values["validation_loss"] == pytest.approx(0, abs=1e-8)
    assert len(trainer._teacher_references) == 2  # still image is not an endpoint video
    assert (tmp_path / "best" / "COMMITTED").exists()
    assert (tmp_path / "previews" / "i2v-latest.jpg").exists()
    with torch.no_grad():
        trainer.student.proj_out.weight.add_(0.1)
    assert trainer.validate()["validation_loss"] > values["validation_loss"]
    assert trainer.student.training
