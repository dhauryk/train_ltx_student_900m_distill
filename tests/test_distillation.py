"""Tiny offline models; only the end-to-end BF16 smoke test needs CUDA."""

import copy
import json
import random
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import av
import pytest
import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    LTXImageToVideoPipeline,
    LTXPipeline,
    LTXVideoTransformer3DModel,
)

from ltx09b.config import load_config
from ltx09b.distill import Prediction, condition, pack_latents, rollout_window, sample_window_start
from ltx09b.packs import DATA_VERSION
from ltx09b.previews import FixedPreviews
from ltx09b.state import StateDB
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
        return Prediction(torch.zeros_like(z), z)

    def student(z, i):
        assert z[0, 0, 0].item() == 1  # condition kept exact at every Euler step
        return Prediction(z * slopes[i], z)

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
    # Deltas agree on the same input even as the paths diverge.
    assert terms["cfg_delta"].item() == 0
    terms["path"].backward()
    assert slopes.grad[0] == 0 and torch.all(slopes.grad[1:].abs() > 0)
    for step in range(1, 4):
        assert any(i == step and not torch.equal(z, initial) for i, z in seen)
        assert any(i == step and torch.equal(z, initial) for i, z in seen)


def test_window_sampling_has_explicit_start_and_end_mass():
    rng = random.Random(42)
    samples = [sample_window_start(rng, 22, 0.25, 0.25) for _ in range(10000)]
    assert set(samples) == set(range(23))
    for index in (0, 22):
        assert samples.count(index) / len(samples) == pytest.approx(0.25, abs=0.015)
    assert sample_window_start(rng, 0, 0.25, 0.25) == 0
    assert sample_window_start(rng, 1, 1, 0) == 0
    assert sample_window_start(rng, 1, 0, 1) == 1
    assert sample_window_start(rng, 1, 0, 0) in (0, 1)


def test_cfg_delta_gives_gradients_even_with_identical_guided_velocities():
    x = torch.ones(1, 3, 1)
    mask = torch.tensor([[0.0, 1.0, 1.0]])
    delta = torch.nn.Parameter(torch.ones(3, 1, 3, 1))
    terms = rollout_window(
        x, mask, torch.linspace(1.0, 0, 4),
        lambda z, i: Prediction(z, delta[i]),
        lambda z, i: Prediction(z, torch.zeros_like(z)),
        start=0, length=3, student_prefix=False, spatial_tokens=1,
    )
    assert terms["rollout_kd"].item() == terms["path"].item() == 0
    assert terms["cfg_delta"].item() == 1
    terms["cfg_delta"].backward()
    assert not delta.grad[:, :, 0].any()
    assert (delta.grad[:, :, 1:] > 0).all()


@pytest.mark.parametrize("span", [0.027, 0.33])
def test_constant_velocity_error_has_the_same_path_loss_for_early_and_late_windows(span):
    x = torch.zeros(1, 3, 1)
    terms = rollout_window(
        x, torch.ones(1, 3), torch.linspace(1, 1 - span, 4),
        lambda z, i: Prediction(torch.full_like(z, 0.5), z),
        lambda z, i: Prediction(torch.zeros_like(z), z),
        start=0, length=3, student_prefix=False, spatial_tokens=1,
    )
    assert terms["path"].item() == pytest.approx(0.125)


def test_first_window_trains_prompt_response_at_the_serving_cfg(mini, monkeypatch):
    trainer, rec = mini
    cfg = trainer.config
    trainer.config = replace(cfg, training=replace(
        cfg.training, rollout_first_probability=1.0, rollout_last_probability=0.0,
        cfg_delta_weight=2.5,
    ))
    scales = []
    original = trainer._field

    def observe(*args):
        scales.append(args[-1])
        return original(*args)

    monkeypatch.setattr(trainer, "_field", observe)
    with torch.no_grad():
        trainer.student.caption_projection.linear_1.weight.mul_(0.5)
    result = trainer._rollout_loss(rec, torch.randn(1, 4, 3, 2, 2), random.Random(4))
    assert scales == [cfg.generation.guidance_scale] * 2
    assert result["first_cfg_delta"].item() == result["cfg_delta"].item() > 0
    expected = (result["rollout_kd"] + 2.5 * result["cfg_delta"]
                + cfg.training.trajectory_weight * result["path"]
                + cfg.training.temporal_weight * result["temporal"])
    torch.testing.assert_close(result["loss"], expected)
    result["cfg_delta"].backward()
    assert trainer.student.caption_projection.linear_1.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in trainer.teacher.parameters())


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
    for key in ("rollout_kd", "cfg_delta", "path", "temporal"):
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
    assert replace(cfg, previews=()).digest() == cfg.digest()
    assert replace(cfg, previews=(replace(cfg.previews[0], prompt="A different scene"),)).digest() == cfg.digest()
    assert replace(cfg, training=replace(cfg.training, rollout_window=1)).digest() != cfg.digest()
    assert replace(cfg, generation=replace(cfg.generation, width=768)).digest() != cfg.digest()
    assert replace(cfg, training=replace(cfg.training, ema_decay=0)).digest() != cfg.digest()


class Decode(torch.nn.Module):
    config = SimpleNamespace(scaling_factor=1.0, timestep_conditioning=False)
    latents_mean, latents_std = torch.zeros(4), torch.ones(4)
    spatial_compression_ratio, temporal_compression_ratio = 32, 8

    def decode(self, value, timestep, return_dict):
        return (value[:, :3] * 0.1,)


class Distance(torch.nn.Module):
    def forward(self, a, b):
        return (a - b).abs().mean()


def test_fixed_controls_are_real_mp4s_and_do_not_enter_selection(mini, tmp_path, monkeypatch):
    trainer, rec = mini
    cfg = trainer.config
    assert [p.image.name for p in cfg.previews] == ["times_square_512_square.jpg", "girl_project_crop_512x512.jpg"]
    trainer.config = replace(
        cfg, project=replace(cfg.project, workspace=tmp_path),
        generation=replace(cfg.generation, height=64, width=64, inference_steps=4),
    )

    class PreviewVAE(Decode):
        device = torch.device("cpu")

        def encode(self, pixels):
            small = pixels[..., ::32, ::32]
            return SimpleNamespace(latents=torch.cat((small, small[:, :1]), dim=1))

        def decode(self, value, timestep, return_dict):
            return (torch.nn.functional.interpolate(value[:, :3], size=(49, 64, 64)),)

    trainer.pipe.vae = PreviewVAE()
    trainer.lpips = Distance()
    trainer.validation_records = [rec]
    trainer._teacher_references = {}
    trainer.best_validation = float("inf")
    trainer.ema = copy.deepcopy(trainer.student).eval().requires_grad_(False)
    negative = trainer.cfg_negative["prompt_embeds"][None]
    mask = trainer.cfg_negative["prompt_mask"][None]
    monkeypatch.setattr(trainer.pipe, "encode_prompt", lambda **kw: (negative + 1, mask, None, None))
    trainer.fixed_previews = FixedPreviews(trainer.config, trainer.pipe, negative, mask)
    rng = torch.get_rng_state()
    metrics = trainer.validate()
    assert torch.equal(rng, torch.get_rng_state())
    assert metrics["i2v_count"] == 1 and metrics["validation_loss"] == pytest.approx(0)
    assert len(trainer._teacher_references) == 2
    folder = tmp_path / "previews"
    for name in ("times_square", "person"):
        for variant in ("teacher", "online", "ema", "best"):
            with av.open(str(folder / f"{name}-{variant}.mp4")) as clip:
                assert clip.streams.video[0].average_rate == 25
                assert sum(1 for _ in clip.decode(video=0)) == 50
        assert (folder / f"{name}-best.mp4").read_bytes() == (
            folder / f"{name}-{metrics['variant']}.mp4"
        ).read_bytes()


def test_fixed_controls_backfill_the_real_best_and_reuse_cached_videos(mini, tmp_path, monkeypatch):
    trainer, _ = mini
    cfg = replace(trainer.config, project=replace(trainer.config.project, workspace=tmp_path))
    neg = trainer.cfg_negative["prompt_embeds"][None]
    mask = trainer.cfg_negative["prompt_mask"][None]
    monkeypatch.setattr(trainer.pipe, "encode_prompt", lambda **kw: (neg, mask, None, None))
    controls = FixedPreviews(cfg, trainer.pipe, neg, mask)
    candidate = copy.deepcopy(trainer.student).eval().requires_grad_(False)
    candidate.proj_out.bias.fill_(1)
    candidate.save_pretrained(tmp_path / "best")
    online = copy.deepcopy(candidate)
    online.proj_out.bias.fill_(2)
    calls = []

    def render(pipe, model, label, staging):
        calls.append(label)
        for case in cfg.previews:
            (staging / f"{case.name}-{label}.mp4").write_text(str(int(model.proj_out.bias[0])))

    monkeypatch.setattr(controls, "_render", render)
    metrics = dict(step=2000, best_step=1000, new_best=False, variant="online")
    controls.publish(trainer.pipe, candidate, {"online": online}, metrics)
    assert calls == ["teacher", "online", "best"]
    assert (controls.folder / "person-best.mp4").read_text() == "1"
    assert (controls.folder / "person-online.mp4").read_text() == "2"
    calls.clear()
    controls.publish(trainer.pipe, candidate, {"online": online}, dict(metrics, step=3000))
    assert calls == ["online"]
    assert json.loads((controls.folder / "fixed.json").read_text())["best_step"] == 1000


@pytest.mark.parametrize("winner", ["online", "ema"])
def test_validation_selects_and_exports_only_the_best_i2v_candidate(mini, tmp_path, winner):
    trainer, rec = mini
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
    trainer.ema = copy.deepcopy(trainer.student).eval().requires_grad_(False)
    loser = trainer.student if winner == "ema" else trainer.ema
    with torch.no_grad():
        loser.proj_out.bias.add_(0.1)
    before = trainer.student.proj_out.bias.detach().clone()
    values = trainer.validate()
    assert values["validation_loss"] == pytest.approx(0, abs=1e-8)
    assert values["variant"] == winner and values["new_best"]
    assert values["i2v_count"] == 1 and "t2v_count" not in values
    assert len(trainer._teacher_references) == values["seeds_per_sample"] == 2
    targets = [r[0] for r in trainer._teacher_references.values()]
    assert not torch.equal(targets[0], targets[1])
    marker = json.loads((tmp_path / "best" / "COMMITTED").read_text())
    assert marker["variant"] == winner and marker["step"] == trainer.cursor.update
    restored = LTXVideoTransformer3DModel.from_pretrained(tmp_path / "best", local_files_only=True)
    torch.testing.assert_close(restored.proj_out.bias, trainer.teacher.proj_out.bias)
    preview = (tmp_path / "previews" / f"i2v-{winner}-latest.jpg").read_bytes()
    assert (tmp_path / "best" / "preview.jpg").read_bytes() == preview
    assert (tmp_path / "previews" / "i2v-latest.jpg").read_bytes() == preview
    assert torch.equal(before, trainer.student.proj_out.bias)
    assert trainer.student.training
    with torch.no_grad():
        trainer.student.proj_out.bias.add_(0.1)
        trainer.ema.proj_out.bias.add_(0.1)
    trainer.cursor.update += 1
    later = trainer.validate()
    assert later["validation_loss"] > values["validation_loss"]
    assert not later["new_best"] and later["best_step"] == marker["step"]
    assert len(trainer._teacher_references) == 2
    assert json.loads((tmp_path / "best" / "COMMITTED").read_text()) == marker
    assert trainer.student.training


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="BF16 CUDA")
def test_cuda_i2v_training_export_and_resume(mini, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from generate import resolve_weights

    base, record = mini
    cfg = base.config
    cfg = replace(
        cfg,
        project=replace(cfg.project, workspace=tmp_path),
        previews=(),
        generation=replace(cfg.generation, width=64, height=64, frames=17),
        validation=replace(cfg.validation, samples=1, inference_steps=25),
        training=replace(cfg.training, rollout_probability=1, rollout_ramp_updates=1,
                         rollout_first_probability=1, rollout_last_probability=0),
    )
    record = dict(record, split="validation", split_group="held", height=64, width=64,
                  frames=17, caption="A bird flies.")
    torch.save({"version": DATA_VERSION, "records": [record]}, tmp_path / "validation.pt")
    torch.save(dict(base.empty_prompt, version=DATA_VERSION, max_sequence_length=128),
               tmp_path / "empty_prompt.pt")
    monkeypatch.setattr("ltx09b.trainer.lpips.LPIPS", lambda **kwargs: Distance())

    def create():
        pipe = SimpleNamespace(
            transformer=copy.deepcopy(base.teacher), scheduler=base.pipe.scheduler,
            vae=Decode(), vae_temporal_compression_ratio=8, vae_spatial_compression_ratio=32,
            text_encoder=torch.nn.Identity(),
            encode_prompt=lambda **kwargs: (
                base.cfg_negative["prompt_embeds"][None].cuda().bfloat16(),
                base.cfg_negative["prompt_mask"][None].cuda(), None, None,
            ),
        )
        student = copy.deepcopy(base.student)
        with torch.no_grad():
            student.caption_projection.linear_1.weight.mul_(0.6)
        return DistillationTrainer(cfg, pipe, student, StateDB(tmp_path / "state.sqlite"))

    trainer = create()
    try:
        smoke = trainer.smoke_test()
        assert smoke["grad_norm"] > 0 and trainer.cursor.update == 0
        for _ in range(2):
            terms = trainer.compute_loss(dict(record, split="train", sample_id="train"))
            assert terms["first_cfg_delta"].isfinite()
            terms["loss"].backward()
            trainer._optimizer_step(1)
        scores = trainer.validate()
        trainer._checkpoint()
        choice, exported = resolve_weights(cfg, "auto")
        assert choice.source == "best" and choice.variant == scores["variant"]
        assert exported.dtype == torch.bfloat16
        source = trainer.ema if choice.variant == "ema" else trainer.student
        assert torch.equal(exported.proj_out.weight, source.proj_out.weight.cpu().bfloat16())
        assert trainer.ema.dtype == trainer.student.dtype == torch.float32
        average = trainer.ema.proj_out.weight.cpu().clone()
    finally:
        trainer.close()

    resumed = create()
    try:
        assert resumed.best_step == resumed.cursor.update == 2
        assert resumed.best_validation == scores["validation_loss"]
        assert torch.equal(resumed.ema.proj_out.weight.cpu(), average)
    finally:
        resumed.close()
