from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import random
import shutil
import warnings
from pathlib import Path

import lpips
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import LTXImageToVideoPipeline, LTXVideoTransformer3DModel
from PIL import Image

from .backup import backup_workspace
from .checkpoint import CheckpointManager, TrainingCursor
from .config import TrainConfig
from .distill import (
    Prediction,
    condition,
    euler_step,
    masked_mean,
    pack_latents,
    rollout_window,
    sample_window_start,
    unpack_latents,
)
from .model import restore_student
from .packs import ensure_validation_pack, iter_pack_records
from .previews import FixedPreviews
from .state import StateDB


def stateless_seed(*values: object) -> int:
    text = ":".join(str(value) for value in values)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big")


def shifted_sigma(generator: torch.Generator, mu: float, device: torch.device) -> torch.Tensor:
    normal = torch.randn((), generator=generator, device=device)
    sigma = torch.sigmoid(normal)
    shift = math.exp(mu)
    return shift / (shift + (1.0 / sigma - 1.0))


def calculate_shift(
    sequence_length: int,
    base_sequence_length: int,
    max_sequence_length: int,
    base_shift: float,
    max_shift: float,
) -> float:
    slope = (max_shift - base_shift) / (
        max_sequence_length - base_sequence_length
    )
    intercept = base_shift - slope * base_sequence_length
    return sequence_length * slope + intercept


class DistillationTrainer:
    ema: LTXVideoTransformer3DModel | None = None
    fixed_previews: FixedPreviews | None = None

    def __init__(
        self,
        config: TrainConfig,
        pipe: LTXImageToVideoPipeline,
        student: LTXVideoTransformer3DModel,
        state: StateDB,
    ):
        self.config = config
        self.pipe = pipe
        self.state = state
        self.device = torch.device("cuda")
        self.dtype = torch.bfloat16
        self.teacher = pipe.transformer.to(self.device, self.dtype).eval()
        self.teacher.requires_grad_(False)
        self.student = restore_student(student).to(self.device, torch.float32).train()
        if config.training.ema_decay:
            self.ema = copy.deepcopy(self.student).requires_grad_(False).eval()
        self.student.enable_gradient_checkpointing()
        self.pipe.vae.requires_grad_(False)
        self.pipe.vae.eval()
        self.pipe.vae.to("cpu")
        self.empty_prompt = torch.load(
            config.project.workspace / "empty_prompt.pt", map_location="cpu", weights_only=True
        )
        # Use the same negative branch in CFG distillation, validation and preview.
        self.pipe.text_encoder.to(self.device).eval()
        with torch.no_grad():
            neg, neg_mask, _, _ = self.pipe.encode_prompt(
                prompt=[config.generation.negative_prompt], do_classifier_free_guidance=False,
                max_sequence_length=self.empty_prompt["max_sequence_length"], device=self.device, dtype=self.dtype,
            )
        length = int(neg_mask[0].sum())
        self.cfg_negative = {"prompt_embeds": neg[0, :length], "prompt_mask": neg_mask[0, :length].bool()}
        if config.previews:
            self.fixed_previews = FixedPreviews(config, pipe, neg, neg_mask)
        self.pipe.text_encoder.to("cpu")
        self.optimizer = torch.optim.AdamW(
            self.student.parameters(),
            lr=config.training.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=config.training.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            self._lr_multiplier,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.checkpoints = CheckpointManager(
            config.project.workspace / "checkpoints",
            config.digest(),
        )
        loaded = self.checkpoints.load(
            self.student,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.device,
            ema=self.ema,
        )
        if (
            loaded is None
            and int(state.get_metadata("committed_step", 0)) > 0
        ):
            raise RuntimeError("No valid checkpoint remains for this non-empty run")
        self.cursor = loaded.cursor if loaded else TrainingCursor()
        if loaded is None:
            self.state.reconcile_checkpoint(0, [], None)
        else:
            # load_state_dict copies parameters but RoPE has no persistent
            # tensors. Resume with the head selection of the saved model.
            saved_config = json.loads((loaded.path / "student" / "config.json").read_text())
            for model in (self.student, self.ema):
                if model is not None:
                    model.register_to_config(_ltx09b_rope=saved_config.get("_ltx09b_rope"))
                    restore_student(model)
            dataset_state = loaded.payload["dataset_state"]
            for source in ("openvid", "finevideo"):
                expected = dataset_state[f"{source}_revision"]
                actual = self.state.get_metadata(f"{source}_revision")
                if expected != actual:
                    raise RuntimeError(f"{source} dataset revision changed")
            self.state.reconcile_checkpoint(
                self.cursor.update,
                dataset_state.get("consumed_pack_ids", []),
                self.cursor.pack_id,
            )
        self.validation_records = ensure_validation_pack(config, state)
        best = config.project.workspace / "best"
        previous = best.with_name("best.previous")
        if not best.exists() and previous.is_dir():
            previous.replace(best)
        self.best_validation, self.best_step = float("inf"), 0
        if (best / "COMMITTED").exists():
            marker = json.loads((best / "COMMITTED").read_text())
            if marker["config_digest"] != config.digest():
                raise RuntimeError("Best weights do not belong to this I2V run")
            previous_metrics = json.loads((best / "metrics.json").read_text())
            self.best_validation = previous_metrics["validation_loss"]
            self.best_step = previous_metrics["step"]
        self.lpips = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        self.lpips.requires_grad_(False)
        scheduler_config = self.pipe.scheduler.config
        self.scheduler_config = {
            "base_sequence_length": int(
                scheduler_config.get("base_image_seq_len", 256)
            ),
            "max_sequence_length": int(
                scheduler_config.get("max_image_seq_len", 4096)
            ),
            "base_shift": float(scheduler_config.get("base_shift", 0.5)),
            "max_shift": float(scheduler_config.get("max_shift", 1.15)),
        }
        self._schedules = {}
        self._teacher_references = {}  # CPU only, one per (video, seed)

    def close(self) -> None:
        self.state.close()
        del self.optimizer
        del self.scheduler
        del self.teacher
        del self.student
        self.ema = None
        self.fixed_previews = None
        self._teacher_references.clear()
        del self.pipe
        gc.collect()
        torch.cuda.empty_cache()

    def _lr_multiplier(self, update: int) -> float:
        training = self.config.training
        if update < training.warmup_updates:
            return (update + 1) / max(1, training.warmup_updates)
        progress = (update - training.warmup_updates) / max(
            1,
            training.max_updates - training.warmup_updates,
        )
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return training.min_learning_rate_ratio + (
            1.0 - training.min_learning_rate_ratio
        ) * cosine

    def _task_weight(self) -> float:
        if self.cursor.update < self.config.training.repair_updates:
            return self.config.training.task_loss_weight_repair
        return self.config.training.task_loss_weight_main

    def _prompt(
        self,
        record: dict,
        validation: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        drop = (
            not validation
            and
            stateless_seed(
                self.config.project.seed,
                record["sample_id"],
                self.cursor.update,
                "caption",
            )
            / float(2**64)
            < self.config.training.caption_dropout
        )
        source = self.empty_prompt if drop else record
        embeds = source["prompt_embeds"].unsqueeze(0).to(
            self.device,
            self.dtype,
        )
        mask = source["prompt_mask"].unsqueeze(0).to(self.device)
        return embeds, mask

    def _schedule(self, tokens: int):
        if tokens not in self._schedules:
            scheduler = copy.deepcopy(self.pipe.scheduler)
            steps = self.config.validation.inference_steps
            scheduler.set_timesteps(
                sigmas=np.linspace(1.0, 1.0 / steps, steps),
                device=self.device, mu=calculate_shift(tokens, **self.scheduler_config),
            )
            self._schedules[tokens] = (scheduler.timesteps, scheduler.sigmas.to(self.device))
        return self._schedules[tokens]

    def _forward(
        self,
        model: LTXVideoTransformer3DModel,
        tokens: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_mask: torch.Tensor,
        latent_shape: torch.Size,
        fps: int,
    ) -> torch.Tensor:
        return model(
            hidden_states=tokens.to(prompt_embeds.dtype),
            encoder_hidden_states=prompt_embeds,
            timestep=timesteps,
            encoder_attention_mask=prompt_mask,
            num_frames=latent_shape[2],
            height=latent_shape[3],
            width=latent_shape[4],
            rope_interpolation_scale=(
                self.pipe.vae_temporal_compression_ratio / fps,
                self.pipe.vae_spatial_compression_ratio,
                self.pipe.vae_spatial_compression_ratio,
            ),
            return_dict=False,
        )[0].float()

    def compute_loss(
        self,
        record: dict,
        validation: bool = False,
    ) -> dict[str, torch.Tensor]:
        clean = record["latents"].unsqueeze(0).to(
            self.device,
            torch.float32,
        )
        rng = random.Random(stateless_seed(
            self.config.project.seed, record["sample_id"],
            "validation" if validation else self.cursor.update, "objective",
        ))
        generator = torch.Generator(device=self.device).manual_seed(
            stateless_seed(
                self.config.project.seed,
                record["sample_id"],
                0 if validation else self.cursor.update,
                "noise",
            )
        )
        sequence_length = clean.shape[2] * clean.shape[3] * clean.shape[4]
        noise = torch.randn(
            clean.shape,
            generator=generator,
            device=self.device,
            dtype=clean.dtype,
        )
        training = self.config.training
        ramp = min(1.0, (self.cursor.update + 1) / max(1, training.rollout_ramp_updates))
        if (not validation and record["mode"] != "image"
                and rng.random() < training.rollout_probability * ramp):
            return self._rollout_loss(record, noise, rng)

        prompt_embeds, prompt_mask = self._prompt(record, validation)
        if rng.random() < 0.5:
            # The continuous sampler almost never sees the pure-noise first step
            # and doesn't include the scheduler's terminal shift.
            times, sigmas = self._schedule(sequence_length)
            index = rng.randrange(len(times))
            sigma, timestep = sigmas[index], times[index]
        else:
            sigma = shifted_sigma(generator, calculate_shift(sequence_length, **self.scheduler_config), self.device)
            timestep = sigma * self.pipe.scheduler.config.num_train_timesteps
        noisy = (1.0 - sigma) * clean + sigma * noise
        tokens, generated_mask = condition(noisy, record)
        token_timesteps = timestep * generated_mask
        flow_target = pack_latents(noise - clean)

        with torch.no_grad(), torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            teacher_prediction = self._forward(
                self.teacher,
                tokens,
                token_timesteps,
                prompt_embeds,
                prompt_mask,
                clean.shape,
                self.config.data.target_fps,
            )
        with torch.autocast(self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32):
            student_prediction = self._forward(
                self.student,
                tokens,
                token_timesteps,
                prompt_embeds,
                prompt_mask,
                clean.shape,
                self.config.data.target_fps,
            )

        kd = masked_mean((student_prediction - teacher_prediction).square(), generated_mask)
        task = masked_mean((student_prediction - flow_target).square(), generated_mask)
        task_weight = self._task_weight()
        total = (1.0 - task_weight) * kd + task_weight * task
        return {"loss": total, "kd": kd, "task": task}

    def _padded_prompts(
        self,
        record: dict,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        positive = record["prompt_embeds"].to(self.device, self.dtype)
        positive_mask = record["prompt_mask"].to(self.device)
        negative = self.cfg_negative["prompt_embeds"]
        negative_mask = self.cfg_negative["prompt_mask"]
        length = max(positive.shape[0], negative.shape[0])

        def pad(value: torch.Tensor, target: int) -> torch.Tensor:
            return F.pad(value, (0, 0, 0, target - value.shape[0]))

        def pad_mask(value: torch.Tensor, target: int) -> torch.Tensor:
            return F.pad(value, (0, target - value.shape[0]))

        return (
            pad(positive, length).unsqueeze(0),
            pad_mask(positive_mask, length).unsqueeze(0),
            pad(negative, length).unsqueeze(0),
            pad_mask(negative_mask, length).unsqueeze(0),
        )

    def _field(self, model, record, shape, times, mask, scale):
        # A single paired forward gives both the guided velocity and the
        # direction contributed by the prompt, even at training scale 1.
        pos, pos_mask, neg, neg_mask = self._padded_prompts(record)
        text = torch.cat((neg, pos))
        text_mask = torch.cat((neg_mask, pos_mask))
        time_mask = torch.cat((mask, mask))
        # Only the trainable student has FP32 master weights. BF16 validation
        # models run in the same precision as the exported Diffusers pipeline.
        amp = self.dtype != torch.float32 and model.dtype == torch.float32

        def predict(tokens, i):
            with torch.autocast(self.device.type, dtype=self.dtype, enabled=amp):
                pred = self._forward(
                    model, torch.cat((tokens, tokens)),
                    times[i] * time_mask, text, text_mask, shape, self.config.data.target_fps,
                )
            negative, positive = pred.chunk(2)
            delta = positive - negative
            return Prediction(positive if scale == 1 else negative + scale * delta, delta)

        return predict

    def _rollout_loss(self, record, noise, rng):
        training = self.config.training
        state, mask = condition(noise, record)
        times, sigmas = self._schedule(state.size(1))
        window = training.rollout_window
        start = sample_window_start(
            rng, len(times) - window,
            training.rollout_first_probability, training.rollout_last_probability,
        )
        scale = self.config.generation.guidance_scale if start == 0 else rng.uniform(*training.rollout_cfg)
        terms = rollout_window(
            state, mask, sigmas,
            self._field(self.student, record, noise.shape, times, mask, scale),
            self._field(self.teacher, record, noise.shape, times, mask, scale),
            start=start, length=window, student_prefix=rng.random() < training.student_prefix_probability,
            spatial_tokens=noise.size(-1) * noise.size(-2),
        )
        loss = (
            terms["rollout_kd"] + training.cfg_delta_weight * terms["cfg_delta"]
            + training.trajectory_weight * terms["path"] + training.temporal_weight * terms["temporal"]
        )
        if start == 0:
            terms["first_cfg_delta"] = terms["cfg_delta"]  # diagnostic, not another loss
        return {"loss": loss, **terms}

    @torch.no_grad()
    def _endpoint(
        self,
        model: LTXVideoTransformer3DModel,
        record: dict,
        initial: torch.Tensor,
    ) -> torch.Tensor:
        latent_shape = initial.shape
        packed, mask = condition(initial, record)
        times, sigmas = self._schedule(packed.size(1))
        field = self._field(model, record, latent_shape, times, mask, self.config.validation.guidance_scale)
        for i in range(len(times)):
            packed = euler_step(packed, field(packed, i).velocity, sigmas[i + 1] - sigmas[i], mask)
        return unpack_latents(
            packed,
            latent_shape[2],
            latent_shape[3],
            latent_shape[4],
        )

    @torch.no_grad()
    def _decode_frames(self, latents: torch.Tensor) -> torch.Tensor:
        vae = self.pipe.vae.to(self.device, self.dtype)
        mean = vae.latents_mean.view(1, -1, 1, 1, 1).to(
            latents.device,
            latents.dtype,
        )
        std = vae.latents_std.view(1, -1, 1, 1, 1).to(
            latents.device,
            latents.dtype,
        )
        value = latents * std / vae.config.scaling_factor + mean
        timestep = None
        if vae.config.timestep_conditioning:
            timestep = torch.zeros(
                value.shape[0],
                device=self.device,
                dtype=self.dtype,
            )
        video = vae.decode(
            value.to(self.dtype),
            timestep,
            return_dict=False,
        )[0]
        last = video.shape[2] - 1
        # Score motion throughout the clip, never the supplied image at index 0.
        indices = sorted({max(1, round(i * last / 6)) for i in range(1, 7)})
        frames = video[:, :, indices].permute(0, 2, 1, 3, 4)
        frames = frames.reshape(-1, 3, frames.shape[-2], frames.shape[-1])
        return F.interpolate(
            frames.float(),
            size=tuple(max(1, round(256 * side / max(frames.shape[-2:]))) for side in frames.shape[-2:]),
            mode="bilinear",
            align_corners=False,
        ).clamp(-1.0, 1.0)

    @torch.no_grad()
    def endpoint_metrics(
        self,
        record: dict,
        student: LTXVideoTransformer3DModel,
        seed_index: int,
        preview: Path | None = None,
    ) -> dict[str, float]:
        clean = record["latents"].unsqueeze(0)
        sample_id = record["sample_id"]
        seed = stateless_seed(self.config.project.seed, sample_id, "validation-endpoint", seed_index)
        # CPU RNG keeps the same noise even across GPUs with different SM counts.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        initial = torch.randn(clean.shape, generator=generator, device="cpu", dtype=torch.float32).to(self.device)

        def decode(z):
            # Some LTX VAE variants inject noise. Pair it too, without
            # perturbing the RNG sequence restored with the optimizer.
            with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
                torch.random.default_generator.manual_seed(seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed(seed)
                return self._decode_frames(z)

        key = (sample_id, seed)
        if key not in self._teacher_references:
            target = self._endpoint(self.teacher, record, initial)
            self._teacher_references[key] = (target.cpu(), decode(target).cpu())
        teacher_endpoint, teacher_frames = (v.to(self.device) for v in self._teacher_references[key])
        student_endpoint = self._endpoint(student, record, initial)
        # Do not reward the student for the first I2V latent: it is copied.
        endpoint_mse = F.mse_loss(student_endpoint[:, :, 1:], teacher_endpoint[:, :, 1:])
        motion_error = F.l1_loss(student_endpoint.diff(dim=2), teacher_endpoint.diff(dim=2))
        student_frames = decode(student_endpoint)
        perceptual = self.lpips(student_frames, teacher_frames).mean()
        if preview is not None:
            rows = [torch.cat(list(frames.unbind()), dim=-1) for frames in (teacher_frames, student_frames)]
            rgb = torch.cat(rows, dim=-2).permute(1, 2, 0).add(1).mul(127.5).round().byte().cpu().numpy()
            preview.parent.mkdir(exist_ok=True)
            tmp = preview.with_suffix(".tmp")
            Image.fromarray(rgb).save(tmp, format="JPEG", quality=92)
            tmp.replace(preview)
        return {
            "endpoint_mse": float(endpoint_mse.cpu()),
            "endpoint_lpips": float(perceptual.cpu()),
            "endpoint_motion_error": float(motion_error.cpu()),
        }

    def _optimizer_step(self, divisor: int) -> None:
        for parameter in self.student.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(divisor)
        torch.nn.utils.clip_grad_norm_(
            self.student.parameters(),
            self.config.training.max_grad_norm,
            error_if_nonfinite=True,
        )
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.cursor.update += 1
        if self.ema is not None:
            # Start with the first optimized model, not the untrained initialization.
            # The warmup depends only on the checkpointed update counter.
            blend = max(1.0 - self.config.training.ema_decay, 10.0 / (9 + self.cursor.update))
            with torch.no_grad():
                for avg, live in zip(self.ema.parameters(), self.student.parameters(), strict=True):
                    avg.lerp_(live, blend)
        self.cursor.microbatch = 0
        self.cursor.phase = (
            "repair"
            if self.cursor.update < self.config.training.repair_updates
            else "main"
        )

    def _checkpoint(self) -> Path:
        dataset_state = {
            "openvid_revision": self.state.get_metadata("openvid_revision"),
            "finevideo_revision": self.state.get_metadata("finevideo_revision"),
            "consumed_pack_ids": [
                row["pack_id"]
                for row in self.state.packs_with_status(
                    "consumed_pending_checkpoint"
                )
            ],
        }
        path = self.checkpoints.save(
            self.student,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.cursor,
            dataset_state,
            ema=self.ema,
        )
        self.state.mark_checkpoint_committed(self.cursor.update)
        protected_packs = self.checkpoints.referenced_pack_ids()
        oldest_step = self.checkpoints.oldest_retained_step()
        for pack in self.state.reclaimable_packs():
            if pack["pack_id"] in protected_packs:
                continue
            if (
                pack["consumed_step"] is None
                or pack["consumed_step"] > oldest_step
            ):
                continue
            Path(pack["path"]).unlink(missing_ok=True)
            self.state.set_pack_status(pack["pack_id"], "deleted")
        return path

    def _backup_workspace(self) -> None:
        backup_workspace(self.config, self.state, self.cursor.update)

    def _save_best(self, candidate: LTXVideoTransformer3DModel, metrics: dict, preview: Path) -> None:
        target = self.config.project.workspace / "best"
        temporary = target.with_name("best.tmp")
        shutil.rmtree(temporary, ignore_errors=True)
        candidate.save_pretrained(temporary, safe_serialization=True)
        shutil.copyfile(preview, temporary / "preview.jpg")
        (temporary / "metrics.json").write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8",
        )
        (temporary / "COMMITTED").write_text(
            json.dumps({
                "config_digest": self.config.digest(), "step": self.cursor.update,
                "variant": metrics["variant"],
            }),
            encoding="utf-8",
        )
        previous = target.with_name("best.previous")
        shutil.rmtree(previous, ignore_errors=True)
        if target.exists():
            target.replace(previous)
        temporary.replace(target)
        self.best_validation = metrics["validation_loss"]
        self.best_step = self.cursor.update
        shutil.rmtree(previous, ignore_errors=True)

    def _score_i2v(
        self, candidate: LTXVideoTransformer3DModel, records: list[dict], preview: Path,
    ) -> dict[str, float]:
        rows = [
            self.endpoint_metrics(
                record, candidate, seed_index, preview if i == 0 and seed_index == 0 else None
            )
            for i, record in enumerate(records)
            for seed_index in range(self.config.validation.seeds_per_sample)
        ]
        scores = {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}
        scores["validation_loss"] = (
            scores["endpoint_lpips"] + 0.25 * scores["endpoint_mse"]
            + 0.10 * scores["endpoint_motion_error"]
        )
        if not math.isfinite(scores["validation_loss"]):
            raise FloatingPointError(f"Non-finite I2V validation at update {self.cursor.update}")
        return scores

    @torch.no_grad()
    def validate(self) -> dict:
        records = [r for r in self.validation_records if r["mode"] == "i2v"]
        if not records:
            raise ValueError("Selection requires held-out image + prompt examples")
        was_training = self.student.training
        self.student.eval()
        totals = {"kd": 0.0, "task": 0.0}
        sources = {"online": self.student}
        if self.ema is not None:
            sources["ema"] = self.ema
        folder = self.config.project.workspace / "previews"
        previews = {name: folder / f"i2v-{name}-latest.jpg" for name in sources}
        try:
            # Single-step diagnostics always describe the live training weights.
            for record in records:
                losses = self.compute_loss(record, validation=True)
                for key in totals:
                    totals[key] += losses[key].item()

            # Never round-trip live optimizer or EMA parameters through BF16.
            # Reuse one serving-precision model for both candidates and export.
            candidate = copy.deepcopy(self.student).requires_grad_(False).to(dtype=self.dtype)
            scores = {}
            for variant, source in sources.items():
                if source is not self.student:
                    candidate.load_state_dict(source.state_dict())
                scores[variant] = self._score_i2v(candidate, records, previews[variant])
            winner = min(scores, key=lambda name: scores[name]["validation_loss"])
            metrics = {
                "step": self.cursor.update, "variant": winner,
                "cfg": self.config.validation.guidance_scale,
                "i2v_count": len(records), "seeds_per_sample": self.config.validation.seeds_per_sample,
                **{k: v / len(records) for k, v in totals.items()},
                **{f"{k}_validation_loss": v["validation_loss"] for k, v in scores.items()},
                **scores[winner],
            }
            latest = folder / "i2v-latest.jpg"
            temp = latest.with_suffix(".tmp")
            shutil.copyfile(previews[winner], temp)
            temp.replace(latest)
            metrics["new_best"] = metrics["validation_loss"] < self.best_validation
            if metrics["new_best"]:
                candidate.load_state_dict(sources[winner].state_dict())
                self._save_best(candidate, metrics, latest)
            metrics["best_step"] = self.best_step
            metrics["best_validation_loss"] = self.best_validation
            if self.fixed_previews is not None:
                try:
                    self.fixed_previews.publish(self.pipe, candidate, sources, metrics)
                except (OSError, RuntimeError, ValueError, ImportError) as error:
                    # A missing codec or failed MP4 export must not lose an optimizer boundary.
                    warnings.warn(f"Fixed video previews failed at step {self.cursor.update}: {error}", stacklevel=2)
        finally:
            self.pipe.vae.to("cpu")
            self.student.train(was_training)
        logdir = self.config.project.workspace / "logs"
        logdir.mkdir(exist_ok=True)
        with (logdir / "validation.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(metrics), file=log)
        return metrics

    def smoke_test(self) -> dict[str, float]:
        record = self.validation_records[0]
        seed = stateless_seed(self.config.project.seed, "smoke-test")
        noise = torch.randn(
            (1, *record["latents"].shape), device=self.device,
            generator=torch.Generator(device=self.device).manual_seed(seed),
        )
        self.student.train()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats(self.device)
        try:
            regular = self.compute_loss(record, validation=True)["loss"]
            regular.backward()
            self.optimizer.zero_grad(set_to_none=True)
            terms = self._rollout_loss(record, noise, random.Random(seed))
            terms["loss"].backward()
            norm = torch.nn.utils.clip_grad_norm_(self.student.parameters(), float("inf"), error_if_nonfinite=True)
            if norm.item() == 0:
                raise RuntimeError("Rollout did not produce a student gradient")
            result = {
                "regular_loss": regular.item(),
                "grad_norm": norm.item(),
                **{k: v.item() for k, v in terms.items()},
            }
            self.optimizer.zero_grad(set_to_none=True)
            candidate = copy.deepcopy(self.student).eval().requires_grad_(False).to(dtype=self.dtype)
            preview = self.config.project.workspace / "previews" / "i2v-smoke.jpg"
            result.update(self.endpoint_metrics(record, candidate, seed_index=0, preview=preview))
            result["peak_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
            return result
        finally:
            self.student.train()
            self.pipe.vae.to("cpu")
            self.optimizer.zero_grad(set_to_none=True)

    def train_pack(self, pack_row: object) -> bool:
        pack_id = pack_row["pack_id"]
        path = Path(pack_row["path"])
        start = self.cursor.record_offset if self.cursor.pack_id == pack_id else 0
        self.cursor.pack_id = pack_id
        self.state.set_pack_status(pack_id, "leased")
        accumulated = 0
        training = self.config.training
        running, counts = {}, {}

        for index, record in iter_pack_records(path, start):
            self.cursor.record_offset = index + 1
            at_end = self.cursor.record_offset == pack_row["records"]
            if record["split"] == "train":
                losses = self.compute_loss(record)
                losses["loss"].backward()
                for name, value in losses.items():
                    running[name] = running.get(name, 0.0) + value.detach().item()
                    counts[name] = counts.get(name, 0) + 1
                del losses
                accumulated += 1
                self.cursor.microbatch = accumulated

            updated = accumulated > 0 and (accumulated == training.gradient_accumulation or at_end)
            if updated:
                self._optimizer_step(accumulated)
                accumulated = 0
            step = self.cursor.update
            if at_end:
                self.state.set_pack_status(pack_id, "consumed_pending_checkpoint", step)
                self.cursor.pack_id = None
                self.cursor.record_offset = 0
            if updated and step % training.log_every == 0:
                summary = " ".join(f"{k}={v / counts[k]:.6f}" for k, v in running.items())
                print(f"step={step} phase={self.cursor.phase} {summary}", flush=True)
                running.clear()
                counts.clear()
            done = step >= training.max_updates
            validated = updated and (
                step == min(training.checkpoint_every, training.validate_every)
                or step % training.validate_every == 0 or done
            )
            if validated:
                print("validation:", self.validate(), flush=True)
            # Keep packs replayable until committed. Under disk pressure commit
            # early rather than accumulating a large ring between saves.
            pressure = at_end and sum(
                row["bytes"] for row in self.state.packs_with_status("consumed_pending_checkpoint")
            ) >= self.config.project.pack_ring_gb * 1024**3 / 4
            if pressure or (updated and (step % training.checkpoint_every == 0 or done)):
                self._checkpoint()
            # Upload after the matching checkpoint so the Hub copy can resume.
            if validated:
                if not pressure and not (step % training.checkpoint_every == 0 or done):
                    self._checkpoint()
                self._backup_workspace()
            if done:
                return True  # If only part of the pack was used, its offset is in the checkpoint.
        return False
