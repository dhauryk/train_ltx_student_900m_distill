"""Fixed image + prompt video controls, independent of the validation set."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import shutil
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import LTXImageToVideoPipeline, LTXVideoTransformer3DModel
from diffusers.utils import export_to_video
from PIL import Image

from .config import TrainConfig


def two_second_frames(frames, fps: int) -> list:
    """LTX produces 49 native frames at 25 FPS. Hold the last one for frame 50."""
    frames = list(frames)
    if not frames:
        raise ValueError("I2V pipeline returned no frames")
    target = fps * 2
    return frames[:target] + [frames[-1]] * max(0, target - len(frames))


class FixedPreviews:
    @torch.no_grad()
    def __init__(self, config: TrainConfig, pipe, negative: torch.Tensor, negative_mask: torch.Tensor):
        self.config = config
        self.device = negative.device
        self.folder = config.project.workspace / "previews"
        self.cases = []
        self.inputs = {"run": config.digest(), "cases": []}
        for spec in config.previews:
            try:
                data = spec.image.read_bytes()
                with Image.open(io.BytesIO(data)) as source:
                    image = source.convert("RGB")
            except OSError as error:
                warnings.warn(f"Skipping fixed preview {spec.name}: {error}", stacklevel=2)
                continue
            # T5 is already on the GPU here. Reuse the full, padded positive
            # and negative embeddings for every model and every validation.
            positive, mask, _, _ = pipe.encode_prompt(
                prompt=[spec.prompt], do_classifier_free_guidance=False,
                max_sequence_length=negative.shape[1], device=self.device, dtype=negative.dtype,
            )
            self.cases.append((spec, image, {
                "prompt_embeds": positive, "prompt_attention_mask": mask,
                "negative_prompt_embeds": negative, "negative_prompt_attention_mask": negative_mask,
            }))
            self.inputs["cases"].append({
                "name": spec.name, "image": spec.image.name, "image_sha256": hashlib.sha256(data).hexdigest(),
                "prompt": spec.prompt, "seed": spec.seed,
            })

    def _render(self, pipe, model, label: str, staging: Path) -> None:
        # Share the VAE and the already loaded transformer. Sampling mutates
        # scheduler state, so keep it out of the training pipeline.
        sampler = LTXImageToVideoPipeline(
            scheduler=copy.deepcopy(pipe.scheduler), vae=pipe.vae, transformer=model,
            text_encoder=None, tokenizer=None,
        )
        sampler.set_progress_bar_config(disable=True)
        gen = self.config.generation
        for spec, image, embeddings in self.cases:
            torch.random.default_generator.manual_seed(spec.seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed(spec.seed)
            result = sampler(
                image=image, **embeddings, width=gen.width, height=gen.height,
                num_frames=gen.frames, frame_rate=gen.fps, num_inference_steps=gen.inference_steps,
                guidance_scale=gen.guidance_scale, decode_timestep=0.0, decode_noise_scale=0.0,
                generator=torch.Generator(device=self.device).manual_seed(spec.seed), output_type="pil",
            )
            frames = two_second_frames(result.frames[0], gen.fps)
            video = staging / f"{spec.name}-{label}.mp4"
            export_to_video(frames, str(video), fps=gen.fps)
            if not video.stat().st_size:
                raise OSError(f"Empty video export: {video.name}")

    @torch.no_grad()
    def publish(self, pipe, candidate, sources, metrics: dict) -> None:
        """Called only after ranking. `candidate` is the disposable BF16 evaluation copy."""
        if not self.cases:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        manifest = self.folder / "fixed.json"
        try:
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(previous, dict):
                previous = {}
        except (FileNotFoundError, json.JSONDecodeError):
            previous = {}

        def cached(label: str) -> bool:
            paths = (self.folder / f"{spec.name}-{label}.mp4" for spec, _, _ in self.cases)
            return previous.get("inputs") == self.inputs and all(p.is_file() and p.stat().st_size for p in paths)

        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices), TemporaryDirectory(dir=self.folder) as temp:
            staging = Path(temp)
            if not cached("teacher"):
                self._render(pipe, pipe.transformer, "teacher", staging)
            for variant, source in sources.items():
                candidate.load_state_dict(source.state_dict())
                self._render(pipe, candidate, variant, staging)

            if metrics["new_best"]:
                for spec, _, _ in self.cases:
                    winner = staging / f"{spec.name}-{metrics['variant']}.mp4"
                    shutil.copyfile(winner, staging / f"{spec.name}-best.mp4")
            elif not cached("best") or previous.get("best_step") != metrics["best_step"]:
                # Adding controls mid-run must show the real historical best,
                # not the winner of the most recent validation.
                saved = LTXVideoTransformer3DModel.from_pretrained(
                    self.config.project.workspace / "best", torch_dtype=candidate.dtype,
                    local_files_only=True, use_safetensors=True,
                )
                candidate.load_state_dict(saved.state_dict())
                del saved
                self._render(pipe, candidate, "best", staging)

            info = {k: metrics[k] for k in ("step", "variant", "best_step")}
            info["inputs"] = self.inputs
            marker = staging / manifest.name
            marker.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
            for video in staging.glob("*.mp4"):
                video.replace(self.folder / video.name)
            marker.replace(manifest)
