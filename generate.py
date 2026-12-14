from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from safetensors import SafetensorError

from ltx09b.config import TrainConfig, load_config

if TYPE_CHECKING:
    from diffusers import LTXVideoTransformer3DModel

    from ltx09b.checkpoint import CheckpointManager

WEIGHT_SOURCES = ("auto", "best", "latest", "initial", "teacher")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a two-second image-to-video comparison sample."
    )
    parser.add_argument(
        "--weights", choices=WEIGHT_SOURCES, default="auto",
        help="auto: matching trained best, then latest. Explicit best/latest also allow "
             "read-only diagnostics of older training signatures; initial is never automatic.",
    )
    parser.add_argument("--config", default="config/train.yaml")
    parser.add_argument("--image", default=None)
    parser.add_argument("--output", default="outputs/girl_2s.mp4")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--steps", type=int, default=None)
    return parser.parse_args(argv)


@dataclass(frozen=True)
class WeightChoice:
    source: str
    path: str
    step: int | None
    config_digest: str | None
    matches_run_config: bool | None
    variant: str | None = None


def _read_only_checkpoints(root: Path, digest: str) -> CheckpointManager:
    from ltx09b.checkpoint import CheckpointManager

    return CheckpointManager(root, digest, read_only=True)


def _candidates(config: TrainConfig, requested: str, digest: str) -> Iterator[tuple[str, Path]]:
    workspace = config.project.workspace
    if requested == "initial":
        yield "initial", config.student.initialization_path
    if requested in ("auto", "best"):
        yield "best", workspace / "best"
    if requested in ("auto", "latest") and (workspace / "checkpoints").is_dir():
        manager = _read_only_checkpoints(workspace / "checkpoints", digest)
        for directory in reversed(manager.committed()):
            yield "latest", directory


def _load_student(path: Path) -> LTXVideoTransformer3DModel:
    import torch
    from diffusers import LTXVideoTransformer3DModel

    from ltx09b.model import restore_student

    model, info = LTXVideoTransformer3DModel.from_pretrained(
        path, torch_dtype=torch.bfloat16, local_files_only=True,
        use_safetensors=True, output_loading_info=True,
    )
    for key in ("missing_keys", "mismatched_keys", "unexpected_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incomplete or incompatible student: {key}={info[key][:3]}")
    return restore_student(model)


def _choice(directory: Path, source: str, expected: str, requested: str) -> WeightChoice:
    raw = (directory / "COMMITTED").read_text(encoding="utf-8").strip()
    metadata = {} if source == "initial" and raw == "ok" else json.loads(raw)
    if not isinstance(metadata, dict):
        raise TypeError("COMMITTED metadata must be a JSON object")
    digest = metadata.get("config_digest")
    if digest is not None and (not isinstance(digest, str) or not digest.strip()):
        raise ValueError("invalid saved config digest")
    matches = digest == expected if digest is not None else None
    if requested == "auto" and not matches:
        raise ValueError(f"saved config digest {digest or 'unknown'} does not match {expected}")
    step = metadata.get("step")
    if step is not None and (type(step) is not int or step < 0):
        raise ValueError("invalid saved update step")

    model_dir = directory
    if source == "latest":
        path_step = int(directory.name.removeprefix("step_"))
        if step is not None and step != path_step:
            raise ValueError(f"saved step {step} disagrees with {directory.name}")
        step = path_step
        model_dir = directory / "student"
    elif source == "initial":
        step = 0
    if step == 0 and source != "initial":
        raise ValueError("step zero is not a trained preview")

    if not (model_dir / "config.json").is_file() or not any(model_dir.glob("*.safetensors")):
        raise ValueError(f"missing local student config or safetensors in {model_dir}")
    if source == "latest":
        # Validate against the *saved* signature only for an explicitly requested legacy
        # preview. Do not change the run digest or call any training/resume operation.
        if digest is None:
            raise ValueError("checkpoint has no verifiable config digest")
        if not _read_only_checkpoints(directory.parent, digest)._valid(directory):
            raise ValueError("checkpoint integrity check failed")
    variant = "online" if source == "latest" else metadata.get("variant")
    return WeightChoice(source, str(model_dir.resolve()), step, digest, matches, variant)


def resolve_weights(
    config: TrainConfig, requested: str,
    load_student: Callable[[Path], LTXVideoTransformer3DModel] = _load_student,
) -> tuple[WeightChoice, LTXVideoTransformer3DModel | None]:
    if requested not in WEIGHT_SOURCES:
        raise ValueError(f"Unknown weight source: {requested}")
    if requested == "teacher":
        teacher = config.teacher
        reference = f"{teacher.model_id}@{teacher.revision}/transformer"
        return WeightChoice("teacher", reference, None, None, None), None

    expected = config.digest()
    for source, directory in _candidates(config, requested, expected):
        marker = directory / "COMMITTED"
        try:
            before = marker.stat()
            choice = _choice(directory, source, expected, requested)
            student = load_student(Path(choice.path))
            if student is None:
                raise ValueError("no transformer loaded")
            # Training atomically replaces a directory even when saving the same step.
            # Never attribute weights loaded across a replacement to the old marker.
            after = marker.stat()
            if not os.path.samestat(before, after) or before.st_mtime_ns != after.st_mtime_ns:
                raise ValueError("commit changed while loading")
        except (OSError, TypeError, ValueError, RuntimeError, SafetensorError) as error:
            print(f"Skipping {source} {directory}: {error}", file=sys.stderr)
            student = None
            continue
        return choice, student
    raise RuntimeError(
        f"No usable {requested} weights for run config {expected}. "
        "Use --weights best or --weights latest explicitly for legacy diagnostics, or "
        "--weights initial or --weights teacher for a baseline."
    )


def sampling_args(config: TrainConfig, args: argparse.Namespace) -> tuple[int, dict]:
    generation = config.generation
    seed = generation.seed if args.seed is None else args.seed
    return seed, {
        "prompt": generation.prompt if args.prompt is None else args.prompt,
        "negative_prompt": (
            generation.negative_prompt if args.negative_prompt is None else args.negative_prompt
        ),
        "width": generation.width, "height": generation.height,
        "num_frames": generation.frames, "frame_rate": generation.fps,
        "num_inference_steps": generation.inference_steps if args.steps is None else args.steps,
        "guidance_scale": (
            generation.guidance_scale if args.guidance_scale is None else args.guidance_scale
        ),
        "decode_timestep": 0.0, "decode_noise_scale": 0.0,
    }


def _pipeline(config: TrainConfig, student: LTXVideoTransformer3DModel | None):
    import torch
    from diffusers import LTXImageToVideoPipeline

    return LTXImageToVideoPipeline.from_pretrained(
        config.teacher.model_id,
        revision=config.teacher.revision,
        torch_dtype=torch.bfloat16,
        cache_dir=config.project.workspace / "cache",
        **({} if student is None else {"transformer": student}),
    ).to("cuda")


def _destination(path: str, config: TrainConfig, config_path: Path, image: Path) -> Path:
    output = Path(path).resolve()
    workspace = config.project.workspace.resolve()
    protected = [workspace / name for name in ("cache", "checkpoints", "raw", "packs", "logs")]
    for model_dir in (config.student.initialization_path, workspace / "best"):
        protected.extend(
            model_dir.with_name(model_dir.name + suffix)
            for suffix in ("", ".tmp", ".old", ".previous")
        )
    if output in (config_path, image) or any(output.is_relative_to(p.resolve()) for p in protected):
        raise ValueError("--output overlaps a training artifact or preview input")
    # Workspace-root videos (including bind-mounted Docker outputs) are supported.
    if output.parent == workspace and output.suffix.lower() in {
        "", ".pt", ".sqlite", ".sqlite-shm", ".sqlite-wal", ".tmp", ".log", ".safetensors",
    }:
        raise ValueError("--output overlaps a training artifact name")
    return output


def _publish_preview(output: Path, frames: list, fps: int, manifest: dict) -> Path:
    from diffusers.utils import export_to_video

    sidecar = output.with_suffix(output.suffix + ".json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        video = Path(temp) / ("preview" + output.suffix)
        metadata = Path(temp) / "new-manifest.json"
        previous = Path(temp) / "old-manifest.json"
        export_to_video(frames, str(video), fps=fps)
        with video.open("rb") as handle:
            manifest["video_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
        metadata.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        # A video and sidecar cannot be renamed as a pair. An interruption may
        # leave a video without metadata, but never label it with the old model.
        if sidecar.exists():
            if not sidecar.is_file():
                raise OSError(f"Cannot replace non-file sidecar: {sidecar}")
            sidecar.replace(previous)
        try:
            video.replace(output)
        except OSError:
            if previous.exists():
                previous.replace(sidecar)
            raise
        metadata.replace(sidecar)
    return sidecar


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    config_path = Path(args.config).resolve()
    image_path = Path(args.image or config.generation.image).resolve()
    output = _destination(args.output, config, config_path, image_path)
    seed, sampling = sampling_args(config, args)
    choice, student = resolve_weights(config, args.weights)
    print(
        f"weights={choice.source} (requested {args.weights})  variant={choice.variant or 'n/a'}  "
        f"step={choice.step if choice.step is not None else 'unknown'}  path={choice.path}\n"
        f"weights_config={choice.config_digest or 'unknown'}  run_config={config.digest()}"
        + ("  [MISMATCH: explicit diagnostic]" if choice.matches_run_config is False else "")
        + f"\nconfig={config_path}  seed={seed}  steps={sampling['num_inference_steps']}  "
        f"cfg={sampling['guidance_scale']}",
        flush=True,
    )

    import torch
    from PIL import Image

    with image_path.open("rb") as handle:
        image_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        with Image.open(handle) as source:
            image = source.convert("RGB")
    pipe = _pipeline(config, student)
    sampling["max_sequence_length"] = min(config.data.max_caption_tokens, pipe.tokenizer_max_length)
    pipe.vae.enable_tiling()
    with torch.inference_mode():
        frames = list(pipe(
            image=image, **sampling, generator=torch.Generator(device=pipe.device).manual_seed(seed),
            output_type="pil",
        ).frames[0])
    fps = config.generation.fps
    target_frames = fps * 2
    frames += [frames[-1]] * max(0, target_frames - len(frames))
    manifest = {
        "requested_weights": args.weights, "weights": asdict(choice),
        "config": {"path": str(config_path), "digest": config.digest(),
                   "project_seed": config.project.seed, "generation_seed": config.generation.seed},
        "teacher": asdict(config.teacher),
        "transformer_config": json.loads(pipe.transformer.to_json_string()),
        "scheduler_config": json.loads(pipe.scheduler.to_json_string()),
        "settings": {**sampling, "seed": seed, "image": str(image_path),
                     "image_sha256": image_sha256, "dtype": "bfloat16",
                     "exported_frames": target_frames},
        "video": str(output),
    }
    sidecar = _publish_preview(output, frames[:target_frames], fps, manifest)
    print(f"{output}\n{sidecar}")


if __name__ == "__main__":
    main()
