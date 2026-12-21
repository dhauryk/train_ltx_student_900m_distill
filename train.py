from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
from pathlib import Path

import torch
from diffusers import LTXImageToVideoPipeline, LTXVideoTransformer3DModel

from ltx09b.backup import retry_workspace_backup
from ltx09b.config import TrainConfig, load_config
from ltx09b.distill import condition
from ltx09b.model import (
    ActivationCalibrator,
    build_student,
    convert_teacher_to_student,
    save_calibration,
    save_initial_student,
)
from ltx09b.packs import (
    encode_source_shard,
    ensure_validation_pack,
    iter_pack_records,
    ready_pack_bytes,
)
from ltx09b.sources import ensure_disk_budget, register_source_catalog
from ltx09b.state import StateDB
from ltx09b.trainer import (
    DistillationTrainer,
    calculate_shift,
    stateless_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream datasets and distill LTX 2B into a 0.9B student."
    )
    parser.add_argument("--config", default="config/train.yaml")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--smoke-test", action="store_true",
                        help="After initialization, run regular and rollout backward without updating weights.")
    return parser.parse_args()


def load_pipe(config: TrainConfig) -> LTXImageToVideoPipeline:
    pipe = LTXImageToVideoPipeline.from_pretrained(
        config.teacher.model_id,
        revision=config.teacher.revision,
        torch_dtype=torch.bfloat16,
        cache_dir=config.project.workspace / "cache",
    ).to("cuda")
    pipe.vae.enable_tiling()
    pipe.tokenizer.model_max_length = config.data.max_caption_tokens
    return pipe


def ready_record_count(state: StateDB) -> int:
    return sum(row["records"] for row in state.ready_packs())


def prepare_until(
    config: TrainConfig,
    state: StateDB,
    pipe: LTXImageToVideoPipeline,
    records: int,
) -> None:
    pipe.text_encoder.to("cuda")
    pipe.vae.to("cuda")
    while ready_record_count(state) < records:
        accepted = encode_source_shard(
            config,
            state,
            pipe,
            torch.device("cuda"),
            torch.bfloat16,
        )
        print("prepared records:", accepted)
        ensure_disk_budget(config)
    pipe.text_encoder.to("cpu")
    pipe.vae.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()


def calibration_kwargs(
    config: TrainConfig,
    pipe: LTXImageToVideoPipeline,
    record: dict,
) -> dict[str, torch.Tensor | int | tuple[float, float, float]]:
    device = torch.device("cuda")
    clean = record["latents"].unsqueeze(0).to(device, torch.float32)
    generator = torch.Generator(device=device).manual_seed(
        stateless_seed(
            config.project.seed,
            record["sample_id"],
            "calibration",
        )
    )
    noise = torch.randn(
        clean.shape,
        generator=generator,
        device=device,
        dtype=clean.dtype,
    )
    sequence_length = clean.shape[2] * clean.shape[3] * clean.shape[4]
    scheduler_config = pipe.scheduler.config
    mu = calculate_shift(
        sequence_length,
        int(scheduler_config.get("base_image_seq_len", 256)),
        int(scheduler_config.get("max_image_seq_len", 4096)),
        float(scheduler_config.get("base_shift", 0.5)),
        float(scheduler_config.get("max_shift", 1.15)),
    )
    raw_sigma = torch.sigmoid(torch.randn((), generator=generator, device=device))
    shift = torch.exp(torch.tensor(mu, device=device))
    sigma = shift / (shift + (1.0 / raw_sigma - 1.0))
    noisy = (1.0 - sigma) * clean + sigma * noise
    tokens, mask = condition(noisy, record)
    prompt_embeds = record["prompt_embeds"].unsqueeze(0).to(
        device,
        torch.bfloat16,
    )
    prompt_mask = record["prompt_mask"].unsqueeze(0).to(device)
    return {
        "hidden_states": tokens.to(torch.bfloat16),
        "encoder_hidden_states": prompt_embeds,
        "timestep": sigma.mul(1000).expand(1, tokens.shape[1]) * mask,
        "encoder_attention_mask": prompt_mask,
        "num_frames": clean.shape[2],
        "height": clean.shape[3],
        "width": clean.shape[4],
        "rope_interpolation_scale": (
            pipe.vae_temporal_compression_ratio / config.data.target_fps,
            pipe.vae_spatial_compression_ratio,
            pipe.vae_spatial_compression_ratio,
        ),
    }


def iter_calibration_records(
    state: StateDB,
    limit: int,
):
    seen = 0
    for pack in state.ready_packs():
        for _, record in iter_pack_records(Path(pack["path"])):
            if record["split"] != "train":
                continue
            yield record
            seen += 1
            if seen >= limit:
                return


@torch.no_grad()
def initialize_student(
    config: TrainConfig,
    state: StateDB,
    pipe: LTXImageToVideoPipeline,
) -> None:
    target = config.student.initialization_path
    if (target / "COMMITTED").exists():
        return
    teacher = pipe.transformer.to("cuda", torch.bfloat16).eval()
    calibrator = ActivationCalibrator(teacher)
    smoke_batches: list[dict] = []
    count = 0
    for record in iter_calibration_records(
        state,
        config.student.calibration_samples,
    ):
        kwargs = calibration_kwargs(config, pipe, record)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            teacher(**kwargs, return_dict=False)
        if len(smoke_batches) < 4:
            smoke_batches.append(kwargs)
        count += 1
    scores = calibrator.close()
    calibration_path = config.project.workspace / "calibration.safetensors"
    save_calibration(calibration_path, scores)
    student = build_student(teacher, config.student)
    report = convert_teacher_to_student(teacher, student, scores)
    save_initial_student(student, report, target)

    student.to("cuda", torch.bfloat16).eval()
    mse = 0.0
    for kwargs in smoke_batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            teacher_output = teacher(**kwargs, return_dict=False)[0].float()
            student_output = student(**kwargs, return_dict=False)[0].float()
        mse += torch.mean((teacher_output - student_output) ** 2).item()
    smoke = {
        "samples": count,
        "teacher_student_mse": mse / max(1, len(smoke_batches)),
        "parameters": report.parameter_count,
    }
    (target / "calibration_report.json").write_text(
        json.dumps(smoke, indent=2),
        encoding="utf-8",
    )
    student.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()
    print("initialized student:", smoke)


def clean_interrupted_raw(config: TrainConfig) -> None:
    raw = config.project.workspace / "raw"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir(parents=True, exist_ok=True)


def clean_orphan_packs(config: TrainConfig, state: StateDB) -> None:
    registered = {Path(row["path"]).resolve() for row in state.all_packs()}
    pack_dir = config.project.workspace / "packs"
    pack_dir.mkdir(parents=True, exist_ok=True)
    for path in pack_dir.iterdir():
        if path.resolve() not in registered:
            path.unlink(missing_ok=True)


def bind_run(config: TrainConfig, state: StateDB) -> None:
    """Reject a mixed run before cleaning or interpreting its old cursor/packs."""
    digest = config.digest()
    existing = state.get_metadata("training_digest")
    if existing is None:
        old = any((config.project.workspace / name).exists() for name in (
            "validation.pt", "best/COMMITTED", "checkpoints/LATEST", "TRAINING_COMPLETE",
        )) or (config.student.initialization_path / "COMMITTED").exists() or state.all_packs()
        if not old:
            state.set_metadata("training_digest", digest)
            return
    if existing != digest:
        raise RuntimeError("Incompatible training state. Use a fresh workspace; see 'Fresh start' in README.md.")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    os.environ.setdefault("HF_HOME", str(config.project.workspace / "cache"))
    config.project.workspace.mkdir(parents=True, exist_ok=True)
    state = StateDB(config.project.workspace / "state.sqlite")
    bind_run(config, state)
    initialized = (config.student.initialization_path / "COMMITTED").exists()
    if initialized and not (config.project.workspace / "validation.pt").is_file():
        state.close()
        raise RuntimeError("Missing fixed validation.pt; cannot rank checkpoints on a different holdout.")
    state.recover()
    state.relocate_packs(config.project.workspace / "packs")
    clean_interrupted_raw(config)
    clean_orphan_packs(config, state)
    if (
        state.get_metadata("openvid_revision") is None
        or state.get_metadata("finevideo_revision") is None
    ):
        register_source_catalog(config, state)
    pipe = load_pipe(config)

    if not initialized or args.prepare_only:
        # Held-out records must not count toward the pruning calibration budget.
        required = config.student.calibration_samples
        while (available := sum(1 for _ in iter_calibration_records(state, required))) < required:
            prepare_until(config, state, pipe, ready_record_count(state) + required - available)
        while not ensure_validation_pack(config, state):
            prepare_until(
                config,
                state,
                pipe,
                ready_record_count(state) + 1,
            )
        if args.prepare_only:
            state.close()
            return
        initialize_student(config, state, pipe)
    if args.calibrate_only:
        state.close()
        return

    student = LTXVideoTransformer3DModel.from_pretrained(
        config.student.initialization_path,
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    trainer = DistillationTrainer(config, pipe, student, state)
    finished = False
    try:
        if args.smoke_test:
            print("smoke:", trainer.smoke_test())
            return
        retry_workspace_backup(config, state, trainer.cursor.update)
        while trainer.cursor.update < config.training.max_updates:
            if trainer.cursor.pack_id is not None:
                pack = state.get_pack(trainer.cursor.pack_id)
            else:
                ready = state.ready_packs()
                if not ready:
                    pipe.text_encoder.to("cuda")
                    pipe.vae.to("cuda")
                    encode_source_shard(
                        config,
                        state,
                        pipe,
                        torch.device("cuda"),
                        torch.bfloat16,
                    )
                    pipe.text_encoder.to("cpu")
                    pipe.vae.to("cpu")
                    ready = state.ready_packs()
                    if not ready:  # Some shards contain no usable clips.
                        continue
                pack = ready[0]
            if trainer.train_pack(pack):
                break
            if ready_pack_bytes(state) > config.project.pack_ring_gb * 1024**3:
                raise RuntimeError("Pack ring exceeded configured disk budget")
        finished = trainer.cursor.update >= config.training.max_updates
    finally:
        trainer.close()
    if finished:
        marker = config.project.workspace / "TRAINING_COMPLETE"
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(f"{trainer.cursor.update}\n")
        temporary.replace(marker)


if __name__ == "__main__":
    main()
