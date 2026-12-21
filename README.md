# LTX Image + Prompt to Video 0.9B

Research project for capacity-distilling the LTX 2B denoising transformer into a
student with approximately 0.93B parameters. The target is **an input image and
a text prompt → a two-second, 512×512 video**. The default training mix is 100%
image-to-video (I2V). Only I2V generations can determine the best weights.

The project does **not** train a useful video model from random weights. It
structurally initializes a `24×1536` transformer from the official `28×2048`
LTX 2B teacher, repairs the pruned model, and then performs long-running
teacher/student distillation.

Expected training time on one 80 GB GPU is measured in weeks. Quality parity
with the teacher is not expected.

## Architecture

- 24 transformer blocks
- 24 attention heads × 64 dimensions
- hidden width 1536
- FFN width 6144
- 128-channel LTX latent input/output
- unchanged T5-XXL text input and LTX VAE
- approximately 0.93B denoiser parameters

The converter selects residual channels using calibration activations, selects
complete attention heads, prunes each FFN independently, handles grouped AdaLN
tensors, and retains 24 evenly distributed teacher blocks. Because reducing
width changes the stock LTX rotary position encoding, this student uses the
teacher's rotations for exactly the Q/K channels that survived pruning. The
head indices live in the exported transformer config; `train.py` and
`generate.py` apply them when loading. No parameters are added. This is a
warm start, not a function-preserving conversion.

## Data and licenses

This configuration is for non-commercial research.

- `Dev-Jahn/OpenVid-1M-wds`: repackaged OpenVid-1M WebDataset shards. The
  upstream card includes mixed research/non-commercial source restrictions.
- `HuggingFaceFV/finevideo`: gated CC-BY videos. Accept the dataset Terms on
  Hugging Face and preserve per-item attribution and provenance.

After accepting FineVideo access, sign in once:

```bash
poetry run hf auth login
```

Paste the token into the hidden prompt. It is stored in the Hugging Face user
cache and is not written into this project. `HF_TOKEN` remains supported for
temporary CI or shell sessions. The same token must also have **write** access
to `dhauryk/workspace_LTX_General_Video_0.9B`, because each validation replaces
the Hub copy of `workspace/`.

The project freezes resolved dataset commit hashes in SQLite. If a repository
revision changes, start a new workspace/run lineage rather than silently mixing
versions.

## Installation

Use Linux or WSL2 with CUDA 12.8, `ffmpeg`, and Python 3.11/3.12:

```bash
cd /path/to/studies4/v5
poetry install
poetry run python -c "import torch; print(torch.cuda.is_available())"
```

## Disk lifecycle

The full datasets are never downloaded.

1. Download one source shard into `workspace/raw/*.partial`.
2. Verify its revision and SHA-256 when provided.
3. Decode deterministic clips and create latent/text packs. Skip I2V records
   without a caption. Encode the first RGB frame separately using the same
   single-image VAE path as generation. Never pad EOF into fake motion.
4. Atomically publish all packs from the shard in SQLite.
5. Delete the raw shard.
6. Train packs in deterministic order.
7. Commit a full checkpoint.
8. Delete packs covered by that committed checkpoint.

Target allocation under the 120 GB limit:

- about 29 GB model cache (teacher, T5, VAE)
- about 28 GiB for two rolling checkpoints including FP32 EMA
- up to 32 GiB for the derived-pack ring
- about 3.5 GiB for the initial student and 1.75 GiB for the BF16 best export
- up to 5 GB raw staging
- at least 10 GB free-space reserve

Do not place another Hugging Face cache on this disk outside `workspace/cache`.

## Fresh start

This training recipe uses a new data format, objective and ranking criterion.
Stop the old process or container **before** replacing its workspace. Start
with an empty `v5/workspace/` (optionally retain only `workspace/cache/`).
Do not transfer old packs, validation data, `state.sqlite`, `best`, checkpoints
or `TRAINING_COMPLETE` into the new run. Make sure FineVideo access is still
available. Rebuild the image if using Docker. Subsequent restarts with the same
configuration resume normally.

## Training

The single command handles dataset registration, preprocessing, calibration,
initialization, resume, training, checkpointing, and reclamation:

```bash
poetry run python train.py --config config/train.yaml
```

Optional preparation stages:

```bash
poetry run python train.py --config config/train.yaml --prepare-only
poetry run python train.py --config config/train.yaml --calibrate-only
```

The first normal run:

1. prepares enough packs for the configured calibration sample count;
2. collects teacher activation statistics;
3. writes `workspace/initial_student/COMMITTED`;
4. runs the repair phase;
5. continues the main phase to `max_updates`.

The first image is a fixed condition and excluded from prediction losses.
`data.generation_bucket_probability: 0.50` directs half the training draws to
the serving crop (512×512, 49 frames, 25 FPS); the rest use aspect-aware
49/97-frame buckets. The ordinary objective uses real-video flow matching
and one-step distillation, with 5% prompt dropout.

Over 2,000 updates the rollout share ramps up to 25% of video microbatches.
Of the three-step windows, 25% start at pure noise with the deployment CFG,
25% reach the clean endpoint, and 50% start in the interior. Prefixes are
detached. The teacher follows its own trajectory from the same noise, image
and caption. Within the window it also predicts on the student's exact inputs:

- `rollout_kd`: guided velocity error.
- `cfg_delta`: error in the difference between positive and negative prompt
  predictions before CFG scaling. `first_cfg_delta` reports this term for
  start windows only; it is not added to the loss twice.
- `path` and `temporal`: endpoint and inter-frame errors normalized by the
  actual noise span of the window, including the small initial steps.

## Choosing the best I2V weights

Three percent of original video groups are held out before calibration and
training. `workspace/validation.pt` fixes 32 captioned I2V clips from distinct
groups, balanced across sources as available, **all in the generation bucket**.
Keep this file for the entire run. A missing holdout is not silently replaced.

At update 250, then every 1,000 updates and at completion, compare the live
student (`online`) and its exponential moving average (`ema`, decay 0.995
after warmup). Each candidate runs in BF16 with two fixed noise draws per
image, the same negative prompt, 25 inference steps and CFG 2. Teacher
references are cached in CPU RAM per image and seed. The first validation
after each launch is therefore slower. Set `training.ema_decay: 0` **before**
a fresh run to disable EMA and save about 3.5 GiB of training VRAM.

Average the following score over the 64 generations per candidate (lower is better):
`validation_loss = endpoint_lpips + 0.25 * endpoint_mse + 0.10 * endpoint_motion_error`.
LPIPS compares six generated frames (indices 8, 16, 24, 32, 40, 48 by default).
Latent MSE excludes the copied first frame; motion error compares changes
between adjacent latent frames. These are teacher-similarity metrics, not a
guarantee of human preference. `kd` and `task` describe the online model only
and never decide the winner.

- `workspace/logs/validation.jsonl`: `online_validation_loss`, `ema_validation_loss`,
  `variant` (winner at this step), `new_best`, `best_step`, `best_validation_loss`.
- `workspace/previews/i2v-{online,ema}-latest.jpg` and `i2v-latest.jpg`:
  each candidate and the current winner, with teacher above and student below.
- `workspace/best/`: the actual winning BF16 transformer, `metrics.json`,
  `COMMITTED` with its step and variant, and `preview.jpg`. Replaced only
  on a new all-time low, independently of the two rolling training checkpoints.

### Hub backup after validation

After the matching checkpoint, `train.py` uploads the current `workspace/` to
[dhauryk/workspace_LTX_General_Video_0.9B](https://huggingface.co/datasets/dhauryk/workspace_LTX_General_Video_0.9B)
under `workspace/`. The previous Hub workspace is then removed, including files
that no longer exist locally, and the dataset history is squashed so only the
latest snapshot remains. Hugging Face tokens and incomplete `*.partial` /
`*.tmp` files are not uploaded. `workspace/logs/backup.json` records the last
successful step. A failed upload is retried; training stops if the Hub copy
cannot be replaced. Restarting the process retries a missed backup before
training continues. Set `backup.enabled: false` to keep the workspace local.
Changing backup settings does not invalidate a run.

### Fixed video previews

Each full validation also renders the `previews` entries in `config/train.yaml`:
`times_square_512_square.jpg` (moving traffic) and `girl_project_crop_512x512.jpg`
(portrait). Keep both JPEGs alongside `train.py`. The Dockerfile includes them.
Look in `workspace/previews/` for `times_square-{teacher,online,ema,best}.mp4`
and `person-{teacher,online,ema,best}.mp4` (two seconds at 25 FPS).

All variants of a scene use the same image, prompt, seed and generation settings.
`online` and `ema` refresh each validation; `teacher` is cached and `best` tracks
the all-time winning weights. If the controls are added mid-run, missing best
videos are rendered from the saved `workspace/best/`. `fixed.json` records the
inputs, latest validation step and best step. The controls never contribute to
the training loss or scores. Restart the process to load changes to `previews`
without resetting the workspace. Use `previews: []` to disable these videos.

Configure `config/train.yaml` before creating a workspace. Training, data,
validation, generation geometry and the CFG negative prompt are part of the
run signature. Changing the example input, positive prompt or generation seed
does not invalidate a run. `poetry run python train.py --smoke-test` exercises
both backward paths and writes `workspace/previews/i2v-smoke.jpg` without an
optimizer update or a best-weight export.

## Resume semantics

`workspace/checkpoints` contains at most two complete generations. A checkpoint
is valid only if:

- every recorded file hash matches;
- `COMMITTED` exists;
- config and frozen dataset revisions match.

`LATEST` is only a hint; startup scans committed checkpoints and chooses the
newest valid one. Checkpoints are written only after an optimizer boundary.
A crash can repeat updates after the previous checkpoint, but cannot skip
records already included in a committed checkpoint.

The checkpoint contains the online model, FP32 EMA when enabled, optimizer,
scheduler, scaler, update number, pack ID and record offset, Python/NumPy/CPU/CUDA
RNG states, dataset revisions, and package versions.

## Two-second image-to-video generation

After calibration, use `--weights initial` explicitly to diagnose initialization.
Normal preview uses matching trained `best`, then matching `latest`, and fails
if neither is usable. It never silently renders the untrained model. `--weights
best` or `--weights latest` is an explicit choice (also for diagnosing a legacy
export); `--weights teacher` uses the pinned 2B reference. Each video has a
`.mp4.json` sidecar with the actual weight source, step when known, image,
prompt, seed, CFG, schedule and video hash.

```bash
poetry run python generate.py \
  --config config/train.yaml \
  --weights best \
  --image girl_project_crop_512x512.jpg \
  --prompt "A woman smiles and turns her head while her hair moves in the wind." \
  --output outputs/girl_2s.mp4
```

`--weights best` uses the winner of the I2V comparison, which may be EMA or
online. `--weights latest` always uses the live weights from a resumable
checkpoint. The log and video sidecar identify the variant actually used.

LTX produces 49 native frames. The script repeats the last frame once and
exports 50 frames at 25 FPS, producing exactly two seconds.

Prompt and inference parameters are configurable:

```bash
poetry run python generate.py \
  --prompt "A woman smiles and turns her head while her hair moves in the wind." \
  --guidance-scale 2.0 \
  --steps 25 \
  --seed 123
```

## Docker

The image starts training immediately. `workspace/` stays on the host, so a
stopped container resumes from the last committed checkpoint. Any stop of
`train.py` — an error or a clean interruption — waits 30 seconds and starts
training again. The loop ends only after `max_updates`, when `train.py` writes
`workspace/TRAINING_COMPLETE`. A container killed by the GPU runtime is
restarted by `restart: on-failure`.

On the first Docker start, `cleanup_after_3_months.sh` records the time in
`.cleanup_started_at`. Three calendar months later it deletes every file in
`/home/admin/ml_projects/test`, including itself, and the container exits.
Rebuild the image after adding this script. The compose file mounts that host
folder into the container so the deletion reaches the real project directory.

NVIDIA Container Toolkit is required. Accept FineVideo access and use a token
that can write the workspace dataset, then:

```bash
cd /path/to/studies4/v5
export HF_TOKEN=hf_...
docker compose up --build -d
docker compose logs -f train
```

`HF_TOKEN` can also be placed in a local `.env` file next to
`docker-compose.yml`. Do not commit that file.

When `max_updates` is reached, the entrypoint exits and is not restarted.
Generation uses the same image without the training entrypoint:

```bash
docker compose run --rm --entrypoint python train generate.py \
  --config config/train.yaml \
  --image girl_project_crop_512x512.jpg \
  --weights best --output /app/outputs/girl_2s.mp4
```

## Tests

```bash
poetry run pytest
poetry run ruff check .
```

The offline tests use small transformers and synthetic inputs. They cover
pruning/RoPE save and reload, I2V input encoding, rollout gradients and masks,
numerical agreement with the Diffusers pipeline, CFG direction, I2V selection,
checkpoint provenance and exact EMA resume. A small BF16 integration test
runs when CUDA is available. These tests do not measure video quality on the
full model.

Before a long run, also perform:

```bash
poetry run python train.py --config config/train.yaml --smoke-test
poetry run python generate.py --config config/train.yaml --weights initial --output outputs/initial.mp4
```

This verifies the actual model download, CUDA kernels, structural converter,
VAE/T5 preprocessing, and image-to-video pipeline on the target machine.

For a persistent console log: `poetry run python -u train.py 2>&1 | tee -a workspace/train.log`.
