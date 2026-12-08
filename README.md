# LTX General Video 0.9B

Research project for capacity-distilling the LTX 2B denoising transformer into a
general-video student with approximately 0.93B parameters.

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
width changes the global LTX RoPE basis, the converted model requires the
configured repair phase before meaningful evaluation.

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
temporary CI or shell sessions.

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
3. Decode deterministic clips and create BF16 latent/text packs.
4. Atomically publish all packs from the shard in SQLite.
5. Delete the raw shard.
6. Train packs in deterministic order.
7. Commit a full checkpoint.
8. Delete packs covered by that committed checkpoint.

Target allocation under the 120 GB limit:

- about 29 GB model cache (teacher, T5, VAE)
- 26–28 GB for two rolling full checkpoints
- up to 40 GB derived-pack ring
- up to 5 GB raw staging
- at least 10 GB free-space reserve

Do not place another Hugging Face cache on this disk outside `workspace/cache`.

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

Edit `config/train.yaml` before creating a workspace. Configuration changes
after checkpoints exist intentionally fail the strict resume signature.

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

The checkpoint contains model, optimizer, scheduler, scaler, update number,
pack ID and record offset, Python/NumPy/CPU/CUDA RNG states, dataset revisions,
and package versions.

## Two-second image-to-video generation

After calibration, generation can use the initialized student. After training,
it prefers `workspace/best`, then the latest checkpoint.

```bash
poetry run python generate.py \
  --config config/train.yaml \
  --image girl_project_crop_512x512.jpg \
  --output outputs/girl_2s.mp4
```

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

NVIDIA Container Toolkit is required. Accept FineVideo access, then:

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
  --output /app/workspace/girl_2s.mp4
```

## Tests

```bash
poetry run pytest
poetry run ruff check .
```

The tests cover grouped AdaLN/channel slicing, pack state reconciliation,
same-step checkpoint replacement, and a fault-injection comparison between an
uninterrupted run and `checkpoint → restart`.

Before a long run, also perform:

```bash
poetry run python train.py --config config/train.yaml --calibrate-only
poetry run python generate.py --config config/train.yaml
```

This verifies the actual model download, CUDA kernels, structural converter,
VAE/T5 preprocessing, and image-to-video pipeline on the target machine.

poetry run python train.py --config config/train.yaml \
  2>&1 | tee -a workspace/train.log