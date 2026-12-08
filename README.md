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
3. Decode deterministic clips and create latent/text packs. Video buckets
   must fit the actual source duration and aspect; EOF is not padded into fake
   motion. Each I2V record also contains the separately encoded first RGB frame,
   using the same single-image VAE path as generation. T2V and still-image
   records have no first-frame clamp.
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

Real clips still teach flow matching and single-step teacher predictions. From
the start, a growing share of **video** microbatches (up to 25% over the first
2,000 updates) also trains on the 25-step inference schedule. The teacher follows
its own trajectory from the same noise and caption as the student. A three-step
student window starts after either a teacher or student prefix. Its losses match
the teacher's local velocity on the student's input, the end of the window, and
changes between video frames. One quarter of window draws explicitly ends at
the final clean latent. Only the window retains activations for backward. This
costs extra forwards, but does not cache trajectories on disk. Images keep the
ordinary one-step objective. CFG uses the configured negative prompt.

The first full validation is at update 250, then every 1,000 updates and at
completion (defaults). It uses the same held-out videos, noise, prompts and CFG
2 as the default preview; teacher endpoints are reused in RAM. Inspect:

- `workspace/previews/i2v-latest.jpg` and `t2v-latest.jpg`: teacher above,
  student below; early, middle and final decoded frames.
- `workspace/logs/validation.jsonl`: step, per-mode endpoint LPIPS, MSE and
  motion error. The best export uses these full-generation distances, averaged
  equally across available video modes. Single-step KD is diagnostic only.
  These scores aren't directly comparable to the old two-clip evaluation.

Edit `config/train.yaml` before creating a workspace. Changes to training or
data settings require a new run; moving the same workspace to another mount or
changing the preview image does not. After initialization, you can exercise
both objectives and measure peak memory on your GPU **without an optimizer
step** using `poetry run python train.py --smoke-test`. It also renders one
paired endpoint preview, so you have an initialization baseline before training.

## Чистый старт после старого обучения v5

Новый код не продолжает старый прогон: изменились данные I2V, инициализация
RoPE, objective и критерий `best`. Сначала остановите старый процесс обучения;
если он в Docker, из `v5/` выполните `docker compose stop train`. Иначе
entrypoint может заново создать файлы во время очистки. Программа не удаляет
старый прогон за вас.

До удаления, если хотите проверить старый результат, запустите **новым**
`generate.py` два раза: `--weights best --output outputs/old-best.mp4` и
`--weights teacher --output outputs/teacher.mp4`, не меняя seed/prompt/CFG.
Для старого best шаг может быть неизвестен; источник всё равно будет записан.
В Docker перед этой проверкой пересоберите образ (`docker compose build train`)
и запускайте `generate.py` через `docker compose run --rm --no-deps --entrypoint
python train generate.py ...`, не поднимая старое обучение.

Для старта с нуля удалите **только состояние прогона** (Linux/WSL, находясь в
`v5/`, `workspace/` — каталог из штатного конфига):

```bash
rm -rf -- workspace/checkpoints workspace/best workspace/best.tmp workspace/best.previous \
  workspace/initial_student workspace/initial_student.tmp workspace/initial_student.old \
  workspace/packs workspace/raw
rm -f -- workspace/calibration.safetensors workspace/empty_prompt.pt workspace/empty_prompt.pt.partial \
  workspace/validation.pt workspace/validation.pt.partial \
  workspace/state.sqlite workspace/state.sqlite-wal workspace/state.sqlite-shm workspace/state.sqlite-journal \
  workspace/TRAINING_COMPLETE workspace/TRAINING_COMPLETE.tmp
```

`workspace/train.log`, `workspace/logs/` и `workspace/previews/` можно перенести
или удалить отдельно, чтобы не смешивать метрики двух прогонов. `outputs/` и
старые MP4 можно оставить для сравнения. **Сохраните `workspace/cache/`,
HF-токен, `.env`, окружение и исходный JPG**: повторно загружать модель и T5
не нужно. Не удаляйте `workspace/` целиком. Старые `v1`–`v4` не участвуют.

Далее либо `poetry run python train.py --config config/train.yaml`, либо
`docker compose up --build -d train`. Для проверки установки в Docker перед
долгим запуском: `docker compose build train`, затем
`docker compose run --rm --no-deps --entrypoint python train train.py --smoke-test`.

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
  --weights best --output /app/outputs/girl_2s.mp4
```

## Tests

```bash
poetry run pytest
poetry run ruff check .
```

The offline CPU tests use small transformers and synthetic inputs. They cover
pruning/RoPE save and reload, I2V input encoding, rollout gradients and masks,
numerical agreement with the Diffusers I2V pipeline, both validation modes,
checkpoint provenance and interrupted training. They do not measure video quality
on the full model.

Before a long run, also perform:

```bash
poetry run python train.py --config config/train.yaml --smoke-test
poetry run python generate.py --config config/train.yaml --weights initial --output outputs/initial.mp4
```

This verifies the actual model download, CUDA kernels, structural converter,
VAE/T5 preprocessing, and image-to-video pipeline on the target machine.

For a persistent console log: `poetry run python -u train.py 2>&1 | tee -a workspace/train.log`.
