import io
import json
import tarfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml
from diffusers import LTXImageToVideoPipeline
from diffusers.video_processor import VideoProcessor
from PIL import Image

from ltx09b import packs, video as media
from ltx09b.config import Bucket, load_config
from ltx09b.sources import SourceShard
from ltx09b.state import StateDB
from ltx09b.types import SourceItem
from ltx09b.video import InvalidClip, VideoWindow, decode_clip, iter_finevideo_items, probe_video


@pytest.fixture
def cfg(tmp_path):
    base = load_config(Path(__file__).resolve().parents[1] / "config/train.yaml")
    return replace(
        base,
        root=tmp_path,
        project=replace(base.project, workspace=tmp_path, reserve_gb=0, pack_ring_gb=1),
        data=replace(
            base.data,
            target_fps=4,
            max_caption_tokens=256,
            buckets=(Bucket(8, 16, 5), Bucket(16, 32, 9), Bucket(16, 8, 5), Bucket(8, 8, 5)),
            image_view_weight=0.1,
            t2v_probability=0.5,
            i2v_probability=0.5,
            generation_bucket_probability=0.0,
        ),
        validation=replace(base.validation, samples=4),
        generation=replace(base.generation, height=8, width=16, frames=5, fps=4),
    )


class TinyVAE:
    config = SimpleNamespace(scaling_factor=1.0)
    latents_mean = torch.tensor([0.12345, -0.34215])
    latents_std = torch.tensor([0.28395, 1.43210])

    def __init__(self):
        self.inputs = []

    def encode(self, pixels):
        self.inputs.append(pixels.clone())
        mean = pixels[:, :2, ::2, ::2, ::2] + pixels.shape[2] / 10

        def sample(generator):
            return mean + torch.randn(mean.shape, generator=generator, dtype=mean.dtype)

        return SimpleNamespace(latent_dist=SimpleNamespace(sample=sample))


class TinyPipe:
    # Real, weight-free reference implementation used in both serving and preparation.
    _normalize_latents = staticmethod(LTXImageToVideoPipeline._normalize_latents)
    _pack_latents = staticmethod(LTXImageToVideoPipeline._pack_latents)
    vae_spatial_compression_ratio = vae_temporal_compression_ratio = 2
    transformer_spatial_patch_size = transformer_temporal_patch_size = 1
    tokenizer_max_length = 128

    def __init__(self):
        self.vae = TinyVAE()
        self.prompt_calls = []

    def encode_prompt(self, *, prompt, max_sequence_length, **kwargs):
        self.prompt_calls.append((prompt, max_sequence_length, kwargs))
        length = max_sequence_length
        mask = torch.arange(length)[None] < min(length, len(prompt[0].split()) + 1)
        embeds = torch.arange(length * 3, dtype=torch.float32).reshape(1, length, 3)
        return embeds, mask, None, None


def encoder(cfg, pipe=None):
    return packs.LatentEncoder(pipe or TinyPipe(), cfg, torch.device("cpu"), torch.bfloat16)


def item(path, sample_id="openvid:test:example"):
    return SourceItem("openvid", "test", sample_id, "A green kite flies.", path, {})


def test_i2v_matches_serving_encode_and_does_not_change_clean_target(cfg, tmp_path):
    pipe = TinyPipe()
    enc = encoder(cfg, pipe)
    pixels = torch.linspace(-1, 1, 5 * 3 * 8 * 16).reshape(5, 3, 8, 16)
    source = item(tmp_path / "not-used")
    rng = torch.random.get_rng_state()
    derived = enc.encode_record(source, "i2v", pixels)
    record = derived.serialize()
    assert torch.equal(torch.random.get_rng_state(), rng)
    assert tuple(pipe.vae.inputs[0].shape) == (1, 3, 5, 8, 16)
    assert torch.equal(pipe.vae.inputs[1], pixels[:1].bfloat16().unsqueeze(2))
    condition = record["image_latent"]
    assert condition.shape == (2, 1, 4, 8)
    assert condition.dtype == torch.float32 and record["latents"].dtype == torch.bfloat16

    # This runs the actual 0.36 prepare_latents (posterior.sample -> fp32 ->
    # per-channel normalization -> packing) on the same first RGB frame and seed.
    seed = packs.stable_integer(f"{cfg.project.seed}:{source.sample_id}:vae:image-condition")
    reference, mask = LTXImageToVideoPipeline.prepare_latents(
        pipe,
        pixels[:1].bfloat16(),
        1,
        2,
        8,
        16,
        5,
        torch.float32,
        torch.device("cpu"),
        torch.Generator().manual_seed(seed),
    )
    packed_condition = pipe._pack_latents(condition.unsqueeze(0))[0]
    assert torch.equal(packed_condition, reference[0, mask[0].bool()])
    assert not torch.equal(condition, record["latents"][:, :1].float())

    t2v = enc.encode_record(source, "t2v", pixels).serialize()
    assert torch.equal(t2v["latents"], record["latents"])
    assert "image_latent" not in t2v
    still = enc.encode_record(source, "image", pixels[:1]).serialize()
    assert "image_latent" not in still and still["frames"] == 1
    assert derived.size_bytes() == sum(
        packs.tensor_bytes(t) for t in record.values() if isinstance(t, torch.Tensor)
    )
    changed = pixels.clone()
    changed[1:] = 0.0
    again = enc.encode_record(source, "i2v", changed).serialize()
    assert torch.equal(condition, again["image_latent"])
    assert not torch.equal(record["latents"], again["latents"])
    other = enc.encode_record(replace(source, sample_id="other"), "i2v", pixels)
    assert not torch.equal(condition, other.image_latent)


def test_clean_scale_and_captions_follow_pinned_encoding(cfg, tmp_path):
    pipe = TinyPipe()
    enc = encoder(cfg, pipe)
    pixels = torch.zeros(5, 3, 8, 16)
    # Non-unit sentinel distinguishes the decoder's inverse scale from the unit
    # I2V condition scale; the actual pinned checkpoint has scale 1.0 for both.
    pipe.vae.config = SimpleNamespace(scaling_factor=2.5)
    clean = enc.encode_video(pixels, "v")
    seed = packs.stable_integer(f"{cfg.project.seed}:v:vae:clean")
    sample = pipe.vae.encode(pipe.vae.inputs[0]).latent_dist.sample(
        torch.Generator().manual_seed(seed)
    )
    mean, std = (x.reshape(1, 2, 1, 1, 1) for x in (pipe.vae.latents_mean, pipe.vae.latents_std))
    assert torch.equal(clean, (((sample.float() - mean) * 2.5 / std)[0]).bfloat16())
    condition = enc.encode_video(pixels[:1], "v", conditioning_image=True)
    pipe.vae.config = SimpleNamespace(scaling_factor=1.0)
    assert torch.equal(condition, enc.encode_video(pixels[:1], "v", conditioning_image=True))

    embeds, mask = enc.encode_caption("four words in total")
    assert (
        pipe.prompt_calls[-1][1] == 128
        and not pipe.prompt_calls[-1][2]["do_classifier_free_guidance"]
    )
    assert embeds.shape == (5, 3) and embeds.dtype == torch.bfloat16
    assert mask.dtype == torch.bool and mask.tolist() == [True] * 5
    assert enc.encode_caption("word " * 300)[0].shape[0] == 128
    enc.save_empty_prompt()
    cached = torch.load(tmp_path / "empty_prompt.pt", weights_only=True)
    assert cached["version"] == packs.DATA_VERSION and cached["max_sequence_length"] == 128
    assert cached["prompt_embeds"].shape == (1, 3)
    calls = len(pipe.prompt_calls)
    enc.save_empty_prompt()
    assert len(pipe.prompt_calls) == calls


def make_video(path, n_frames, *, width=16, height=8, container_format="matroska"):
    # Matroska has no usable stream duration or nb_frames; FFV1 is lossless.
    with av.open(str(path), "w", format=container_format) as output:
        stream = output.add_stream("ffv1", rate=4)
        stream.width, stream.height, stream.pix_fmt = width, height, "bgr0"
        for i in range(n_frames):
            pixels = np.full((height, width, 3), (20 * i, 50, 180), np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return path


def test_bucket_uses_duration_and_nearby_aspects_without_losing_length_variety(cfg):
    def choices(seconds, ratio):
        return {packs.choose_bucket(cfg, str(i), seconds, ratio) for i in range(64)}

    assert choices(1.0, 2.0) == {Bucket(8, 16, 5)}
    assert choices(4.0, 2.0) == {Bucket(8, 16, 5), Bucket(16, 32, 9)}
    assert choices(4.0, 0.5) == {Bucket(16, 8, 5)}
    assert choices(4.0, 1.0) == {Bucket(8, 8, 5)}
    with pytest.raises(InvalidClip):
        packs.choose_bucket(cfg, "short", 0.9, 2.0)
    assert packs.choose_bucket(cfg, "short", 0.0, 2.0, image=True).frames == 1


def test_i2v_holdout_always_uses_the_generation_bucket(cfg, tmp_path):
    cfg = replace(cfg, generation=replace(cfg.generation, width=8))
    path = make_video(tmp_path / "wide.mkv", 5)
    train = next(item(path, str(i)) for i in range(2000) if not packs._held_out(cfg, item(path, str(i))))
    val = next(item(path, str(i)) for i in range(2000) if packs._held_out(cfg, item(path, str(i))))
    assert packs.decode_training_view(cfg, train, "i2v").shape == (5, 3, 8, 16)
    assert packs.decode_training_view(cfg, val, "i2v").shape == (5, 3, 8, 8)
    serving = replace(cfg, data=replace(cfg.data, generation_bucket_probability=1.0))
    assert packs.decode_training_view(serving, train, "i2v").shape == (5, 3, 8, 8)


def test_default_task_is_image_and_prompt():
    config = load_config(Path(__file__).resolve().parents[1] / "config/train.yaml")
    assert {packs.choose_mode(config, str(i)) for i in range(256)} == {"i2v"}
    assert config.generation.bucket == Bucket(512, 512, 49)
    assert config.validation.samples >= 32 and config.validation.seeds_per_sample >= 2


@pytest.mark.parametrize(("section", "key", "value"), [
    ("data", "i2v_probability", 0),
    ("generation", "width", 320),
    ("generation", "fps", 24),
    ("validation", "guidance_scale", 3.0),
    ("validation", "seeds_per_sample", 0),
    ("validation", "holdout_percent", 100),
    ("training", "rollout_first_probability", 0.9),
    ("training", "ema_decay", 1.0),
    ("training", "cfg_delta_weight", -0.1),
])
def test_rejects_invalid_i2v_config_before_loading_models(tmp_path, section, key, value):
    source = Path(__file__).resolve().parents[1] / "config/train.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    raw[section][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_missing_duration_uses_real_timestamps_and_never_extends_eof(cfg, tmp_path):
    path = make_video(tmp_path / "missing-duration.mkv", 5)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        assert stream.duration is None and not stream.frames
    window = probe_video(path, None, None, 2.0)
    assert window.last == pytest.approx(1.0)
    video = packs.decode_training_view(cfg, item(path), "i2v")
    assert tuple(video.shape) == (5, 3, 8, 16)
    assert (video[1:, 0] > video[:-1, 0]).all()
    assert torch.equal(video, packs.decode_training_view(cfg, item(path), "i2v"))
    # Even lying headers cannot cause the last RGB frame to fill an uncovered tail.
    with pytest.raises(InvalidClip, match="cover"):
        decode_clip(path, Bucket(8, 16, 9), 4, "lying", window=VideoWindow(0, 2, 2, 1))


def test_image_view_works_on_one_frame_and_uses_serving_rgb_range(cfg, tmp_path):
    path = make_video(tmp_path / "one.mkv", 1)
    with pytest.raises(InvalidClip):
        packs.decode_training_view(cfg, item(path), "t2v")
    image = packs.decode_training_view(cfg, item(path), "image")
    height, width = image.shape[-2:]
    first = Image.fromarray(np.full((8, 16, 3), (0, 50, 180), np.uint8))
    expected = VideoProcessor(vae_scale_factor=1).preprocess(first, height=height, width=width)
    assert image.shape[0] == 1 and torch.equal(image, expected)


def test_scene_is_clipped_to_actual_window_and_not_neighboring_content(tmp_path):
    path = make_video(tmp_path / "scenes.avi", 9, container_format="avi")
    assert probe_video(path, 0.5, 1.65, 1.0).last == pytest.approx(1.5)
    scene = decode_clip(path, Bucket(8, 16, 5), 4, "scene", 0.5, 1.75)
    expected = torch.arange(2, 7).float().mul(20).div(255).mul(2).sub(1)
    assert torch.equal(scene[:, 0, 0, 0], expected)
    with pytest.raises(InvalidClip):
        decode_clip(path, Bucket(8, 16, 5), 4, "short-scene", 0.5, 1.0)


def test_phone_display_rotation_applies_before_aspect_selection_and_crop(
    cfg, tmp_path, monkeypatch
):
    path = make_video(tmp_path / "phone.mkv", 5)
    timed = media._timed_frames
    rgb = np.zeros((8, 16, 3), np.uint8)
    rgb[:, :8, 0] = 255

    def rotated(*args):
        for timestamp, frame in timed(*args):
            yield (
                timestamp,
                SimpleNamespace(
                    width=frame.width,
                    height=frame.height,
                    rotation=90,
                    to_image=lambda: Image.fromarray(rgb),
                ),
            )

    monkeypatch.setattr(media, "_timed_frames", rotated)
    decoded = packs.decode_training_view(cfg, item(path), "t2v")
    assert decoded.shape == (5, 3, 16, 8)
    assert torch.all(decoded[:, 0, :8] == -1) and torch.all(decoded[:, 0, 8:] == 1)


def test_finevideo_scenes_stay_in_same_split(cfg, tmp_path):
    youtube_id = next(
        str(i) for i in range(2000) if packs.stable_integer(f"finevideo:youtube:{i}") % 100 == 0
    )

    def scene(start, end):
        return {"timestamps": {"start_timestamp": start, "end_timestamp": end}}

    data = {
        "youtube_id": youtube_id,
        "content_metadata": {
            "description": "A bird in flight.",
            "scenes": [
                scene("00:00:00", "00:00:05"),
                scene("00:00:06", "00:00:10"),
                {"timestamps": {}},
            ],
        },
    }
    path = tmp_path / "test.parquet"
    pq.write_table(pa.table({"mp4": [b"unused"], "json": [json.dumps(data)]}), path)
    shard = SourceShard("finevideo", "shard", "repo", "rev", "test.parquet", None)
    items = list(iter_finevideo_items(shard, path, tmp_path / "samples"))
    assert len({i.sample_id for i in items}) == 2
    assert {i.split_group for i in items} == {f"finevideo:youtube:{youtube_id}"}
    assert all(i.caption == "A bird in flight." for i in items)
    enc = encoder(cfg)
    assert {enc.encode_record(i, "image", torch.zeros(1, 3, 8, 16)).split for i in items} == {
        "validation"
    }


def val_record(mode, source, tag, split="validation"):
    return {
        "sample_id": f"{source}:{tag}",
        "split_group": f"{source}:{tag}",
        "source": source,
        "mode": mode,
        "caption": "A walking dog.",
        "image_latent": torch.ones(2, 1, 4, 8) if mode == "i2v" else None,
        "height": 8, "width": 16,
        "frames": 1 if mode == "image" else 5,
        "split": split,
    }


def publish(state, source, name, records):
    path = state.path.parent / f"{name}.pt"
    torch.save({"version": packs.DATA_VERSION, "records": records}, path)
    state.register_shards(source, "rev", [(name, name, None)])
    descriptor = {
        "pack_id": name,
        "path": path,
        "sha256": packs.file_sha256(path),
        "records": len(records),
        "bytes": path.stat().st_size,
    }
    state.commit_shard_packs(source, name, [descriptor], len(records))


def test_i2v_validation_balances_sources_and_persists_after_reclamation(cfg, tmp_path):
    state = StateDB(tmp_path / "state.sqlite")
    openvid = [
        val_record("image", "openvid", "still"),
        val_record("i2v", "openvid", "leak", "train"),
    ]
    openvid += [val_record("t2v", "openvid", f"text-{i}") for i in range(8)]
    openvid += [val_record("i2v", "openvid", f"image-{i}") for i in range(4)]
    finevideo = [val_record("i2v", "finevideo", i) for i in range(4)]
    publish(state, "openvid", "first", openvid)
    publish(state, "finevideo", "second", finevideo)
    records = packs.ensure_validation_pack(cfg, state)
    assert len(records) == 4 and all(r["mode"] == "i2v" for r in records)
    assert sum(r["source"] == "finevideo" for r in records) == 2
    assert all(r["split"] == "validation" for r in records)
    expected = [r["sample_id"] for r in records]
    reversed_selection = packs._validation_videos(cfg, iter(reversed(openvid + finevideo)))
    assert [r["sample_id"] for r in reversed_selection] == expected
    for row in state.ready_packs():
        Path(row["path"]).unlink()
        state.set_pack_status(row["pack_id"], "deleted")
    state.close()
    reopened = StateDB(tmp_path / "state.sqlite")
    assert [r["sample_id"] for r in packs.ensure_validation_pack(cfg, reopened)] == expected
    with pytest.raises(ValueError, match="fixed I2V"):
        packs.ensure_validation_pack(replace(cfg, generation=replace(cfg.generation, width=8)), reopened)
    reopened.close()


def test_missing_i2v_waits_within_budget_and_never_substitutes_text(cfg, tmp_path, monkeypatch):
    state = StateDB(tmp_path / "state.sqlite")
    publish(state, "openvid", "one", [val_record("t2v", "openvid", i) for i in range(4)])
    state.register_shards("finevideo", "rev", [("future", "future.parquet", None)])
    assert packs.ensure_validation_pack(cfg, state) == []
    monkeypatch.setattr(packs, "MAX_VALIDATION_SHARDS", 1)
    with pytest.raises(RuntimeError, match="independent I2V"):
        packs.ensure_validation_pack(cfg, state)
    monkeypatch.setattr(packs, "MAX_VALIDATION_SHARDS", 32)
    state.set_shard_status("finevideo", "future", "deleted")
    with pytest.raises(RuntimeError, match="independent I2V"):
        packs.ensure_validation_pack(cfg, state)
    assert not (tmp_path / "validation.pt").exists()
    state.close()


def test_validation_requires_independent_captioned_examples_at_serving_size(cfg):
    first = val_record("i2v", "finevideo", "scene1")
    second = dict(first, sample_id="finevideo:scene2")
    invalid = [
        dict(val_record("i2v", "openvid", "wide"), width=32),
        dict(val_record("i2v", "openvid", "short"), frames=1),
        dict(val_record("i2v", "openvid", "silent"), caption="  "),
        dict(val_record("i2v", "openvid", "missing"), image_latent=None),
    ]
    selected = packs._validation_videos(cfg, iter([first, second, *invalid]))
    assert len(selected) == 1 and selected[0]["split_group"] == first["split_group"]


def test_legacy_artifacts_fail_without_being_overwritten(cfg, tmp_path):
    enc = encoder(cfg)
    state = StateDB(tmp_path / "state.sqlite")
    for name in ("validation.pt", "pack.pt", "empty_prompt.pt"):
        path = tmp_path / name
        torch.save({"version": 1, "records": []}, path)
        digest = packs.file_sha256(path)
        with pytest.raises(ValueError, match="fresh workspace"):
            if name == "empty_prompt.pt":
                enc.save_empty_prompt()
            elif name == "validation.pt":
                packs.ensure_validation_pack(cfg, state)
            else:
                packs.load_pack(path)
        assert packs.file_sha256(path) == digest
    state.close()


def make_shard(tmp_path):
    path = tmp_path / "input.tar"
    video_path = make_video(tmp_path / "sample.mkv", 5)
    with tarfile.open(path, "w") as archive:
        for name, data in [
            ("bad.mp4", b"invalid media"),
            ("bad.json", b'{"caption":"A damaged video."}'),
            ("blank.mp4", video_path.read_bytes()),
            ("good.mp4", video_path.read_bytes()),
            ("good.json", b'{"caption":"A kite flies."}'),
        ]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return SourceShard("openvid", "test", "repo", "rev", "input.tar", None), path


@pytest.mark.parametrize("failure", [None, "encoder", "disk"])
def test_shard_commits_only_on_success_and_logs_only_media_rejections(
    cfg, tmp_path, monkeypatch, failure
):
    cfg = replace(
        cfg,
        data=replace(
            cfg.data, image_view_weight=0, t2v_probability=0, i2v_probability=1, pack_target_mb=0
        ),
    )
    state = StateDB(tmp_path / "state.sqlite")
    shard, raw = make_shard(tmp_path)
    state.register_shards("openvid", "rev", [(shard.shard_id, "input.tar", None)])
    monkeypatch.setattr(packs, "download_next_shard", lambda *_: (shard, raw))
    pipe = TinyPipe()
    if failure:

        def fail(*args, **kwargs):
            raise torch.OutOfMemoryError("encoder OOM")

        if failure == "encoder":
            monkeypatch.setattr(pipe.vae, "encode", fail)
        else:
            save = torch.save

            def disk_full(payload, handle):
                if "shard_id" in payload:
                    handle.write(b"partial")
                    raise OSError("disk full")
                return save(payload, handle)

            monkeypatch.setattr(torch, "save", disk_full)
        with pytest.raises(torch.OutOfMemoryError if failure == "encoder" else OSError):
            packs.encode_source_shard(cfg, state, pipe, torch.device("cpu"), torch.bfloat16)
        assert raw.exists() and not state.ready_packs()
        assert not list((tmp_path / "packs").iterdir())
        assert state.get_metadata("source_accepted_counts") is None
        state.recover()
        assert state.next_planned_shard("openvid")["shard_id"] == shard.shard_id
    else:
        assert packs.encode_source_shard(cfg, state, pipe, torch.device("cpu"), torch.bfloat16) == 1
        assert not raw.exists() and state.get_metadata("source_accepted_counts")["openvid"] == 1
        (record,) = packs.load_pack(Path(state.ready_packs()[0]["path"]))
        assert record["caption"] == "A kite flies." and record["image_latent"].shape[1] == 1
    rejections = [
        json.loads(line) for line in (tmp_path / "logs/rejections.jsonl").read_text().splitlines()
    ]
    assert [r["sample_id"] for r in rejections] == ["openvid:test:bad", "openvid:test:blank"]
    assert "nonempty caption" in rejections[1]["error"]
    state.close()
