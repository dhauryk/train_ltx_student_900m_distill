import hashlib
import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ltx09b.config import load_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "train.yaml"
WEIGHTS = "diffusion_pytorch_model.safetensors"


@pytest.fixture
def preview(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return importlib.import_module("generate")


@pytest.fixture
def config(tmp_path):
    base = load_config(CONFIG)
    workspace = tmp_path / "workspace"
    return replace(
        base,
        project=replace(base.project, workspace=workspace),
        student=replace(base.student, initialization_path=workspace / "initial_student"),
    )


def student(path):
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}", encoding="utf-8")
    (path / WEIGHTS).write_bytes(b"student")
    return path


def best(config, **marker):
    path = student(config.project.workspace / "best")
    (path / "COMMITTED").write_text(json.dumps(marker), encoding="utf-8")
    return path


def checkpoint(config, step, digest=None, *, legacy=False):
    path = config.project.workspace / "checkpoints" / f"step_{step:09d}"
    student(path / "student")
    (path / "training.pt").write_bytes(b"not a pickle: generation never resumes training")
    hashes = {
        p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in path.rglob("*")
        if p.is_file()
    }
    marker = {"step": step, "config_digest": digest or config.digest()}
    if not legacy:
        marker.update(format_version=2, pack_id=None, record_offset=0)
    raw = json.dumps(marker).encode("utf-8")
    (path / "COMMITTED").write_bytes(raw)
    if not legacy:
        hashes["COMMITTED"] = hashlib.sha256(raw).hexdigest()
    (path / "hashes.json").write_text(json.dumps(hashes), encoding="utf-8")
    return path


def test_auto_prefers_matching_best_even_when_latest_is_newer(preview, config):
    path = best(config, config_digest=config.digest(), step=10, variant="ema")
    checkpoint(config, 19)
    choice, model = preview.resolve_weights(config, "auto", load_student=Path)
    assert model == path and choice.path == str(path)
    assert (choice.source, choice.step, choice.matches_run_config) == ("best", 10, True)
    assert choice.variant == "ema"
    assert preview.resolve_weights(config, "latest", load_student=Path)[0].variant == "online"


def test_fallback_is_the_newest_intact_checkpoint_and_never_recovers_transactions(
    preview,
    config,
    capsys,
):
    best(config, config_digest="other-run")
    good = checkpoint(config, 8)
    bad = checkpoint(config, 11)
    (bad / "student" / WEIGHTS).write_bytes(b"corrupt")
    root = good.parent
    (root / "LATEST").write_text(bad.name, encoding="utf-8")
    pending = [root / "step_000000020.tmp", root / "step_000000009.old"]
    for path in pending:
        path.mkdir()
        (path / "do-not-touch").write_bytes(b"in flight")
    choice, model = preview.resolve_weights(config, "auto", load_student=Path)
    assert model == good / "student" and choice.source == "latest" and choice.step == 8
    errors = capsys.readouterr().err
    assert "does not match" in errors and "integrity" in errors
    assert (root / "LATEST").read_text(encoding="utf-8") == bad.name
    assert all((path / "do-not-touch").read_bytes() == b"in flight" for path in pending)
    assert not (root / "step_000000009").exists()


def test_moved_legacy_weights_are_explicit_diagnostics_only(preview, config):
    path = best(config, config_digest="old-machine")  # Old best markers omit the step.
    latest = checkpoint(config, 4, "old-machine", legacy=True)
    initial = student(config.student.initialization_path)
    (initial / "COMMITTED").write_text("ok", encoding="utf-8")

    def unexpected_load(_):
        pytest.fail("auto must not load a mismatched model or the initialization")

    with pytest.raises(RuntimeError, match="No usable auto"):
        preview.resolve_weights(config, "auto", load_student=unexpected_load)
    for requested, expected_path, step in (("best", path, None), ("latest", latest / "student", 4)):
        choice, model = preview.resolve_weights(config, requested, load_student=Path)
        assert model == expected_path and choice.step == step
        assert choice.config_digest == "old-machine" and choice.matches_run_config is False
    choice, model = preview.resolve_weights(config, "initial", load_student=Path)
    assert model == initial and choice.source == "initial" and choice.step == 0


def test_explicit_choice_never_switches_sources_or_creates_workspace(preview, config):
    for requested in ("auto", "latest", "initial"):
        with pytest.raises(RuntimeError, match="No usable"):
            preview.resolve_weights(config, requested, load_student=Path)
    assert not config.project.workspace.exists()
    checkpoint(config, 6)
    with pytest.raises(RuntimeError, match="No usable best"):
        preview.resolve_weights(config, "best", load_student=Path)
    uncommitted = student(config.student.initialization_path)
    with pytest.raises(RuntimeError, match="No usable initial"):
        preview.resolve_weights(config, "initial", load_student=Path)
    assert not (uncommitted / "COMMITTED").exists()


def test_untrained_step_and_changed_best_marker_are_not_misattributed(preview, config):
    directory = best(config, config_digest=config.digest(), step=0)
    good = checkpoint(config, 3)
    assert preview.resolve_weights(config, "auto", load_student=Path)[0].step == 3
    marker = directory / "COMMITTED"
    marker.write_text(json.dumps({"step": 2, "config_digest": config.digest()}), encoding="utf-8")

    def replacing_load(path):
        if path == directory:
            new = directory / "next-marker"
            new.write_bytes(marker.read_bytes())  # Same contents, different publication.
            new.replace(marker)
        return path

    choice, model = preview.resolve_weights(config, "auto", load_student=replacing_load)
    assert choice.source == "latest" and model == good / "student"


def test_auto_skips_a_student_with_randomly_initialized_missing_keys(preview, config, monkeypatch):
    from diffusers import LTXVideoTransformer3DModel

    from ltx09b import model

    partial = best(config, config_digest=config.digest(), step=2)
    full = checkpoint(config, 3) / "student"

    def load(path, **kwargs):
        assert kwargs["output_loading_info"] and kwargs["local_files_only"]
        return path, {"missing_keys": ["proj_in.weight"] if path == partial else []}

    monkeypatch.setattr(LTXVideoTransformer3DModel, "from_pretrained", load)
    monkeypatch.setattr(model, "restore_student", lambda loaded: loaded)
    choice, loaded = preview.resolve_weights(config, "auto")
    assert choice.source == "latest" and loaded == full


def test_pinned_teacher_and_restored_student_share_effective_settings_and_manifest(
    preview,
    config,
    tmp_path,
    monkeypatch,
    capsys,
):
    from diffusers import LTXImageToVideoPipeline, LTXVideoTransformer3DModel, utils
    from PIL import Image

    # A real, tiny local transformer exercises the Diffusers -> restore_student boundary.
    model = LTXVideoTransformer3DModel(
        in_channels=4,
        out_channels=4,
        num_layers=1,
        num_attention_heads=2,
        attention_head_dim=8,
        cross_attention_dim=16,
        caption_channels=16,
    )
    model.register_to_config(_ltx09b_rope={"source_width": 32, "selected_heads": [1, 3]})
    folder = config.project.workspace / "best"
    model.save_pretrained(folder)
    (folder / "COMMITTED").write_text(json.dumps({"config_digest": "legacy"}), encoding="utf-8")
    image = tmp_path / "input.png"
    Image.new("RGB", (4, 4)).save(image)
    monkeypatch.setattr(preview, "load_config", lambda _: config)
    setup, calls = [], []

    class FakePipeline:
        device = "cpu"
        tokenizer_max_length = 128
        vae = SimpleNamespace(enable_tiling=lambda: None)
        scheduler = SimpleNamespace(to_json_string=lambda: '{"test_scheduler": true}')

        def to(self, device):
            assert device == "cuda"
            return self

        def __call__(self, *, image, generator, output_type, **kwargs):
            assert image.mode == "RGB" and output_type == "pil"
            calls.append((generator.initial_seed(), kwargs))
            return SimpleNamespace(frames=[[0] * kwargs["num_frames"]])

    def pipeline(model_id, **kwargs):
        setup.append((model_id, kwargs))
        pipe = FakePipeline()
        if "transformer" in kwargs:
            pipe.transformer = kwargs["transformer"]
            assert pipe.transformer.rope.heads == (1, 3)
        else:
            pipe.transformer = SimpleNamespace(to_json_string=lambda: '{"reference_teacher": true}')
        return pipe

    def export(frames, output, fps):
        assert len(frames) == fps * 2
        Path(output).write_bytes(b"tiny preview")

    monkeypatch.setattr(LTXImageToVideoPipeline, "from_pretrained", pipeline)
    monkeypatch.setattr(utils, "export_to_video", export)
    manifests = []
    for requested in ("teacher", "best"):
        output = tmp_path / f"{requested}.mp4"
        preview.main(
            [
                "--config",
                str(CONFIG),
                "--weights",
                requested,
                "--image",
                str(image),
                "--output",
                str(output),
                "--negative-prompt",
                "",
            ]
        )
        manifests.append(json.loads(output.with_suffix(".mp4.json").read_text(encoding="utf-8")))
    assert setup[0][0] == setup[1][0] == config.teacher.model_id
    common = {k: v for k, v in setup[1][1].items() if k != "transformer"}
    assert setup[0][1] == common and common["revision"] == config.teacher.revision
    assert common["cache_dir"] == config.project.workspace / "cache"
    assert calls[0] == calls[1] and calls[0][0] == config.generation.seed
    assert manifests[0]["settings"] == manifests[1]["settings"]
    for manifest, (seed, sampling) in zip(manifests, calls):
        assert manifest["video_sha256"] == hashlib.sha256(b"tiny preview").hexdigest()
        assert manifest["config"]["digest"] == config.digest()
        assert manifest["config"]["path"] == str(CONFIG)
        assert manifest["settings"]["seed"] == seed
        assert all(manifest["settings"][key] == value for key, value in sampling.items())
        assert sampling["num_inference_steps"] == 25
        assert sampling["guidance_scale"] == config.generation.guidance_scale
        assert sampling["max_sequence_length"] == min(config.data.max_caption_tokens, 128)
        assert sampling["prompt"] == config.generation.prompt and sampling["negative_prompt"] == ""
    teacher, trained = manifests
    assert (
        teacher["weights"]["path"]
        == f"{config.teacher.model_id}@{config.teacher.revision}/transformer"
    )
    assert teacher["transformer_config"]["reference_teacher"] is True
    assert trained["weights"] == {
        "source": "best",
        "path": str(folder),
        "step": None,
        "config_digest": "legacy",
        "matches_run_config": False,
        "variant": None,
    }
    assert trained["transformer_config"]["_ltx09b_rope"]["selected_heads"] == [1, 3]
    log = capsys.readouterr().out
    assert "weights=best" in log and "step=unknown" in log and "MISMATCH" in log


def test_cli_overrides_preserve_empty_strings_and_zero(preview, config):
    seed, sampling = preview.sampling_args(config, preview.parse_args([]))
    assert seed == config.generation.seed
    assert sampling["negative_prompt"] == config.generation.negative_prompt
    args = preview.parse_args(
        [
            "--weights",
            "latest",
            "--seed",
            "0",
            "--steps",
            "4",
            "--guidance-scale",
            "1",
            "--prompt",
            "",
            "--negative-prompt",
            "",
        ]
    )
    seed, settings = preview.sampling_args(config, args)
    assert (seed, settings["num_inference_steps"], settings["guidance_scale"]) == (0, 4, 1)
    assert settings["prompt"] == settings["negative_prompt"] == ""


def test_output_cannot_overwrite_training_state(preview, config, tmp_path):
    config_path, image_path = tmp_path / "train.yaml", tmp_path / "input.png"
    for path in (config.project.workspace / "best.previous" / "preview.mp4", config_path):
        with pytest.raises(ValueError, match="training artifact"):
            preview._destination(str(path), config, config_path, image_path)
    assert not config.project.workspace.exists()


@pytest.mark.parametrize("fail_at", ["video", "manifest"])
def test_failed_replacement_never_labels_new_video_with_old_weights(
    preview,
    tmp_path,
    monkeypatch,
    fail_at,
):
    from diffusers import utils

    output = tmp_path / "ab.mp4"
    sidecar = output.with_suffix(".mp4.json")
    output.write_bytes(b"old video")
    sidecar.write_bytes(b"old manifest")
    monkeypatch.setattr(
        utils, "export_to_video", lambda frames, name, fps: Path(name).write_bytes(b"new")
    )
    replace_file = Path.replace

    def failing_replace(path, target):
        if (fail_at == "video" and target == output) or (
            fail_at == "manifest" and target == sidecar and path.name == "new-manifest.json"
        ):
            raise OSError("injected replacement failure")
        return replace_file(path, target)

    monkeypatch.setattr(Path, "replace", failing_replace)
    with pytest.raises(OSError, match="injected"):
        preview._publish_preview(output, [], 25, {})
    if fail_at == "video":
        assert output.read_bytes() == b"old video" and sidecar.read_bytes() == b"old manifest"
    else:
        assert output.read_bytes() == b"new" and not sidecar.exists()
