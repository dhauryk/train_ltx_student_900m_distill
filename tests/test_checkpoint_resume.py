import copy
import json
import shutil
from pathlib import Path

import pytest
import torch
import torch.nn as nn

import ltx09b.checkpoint as checkpoint
from ltx09b.checkpoint import CheckpointManager, TrainingCursor
from ltx09b.config import load_config
from ltx09b.trainer import DistillationTrainer


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)

    def forward(self, x):
        return self.linear(x)

    def save_pretrained(self, path: Path, safe_serialization: bool = True):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "model.pt")

    @classmethod
    def from_pretrained(
        cls,
        path: Path,
        torch_dtype=None,
        local_files_only: bool = True,
    ):
        model = cls()
        model.load_state_dict(
            torch.load(path / "model.pt", map_location="cpu", weights_only=True)
        )
        return model


def components(seed: int):
    torch.manual_seed(seed)
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return model, optimizer, scheduler, scaler


def save_at(manager, parts, step, pack_id=None, offset=0):
    return manager.save(
        *parts, TrainingCursor(update=step, pack_id=pack_id, record_offset=offset), {}
    )


def tree_snapshot(root):
    return {
        p.relative_to(root): (p.read_bytes() if p.is_file() else None, p.stat().st_mtime_ns)
        for p in root.rglob("*")
    }


def update(model, optimizer, scheduler, step):
    x = torch.tensor([[step, step + 1, step + 2]], dtype=torch.float32)
    target = torch.tensor([[step / 10]], dtype=torch.float32)
    loss = torch.mean((model(x) - target) ** 2)
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)


def test_fault_injection_matches_uninterrupted_run(tmp_path):
    uninterrupted = components(7)
    for step in range(20):
        update(uninterrupted[0], uninterrupted[1], uninterrupted[2], step)

    first = components(7)
    for step in range(10):
        update(first[0], first[1], first[2], step)
    manager = CheckpointManager(tmp_path / "checkpoints", "config")
    manager.save(
        first[0],
        first[1],
        first[2],
        first[3],
        TrainingCursor(update=10),
        {"openvid_revision": "a", "finevideo_revision": "b"},
    )

    resumed = components(99)
    loaded = manager.load(
        resumed[0],
        resumed[1],
        resumed[2],
        resumed[3],
        torch.device("cpu"),
    )
    assert loaded is not None
    marker = json.loads((loaded.path / "COMMITTED").read_bytes())
    assert marker["config_digest"] == loaded.payload["config_digest"] == "config"
    assert marker["versions"] == loaded.payload["versions"]
    assert {"torch", "cuda", "diffusers", "transformers"} <= marker["versions"].keys()
    for step in range(10, 20):
        update(resumed[0], resumed[1], resumed[2], step)

    for expected, actual in zip(
        uninterrupted[0].parameters(),
        resumed[0].parameters(),
    ):
        assert torch.equal(expected, actual)


def test_ema_tracks_optimizer_updates_and_resumes_exactly(tmp_path):
    config = load_config(Path(__file__).resolve().parents[1] / "config/train.yaml")
    manager = CheckpointManager(tmp_path, config.digest())

    def make(seed):
        trainer = DistillationTrainer.__new__(DistillationTrainer)
        trainer.config = config
        trainer.cursor = TrainingCursor()
        trainer.student, trainer.optimizer, trainer.scheduler, trainer.scaler = components(seed)
        trainer.ema = copy.deepcopy(trainer.student).eval().requires_grad_(False)
        return trainer

    def advance(trainer):
        trainer.student(torch.ones(1, 3)).square().mean().backward()
        trainer._optimizer_step(1)

    live = make(23)
    advance(live)
    assert torch.equal(live.student.linear.weight, live.ema.linear.weight)
    advance(live)
    assert not torch.equal(live.student.linear.weight, live.ema.linear.weight)
    manager.save(
        live.student, live.optimizer, live.scheduler, live.scaler, live.cursor, {}, ema=live.ema,
    )
    resumed = make(1)
    loaded = manager.load(
        resumed.student, resumed.optimizer, resumed.scheduler, resumed.scaler,
        torch.device("cpu"), ema=resumed.ema,
    )
    resumed.cursor = loaded.cursor
    for _ in range(4):
        advance(live)
        advance(resumed)
        for expected, actual in zip(live.ema.parameters(), resumed.ema.parameters(), strict=True):
            assert actual.grad is None and not actual.requires_grad
            assert torch.equal(expected, actual)


def test_enabled_ema_cannot_silently_restart_from_missing_average(tmp_path):
    parts = components(3)
    manager = CheckpointManager(tmp_path, "config")
    save_at(manager, parts, 2)
    with pytest.raises(RuntimeError, match="missing EMA"):
        manager.load(*parts, torch.device("cpu"), ema=copy.deepcopy(parts[0]))


def test_same_step_checkpoint_can_be_replaced(tmp_path):
    model, optimizer, scheduler, scaler = components(3)
    manager = CheckpointManager(tmp_path / "checkpoints", "config")
    cursor = TrainingCursor(update=10, pack_id="pack-a", record_offset=4)
    manager.save(model, optimizer, scheduler, scaler, cursor, {})
    cursor.record_offset = 8
    manager.save(model, optimizer, scheduler, scaler, cursor, {})
    loaded = manager.load(
        model,
        optimizer,
        scheduler,
        scaler,
        torch.device("cpu"),
    )
    assert loaded is not None
    assert loaded.cursor.record_offset == 8


def test_read_only_missing_root_creates_nothing(tmp_path):
    root = tmp_path / "missing" / "checkpoints"
    manager = CheckpointManager(root, "config", read_only=True)
    assert manager.committed() == []
    assert manager.latest() is None
    with pytest.raises(PermissionError, match="read-only"):
        save_at(manager, components(1), 1)
    assert not root.parent.exists()


def test_read_only_validates_and_falls_back_without_recovery(tmp_path):
    writer = CheckpointManager(tmp_path, "config")
    parts = components(1)
    good = save_at(writer, parts, 1)
    bad = save_at(writer, parts, 2)
    (bad / "training.pt").write_bytes(b"corrupt")
    for suffix in (".tmp", ".old"):
        orphan = tmp_path / f"step_000000003{suffix}"
        orphan.mkdir()
        (orphan / "in-flight").write_bytes(b"writer's data")
    (tmp_path / "LATEST.tmp").write_text("pending")
    before = tree_snapshot(tmp_path)
    assert CheckpointManager(tmp_path, "config", read_only=True).latest() == good
    assert CheckpointManager(tmp_path, "wrong", read_only=True).latest() is None
    assert tree_snapshot(tmp_path) == before


def test_retention_uses_only_small_metadata_and_blocks_gc_for_legacy(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path, "config")
    parts = components(1)
    first = save_at(manager, parts, 10, "pack-a", 4)
    second = save_at(manager, parts, 20, "pack-b", 8)
    marker = json.loads((second / "COMMITTED").read_bytes())
    assert (marker["step"], marker["pack_id"], marker["record_offset"]) == (20, "pack-b", 8)

    def no_bulk_reads(*args, **kwargs):
        pytest.fail("Retention must not hash model/optimizer data or deserialize training.pt")

    with monkeypatch.context() as guard:
        guard.setattr(torch, "load", no_bulk_reads)
        guard.setattr(checkpoint, "_sha256", no_bulk_reads)
        assert manager.referenced_pack_ids() == {"pack-a", "pack-b"}
        assert manager.oldest_retained_step() == 10

        # A genuine v1 marker/manifest, including native Windows path separators.
        (first / "COMMITTED").write_text(json.dumps({"step": 10, "config_digest": "config"}))
        hashes = json.loads((first / "hashes.json").read_bytes())
        del hashes["COMMITTED"]
        (first / "hashes.json").write_text(
            json.dumps({name.replace("/", "\\"): digest for name, digest in hashes.items()})
        )
        assert manager.referenced_pack_ids() == {"pack-b"}
        assert manager.oldest_retained_step() == -1  # Even packs consumed at step 0 are safe.

    # Legacy data can still resume. The GC block lifts when it rotates out.
    legacy = tmp_path / "legacy"
    shutil.copytree(first, legacy / first.name)
    loaded = CheckpointManager(legacy, "config", read_only=True).load(*parts, torch.device("cpu"))
    assert loaded is not None and loaded.cursor.pack_id == "pack-a"
    save_at(manager, parts, 30)
    assert manager.referenced_pack_ids() == {"pack-b"}
    assert manager.oldest_retained_step() == 20


def test_damaged_marker_blocks_gc_and_is_not_resumed(tmp_path):
    manager = CheckpointManager(tmp_path, "config")
    parts = components(1)
    first = save_at(manager, parts, 1, "pack-a")
    second = save_at(manager, parts, 2, "pack-b")
    marker_path = second / "COMMITTED"
    marker = json.loads(marker_path.read_bytes())
    marker["pack_id"] = "pack-c"
    marker_path.write_text(json.dumps(marker))
    assert manager.latest() == first
    assert manager.referenced_pack_ids() == {"pack-a"}
    assert manager.oldest_retained_step() == -1


def test_publication_stays_within_two_generations_including_same_step(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path, "config")
    parts = components(1)
    original_save = parts[0].save_pretrained
    original_replace = Path.replace

    def check_slots():
        assert len([p for p in tmp_path.glob("step_*") if p.is_dir()]) <= 2

    def observed_save(*args, **kwargs):
        check_slots()  # Includes the in-progress .tmp before streaming the model.
        return original_save(*args, **kwargs)

    def observed_replace(path, target):
        check_slots()
        result = original_replace(path, target)
        check_slots()  # Includes the .old during a same-step swap.
        return result

    monkeypatch.setattr(parts[0], "save_pretrained", observed_save)
    monkeypatch.setattr(Path, "replace", observed_replace)
    a = save_at(manager, parts, 1)
    save_at(manager, parts, 1, "first", 3)
    b = save_at(manager, parts, 2)
    save_at(manager, parts, 2, "replacement", 5)
    assert manager.committed() == [a, b]
    c = save_at(manager, parts, 3)
    assert manager.committed() == [b, c]
    assert manager.referenced_pack_ids() == {"replacement"}


@pytest.mark.parametrize("next_step", [1, 2, 3])
def test_failed_save_preserves_only_good_generation(tmp_path, monkeypatch, next_step):
    manager = CheckpointManager(tmp_path, "config")
    parts = components(1)
    good = save_at(manager, parts, 1, "pack-a", 4)
    newest = save_at(manager, parts, 2)
    (newest / "student" / "model.pt").write_bytes(b"corrupt")
    original_save = torch.save

    def partial_write(obj, path, *args, **kwargs):
        if Path(path).name == "training.pt":
            Path(path).write_bytes(b"partial")
            raise OSError("disk full")
        return original_save(obj, path, *args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(torch, "save", partial_write)
        with pytest.raises(OSError, match="disk full"):
            save_at(manager, parts, next_step)
    assert manager.latest() == good
    assert manager.referenced_pack_ids() == {"pack-a"}
    assert not list(tmp_path.glob("step_*.*"))
    retried = save_at(manager, parts, next_step, "pack-new", 8)
    assert manager.latest() == retried


def test_eviction_refuses_to_guess_when_no_rollback_verifies(tmp_path):
    manager = CheckpointManager(tmp_path, "original")
    parts = components(1)
    save_at(manager, parts, 1)
    save_at(manager, parts, 2)
    other_run = CheckpointManager(tmp_path, "different")
    before = tree_snapshot(tmp_path)
    with pytest.raises(RuntimeError, match="no verified rollback"):
        save_at(other_run, parts, 3)
    assert tree_snapshot(tmp_path) == before


def test_keep_one_only_discards_previous_after_successful_publication(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path, "config", keep=1)
    parts = components(1)
    previous = save_at(manager, parts, 1)
    original_save = parts[0].save_pretrained

    def observe(*args, **kwargs):
        assert manager.latest() == previous
        return original_save(*args, **kwargs)

    monkeypatch.setattr(parts[0], "save_pretrained", observe)
    new = save_at(manager, parts, 2)
    assert manager.committed() == [new]


def test_same_step_failed_rename_rolls_back_without_restart(tmp_path, monkeypatch):
    manager = CheckpointManager(tmp_path, "config")
    parts = components(1)
    target = save_at(manager, parts, 7, "pack", 4)
    original_replace = Path.replace

    def fail_publication(path, destination):
        if path == target.with_suffix(".tmp") and destination == target:
            raise OSError("rename failed")
        return original_replace(path, destination)

    monkeypatch.setattr(Path, "replace", fail_publication)
    with pytest.raises(OSError, match="rename failed"):
        save_at(manager, parts, 7, "pack", 8)
    loaded = manager.load(*parts, torch.device("cpu"))
    assert loaded is not None and loaded.cursor.record_offset == 4
    assert not list(tmp_path.glob("step_*.*"))


@pytest.mark.parametrize("target_state", ["missing", "damaged", "published"])
def test_startup_recovers_interrupted_swap(tmp_path, target_state):
    seed = save_at(CheckpointManager(tmp_path / "source", "config"), components(1), 7, "pack", 4)
    root = tmp_path / "recovery"
    target = root / seed.name
    backup = target.with_suffix(".old")
    shutil.copytree(seed, backup)
    if target_state != "missing":
        shutil.copytree(seed, target)
        broken = target if target_state == "damaged" else backup
        (broken / "hashes.json").write_text("{}")
    temporary = target.with_suffix(".tmp")
    temporary.mkdir()
    (temporary / "training.pt").write_bytes(b"partial")
    (root / "LATEST.tmp").write_text("partial")

    restarted = CheckpointManager(root, "config")
    assert restarted.latest() == target
    assert restarted.referenced_pack_ids() == {"pack"}
    assert not backup.exists() and not temporary.exists()
    assert not (root / "LATEST.tmp").exists()
