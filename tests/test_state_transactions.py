from dataclasses import replace
from pathlib import Path

import pytest

from ltx09b.config import load_config
from ltx09b.state import StateDB


def test_shard_pack_commit_and_checkpoint_reconciliation(tmp_path):
    state = StateDB(tmp_path / "state.sqlite")
    state.register_shards(
        "openvid",
        "revision-a",
        [("000", "train/000.tar", "abc")],
    )
    pack_path = tmp_path / "pack.pt"
    pack_path.write_bytes(b"pack")
    state.commit_shard_packs(
        "openvid",
        "000",
        [
            {
                "pack_id": "pack-0",
                "path": pack_path,
                "sha256": "hash",
                "records": 8,
                "bytes": 4,
            }
        ],
        accepted_records=8,
    )
    assert state.ready_packs()[0]["pack_id"] == "pack-0"

    state.set_pack_status("pack-0", "leased")
    state.reconcile_checkpoint(3, [], "pack-0")
    assert state.get_pack("pack-0")["status"] == "ready"

    state.set_pack_status("pack-0", "consumed_pending_checkpoint", 4)
    state.reconcile_checkpoint(3, [], None)
    assert state.get_pack("pack-0")["status"] == "ready"

    state.set_pack_status("pack-0", "consumed_pending_checkpoint", 4)
    state.reconcile_checkpoint(4, ["pack-0"], None)
    assert state.get_pack("pack-0")["status"] == "reclaimable"
    state.close()


def test_metadata_roundtrip(tmp_path):
    state = StateDB(tmp_path / "state.sqlite")
    state.set_metadata("value", {"a": 1})
    assert state.get_metadata("value") == {"a": 1}
    state.close()


def test_fresh_start_never_adopts_legacy_packs_or_weights(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root))
    from train import bind_run

    base = load_config(root / "config/train.yaml")
    cfg = replace(base, project=replace(base.project, workspace=tmp_path),
                  student=replace(base.student, initialization_path=tmp_path / "initial_student"))
    state = StateDB(tmp_path / "state.sqlite")
    try:
        old = tmp_path / "validation.pt"
        old.write_bytes(b"old, do not overwrite")
        with pytest.raises(RuntimeError, match="Incompatible"):
            bind_run(cfg, state)
        assert old.read_bytes() == b"old, do not overwrite"
        assert state.get_metadata("training_digest") is None
        old.unlink()
        bind_run(cfg, state)
        bind_run(cfg, state)
        assert state.get_metadata("training_digest") == cfg.digest()
        changed = replace(cfg, training=replace(cfg.training, rollout_probability=0))
        with pytest.raises(RuntimeError, match="Incompatible"):
            bind_run(changed, state)
    finally:
        state.close()
