from dataclasses import replace
from pathlib import Path

import torch

from ltx09b.checkpoint import TrainingCursor
from ltx09b.config import load_config
from ltx09b.packs import DATA_VERSION
from ltx09b.state import StateDB
from ltx09b.trainer import DistillationTrainer


def test_short_packs_do_not_each_trigger_validation_or_drop_tail_at_limit(tmp_path):
    cfg = load_config(Path(__file__).resolve().parents[1] / "config/train.yaml")
    obj = DistillationTrainer.__new__(DistillationTrainer)
    obj.config = replace(
        cfg,
        training=replace(
            cfg.training,
            max_updates=3,
            gradient_accumulation=2,
            log_every=100,
            validate_every=10,
            checkpoint_every=2,
        ),
    )
    obj.state = StateDB(tmp_path / "db")
    obj.cursor = TrainingCursor()
    obj.student = torch.nn.Linear(1, 1)
    obj.optimizer = torch.optim.AdamW(obj.student.parameters())
    obj.scheduler = torch.optim.lr_scheduler.LambdaLR(obj.optimizer, lambda _: 1)
    obj.compute_loss = lambda record: {"loss": obj.student.weight.square().mean()}
    saved, evaluated = [], []
    obj._checkpoint = lambda: saved.append(
        (obj.cursor.update, obj.cursor.pack_id, obj.cursor.record_offset)
    )
    obj.validate = lambda: evaluated.append(obj.cursor.update)
    obj._backup_workspace = lambda: None
    try:
        for key, n in [("a", 2), ("b", 6)]:
            path = tmp_path / (key + ".pt")
            torch.save({"version": DATA_VERSION, "records": [{"split": "train"}] * n}, path)
            obj.state.add_pack(key, "test", "shard", path, "test", n, path.stat().st_size)
            done = obj.train_pack(obj.state.get_pack(key))
            assert done == (key == "b")
        assert saved == [(2, "b", 2), (3, "b", 4)]
        assert evaluated == [2, 3]
        assert obj.state.get_pack("a")["status"] == "consumed_pending_checkpoint"
        assert obj.state.get_pack("b")["status"] == "leased"
    finally:
        obj.state.close()
