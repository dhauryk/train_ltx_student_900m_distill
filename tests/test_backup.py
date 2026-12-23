import json
from dataclasses import replace
from pathlib import Path

from ltx09b.backup import (
    backup_workspace,
    iter_workspace_files,
    last_backup_step,
    retry_workspace_backup,
)
from ltx09b.config import load_config
from ltx09b.state import StateDB


class FakeHub:
    def __init__(self, remote=None):
        self.remote = set(remote or [])
        self.uploads = []
        self.deleted = []
        self.squashed = 0
        self.whoami_calls = 0

    def whoami(self):
        self.whoami_calls += 1
        return {"name": "tester"}

    def auth_check(self, repo_id, repo_type=None):
        return None

    def upload_large_folder(self, repo_id, folder_path, repo_type, ignore_patterns=None, **_kwargs):
        root = Path(folder_path)
        uploaded = []
        for path in root.rglob("*"):
            if path.is_file() and ".cache" not in path.parts:
                relative = path.relative_to(root).as_posix()
                uploaded.append(relative)
                self.remote.add(relative)
        self.uploads.append((repo_id, repo_type, uploaded))

    def upload_folder(self, folder_path, path_in_repo, ignore_patterns=None, delete_patterns=None, **_kwargs):
        root = Path(folder_path)
        uploaded = []
        for relative in iter_workspace_files(root):
            remote = f"{path_in_repo}/{relative.as_posix()}"
            uploaded.append(remote)
            self.remote.add(remote)
        if delete_patterns:
            prefix = path_in_repo.rstrip("/") + "/"
            wanted = set(uploaded)
            stale = [path for path in list(self.remote) if path.startswith(prefix) and path not in wanted]
            for path in stale:
                self.remote.discard(path)
                self.deleted.append(path)
        self.uploads.append((path_in_repo, uploaded))

    def list_repo_files(self, repo_id, repo_type=None):
        return sorted(self.remote)

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        for operation in operations:
            self.remote.discard(operation.path_in_repo)
            self.deleted.append(operation.path_in_repo)

    def super_squash_history(self, repo_id, repo_type=None, commit_message=None):
        self.squashed += 1


def _config(tmp_path):
    base = load_config(Path(__file__).resolve().parents[1] / "config/train.yaml")
    return replace(base, project=replace(base.project, workspace=tmp_path))


def _seed_workspace(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "cache").mkdir()
    (tmp_path / "raw").mkdir()
    (tmp_path / "best").mkdir()
    (tmp_path / "best" / "COMMITTED").write_text("{}", encoding="utf-8")
    (tmp_path / "validation.pt").write_bytes(b"validation")
    (tmp_path / "cache" / "token").write_text("secret", encoding="utf-8")
    xet = tmp_path / "cache" / "xet" / "staging" / "shard-session" / "xorb_metadata"
    xet.mkdir(parents=True)
    (xet / "deadbeef.mdb").write_bytes(b"tmp")
    (tmp_path / "raw" / "shard.partial").write_bytes(b"partial")
    (tmp_path / "logs" / "validation.jsonl").write_text("{}\n", encoding="utf-8")


def test_default_backup_targets_the_workspace_dataset():
    config = load_config(Path(__file__).resolve().parents[1] / "config/train.yaml")
    assert config.backup.enabled
    assert config.backup.repo_id == "dhauryk/workspace_LTX_General_Video_0.9B"
    assert config.backup.path_in_repo == "workspace"
    disabled = replace(config, backup=replace(config.backup, enabled=False))
    assert disabled.digest() == config.digest()


def test_workspace_listing_skips_secrets_and_partial_downloads(tmp_path):
    _seed_workspace(tmp_path)
    (tmp_path / "state.sqlite").write_bytes(b"sqlite")
    names = {path.as_posix() for path in iter_workspace_files(tmp_path)}
    assert "best/COMMITTED" in names
    assert "validation.pt" in names
    assert "state.sqlite" in names
    assert "cache/token" not in names
    assert "cache/xet/staging/shard-session/xorb_metadata/deadbeef.mdb" not in names
    assert "raw/shard.partial" not in names


def test_backup_replaces_remote_workspace_and_records_the_step(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    _seed_workspace(tmp_path)
    config = _config(tmp_path)
    state = StateDB(tmp_path / "state.sqlite")
    state.set_metadata("committed_step", 250)
    hub = FakeHub(remote=[".gitattributes", "workspace/old.bin", "workspace/best/COMMITTED"])
    try:
        assert backup_workspace(config, state, 250, api=hub)
        assert last_backup_step(config) == 250
        assert "workspace/best/COMMITTED" in hub.remote
        assert "workspace/validation.pt" in hub.remote
        assert "workspace/cache/token" not in hub.remote
        assert "workspace/cache/xet/staging/shard-session/xorb_metadata/deadbeef.mdb" not in hub.remote
        assert "workspace/old.bin" not in hub.remote
        assert "workspace/old.bin" in hub.deleted
        assert ".gitattributes" in hub.remote
        assert hub.squashed == 1
        assert not backup_workspace(config, state, 250, api=hub)
        assert retry_workspace_backup(config, state, 250) is False
    finally:
        state.close()
    status = json.loads((tmp_path / "logs" / "backup.json").read_text(encoding="utf-8"))
    assert status["step"] == 250


def test_backup_waits_out_hub_commit_rate_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    sleeps = []
    monkeypatch.setattr("ltx09b.backup.time.sleep", lambda seconds: sleeps.append(seconds))
    _seed_workspace(tmp_path)
    config = _config(tmp_path)
    state = StateDB(tmp_path / "state.sqlite")
    hub = FakeHub()
    original = hub.upload_folder
    calls = {"n": 0}

    def flaky_upload(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError(
                "429 Client Error: Too Many Requests. You can retry this action in 11 minutes."
            )
        return original(**kwargs)

    hub.upload_folder = flaky_upload
    try:
        assert backup_workspace(config, state, 19000, api=hub)
        assert last_backup_step(config) == 19000
        assert sleeps == [690]
    finally:
        state.close()


def test_wal_checkpoint_keeps_sqlite_readable(tmp_path):
    state = StateDB(tmp_path / "state.sqlite")
    try:
        state.set_metadata("committed_step", 250)
        state.checkpoint_wal()
        assert state.get_metadata("committed_step") == 250
    finally:
        state.close()
