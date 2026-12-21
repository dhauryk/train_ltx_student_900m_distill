from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


SHARD_STATES = (
    "planned",
    "downloading",
    "verified",
    "encoding",
    "packed",
    "deleted",
    "failed",
)

PACK_STATES = (
    "ready",
    "leased",
    "consumed_pending_checkpoint",
    "reclaimable",
    "deleted",
)


class StateDB:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=FULL")
        self._create_schema()

    def close(self) -> None:
        self.connection.close()

    def checkpoint_wal(self) -> None:
        # TRUNCATE folds the WAL into the main file so a copied snapshot is complete.
        self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connection:
            yield self.connection

    def _create_schema(self) -> None:
        with self.transaction() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS shards (
                    source TEXT NOT NULL,
                    shard_id TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    remote_path TEXT NOT NULL,
                    sha256 TEXT,
                    status TEXT NOT NULL,
                    local_path TEXT,
                    error TEXT,
                    updated REAL NOT NULL,
                    PRIMARY KEY (source, shard_id)
                );

                CREATE TABLE IF NOT EXISTS packs (
                    pack_id TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    shard_id TEXT NOT NULL,
                    path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    records INTEGER NOT NULL,
                    bytes INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    consumed_step INTEGER,
                    updated REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS packs_status_index
                ON packs(status, updated);
                """
            )

    def set_metadata(self, key: str, value: object) -> None:
        serialized = json.dumps(value, sort_keys=True)
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO metadata(key, value) VALUES(?, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (key, serialized),
            )

    def get_metadata(self, key: str, default: object = None) -> object:
        row = self.connection.execute(
            "SELECT value FROM metadata WHERE key=?",
            (key,),
        ).fetchone()
        return default if row is None else json.loads(row["value"])

    def register_shards(
        self,
        source: str,
        revision: str,
        shards: list[tuple[str, str, str | None]],
    ) -> None:
        now = time.time()
        with self.transaction() as connection:
            connection.executemany(
                """
                INSERT OR IGNORE INTO shards(
                    source, shard_id, revision, remote_path, sha256, status, updated
                ) VALUES(?, ?, ?, ?, ?, 'planned', ?)
                """,
                [
                    (source, shard_id, revision, remote_path, sha256, now)
                    for shard_id, remote_path, sha256 in shards
                ],
            )

    def commit_shard_packs(
        self,
        source: str,
        shard_id: str,
        packs: list[dict],
        accepted_records: int,
    ) -> None:
        now = time.time()
        with self.transaction() as connection:
            connection.executemany(
                """
                INSERT INTO packs(
                    pack_id, source, shard_id, path, sha256, records,
                    bytes, status, consumed_step, updated
                ) VALUES(?, ?, ?, ?, ?, ?, ?, 'ready', NULL, ?)
                """,
                [
                    (
                        pack["pack_id"],
                        source,
                        shard_id,
                        str(pack["path"]),
                        pack["sha256"],
                        pack["records"],
                        pack["bytes"],
                        now,
                    )
                    for pack in packs
                ],
            )
            connection.execute(
                """
                UPDATE shards SET status='packed', local_path=NULL, updated=?
                WHERE source=? AND shard_id=?
                """,
                (now, source, shard_id),
            )
            row = connection.execute(
                "SELECT value FROM metadata WHERE key='source_accepted_counts'"
            ).fetchone()
            counts = (
                {"openvid": 0, "finevideo": 0}
                if row is None
                else json.loads(row["value"])
            )
            counts[source] += accepted_records
            connection.execute(
                """
                INSERT INTO metadata(key, value)
                VALUES('source_accepted_counts', ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (json.dumps(counts, sort_keys=True),),
            )

    def next_planned_shard(self, source: str) -> sqlite3.Row | None:
        return self.connection.execute(
            """
            SELECT * FROM shards
            WHERE source=? AND status='planned'
            ORDER BY shard_id
            LIMIT 1
            """,
            (source,),
        ).fetchone()

    def set_shard_status(
        self,
        source: str,
        shard_id: str,
        status: str,
        local_path: Path | None = None,
        error: str | None = None,
    ) -> None:
        if status not in SHARD_STATES:
            raise ValueError(status)
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE shards SET status=?, local_path=?, error=?, updated=?
                WHERE source=? AND shard_id=?
                """,
                (
                    status,
                    None if local_path is None else str(local_path),
                    error,
                    time.time(),
                    source,
                    shard_id,
                ),
            )

    def add_pack(
        self,
        pack_id: str,
        source: str,
        shard_id: str,
        path: Path,
        sha256: str,
        records: int,
        size_bytes: int,
    ) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                INSERT INTO packs(
                    pack_id, source, shard_id, path, sha256, records,
                    bytes, status, consumed_step, updated
                ) VALUES(?, ?, ?, ?, ?, ?, ?, 'ready', NULL, ?)
                """,
                (
                    pack_id,
                    source,
                    shard_id,
                    str(path),
                    sha256,
                    records,
                    size_bytes,
                    time.time(),
                ),
            )

    def ready_packs(self) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM packs WHERE status='ready' ORDER BY rowid"
            )
        )

    def get_pack(self, pack_id: str) -> sqlite3.Row:
        row = self.connection.execute(
            "SELECT * FROM packs WHERE pack_id=?",
            (pack_id,),
        ).fetchone()
        if row is None:
            raise KeyError(pack_id)
        return row

    def set_pack_status(
        self,
        pack_id: str,
        status: str,
        consumed_step: int | None = None,
    ) -> None:
        if status not in PACK_STATES:
            raise ValueError(status)
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE packs SET status=?, consumed_step=?, updated=?
                WHERE pack_id=?
                """,
                (status, consumed_step, time.time(), pack_id),
            )

    def mark_checkpoint_committed(self, step: int) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE packs SET status='reclaimable', updated=?
                WHERE status='consumed_pending_checkpoint'
                  AND consumed_step <= ?
                """,
                (time.time(), step),
            )
            connection.execute(
                """
                INSERT INTO metadata(key, value) VALUES('committed_step', ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (json.dumps(step),),
            )

    def reclaimable_packs(self) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM packs WHERE status='reclaimable' ORDER BY updated"
            )
        )

    def recover(self) -> None:
        with self.transaction() as connection:
            connection.execute(
                """
                UPDATE shards SET status='planned', local_path=NULL, updated=?
                WHERE status IN ('downloading', 'verified', 'encoding')
                """,
                (time.time(),),
            )

    def reconcile_checkpoint(
        self,
        committed_step: int,
        consumed_pack_ids: list[str],
        active_pack_id: str | None,
    ) -> None:
        consumed = set(consumed_pack_ids)
        now = time.time()
        with self.transaction() as connection:
            connection.execute(
                "UPDATE packs SET status='ready', updated=? WHERE status='leased'",
                (now,),
            )
            rows = connection.execute(
                """
                SELECT pack_id, consumed_step FROM packs
                WHERE status IN (
                    'consumed_pending_checkpoint',
                    'reclaimable'
                )
                """
            ).fetchall()
            for row in rows:
                included = (
                    row["pack_id"] in consumed
                    or (
                        row["consumed_step"] is not None
                        and row["consumed_step"] <= committed_step
                    )
                )
                if included:
                    connection.execute(
                        """
                        UPDATE packs SET status='reclaimable', updated=?
                        WHERE pack_id=?
                        """,
                        (now, row["pack_id"]),
                    )
                else:
                    connection.execute(
                        """
                        UPDATE packs SET status='ready',
                            consumed_step=NULL, updated=?
                        WHERE pack_id=?
                        """,
                        (now, row["pack_id"]),
                    )
            if active_pack_id is not None:
                connection.execute(
                    """
                    UPDATE packs SET status='ready', updated=?
                    WHERE pack_id=?
                    """,
                    (now, active_pack_id),
                )
            connection.execute(
                """
                INSERT INTO metadata(key, value) VALUES('committed_step', ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value
                """,
                (json.dumps(committed_step),),
            )

    def packs_with_status(self, status: str) -> list[sqlite3.Row]:
        return list(
            self.connection.execute(
                "SELECT * FROM packs WHERE status=? ORDER BY updated",
                (status,),
            )
        )

    def all_packs(self) -> list[sqlite3.Row]:
        return list(self.connection.execute("SELECT * FROM packs"))

    def relocate_packs(self, folder: Path) -> None:
        # A host path stored in SQLite can have a different prefix inside Docker.
        with self.transaction() as connection:
            for row in connection.execute("SELECT pack_id, path FROM packs WHERE status != 'deleted'").fetchall():
                path = folder / (row["pack_id"] + ".pt")
                if str(path) != row["path"]:
                    connection.execute("UPDATE packs SET path=? WHERE pack_id=?", (str(path), row["pack_id"]))
