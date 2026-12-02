"""Persist completed analysis snapshots; never store the uploaded image itself."""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from chequeguard.core.errors import StorageError
from chequeguard.decision import Classification

from .database import Database


@dataclass(frozen=True)
class AnalysisSummary:
    id: str
    created_at: str
    classification: Classification


@dataclass(frozen=True)
class SavedAnalysis:
    summary: AnalysisSummary
    evidence: dict[str, Any]


@dataclass(frozen=True)
class AnalysisHistory:
    database: Database

    def save(self, evidence: dict[str, Any]) -> SavedAnalysis:
        summary = AnalysisSummary(uuid4().hex, datetime.now(timezone.utc).isoformat(),
                                  Classification(evidence["decision"]["classification"]))
        data = json.dumps(evidence, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self.database.transaction() as connection:
            connection.execute("INSERT INTO analysis_results VALUES (?, ?, ?, ?)",
                               (summary.id, summary.created_at, summary.classification, data))
        return SavedAnalysis(summary, evidence)

    def list(self, *, offset: int = 0, limit: int = 20) -> tuple[AnalysisSummary, ...]:
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("Invalid history page")
        with self.database.connection(readonly=True) as connection:
            rows = connection.execute("""
                SELECT id, created_at, classification FROM analysis_results
                ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?
            """, (limit, offset)).fetchall()
        return tuple(AnalysisSummary(row["id"], row["created_at"], Classification(row["classification"])) for row in rows)

    def get(self, analysis_id: str) -> SavedAnalysis | None:
        with self.database.connection(readonly=True) as connection:
            row = connection.execute("SELECT * FROM analysis_results WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            return None
        try:
            evidence = json.loads(row["evidence_json"])
            if evidence["version"] != 1 or evidence["decision"]["classification"] != row["classification"]:
                raise ValueError("Unexpected snapshot version or verdict")
        except (ValueError, KeyError, TypeError) as exc:
            raise StorageError("Analysis evidence is not readable") from exc
        return SavedAnalysis(AnalysisSummary(row["id"], row["created_at"], Classification(row["classification"])), evidence)
