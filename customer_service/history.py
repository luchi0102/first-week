"""Streamlit 智能客服的持久化对话记录（SQLite）。"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

CN_TZ = timezone(timedelta(hours=8))


def now_text() -> str:
    return datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _title_from_question(question: str, limit: int = 24) -> str:
    title = " ".join(question.strip().split())
    return title if len(title) <= limit else title[: limit - 1] + "…"


class ConversationStore:
    """负责会话、消息和引用的持久化，应用刷新或重启后记录仍然存在。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=20)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _initialize(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS conversations (
                        conversation_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        source TEXT NOT NULL DEFAULT 'Streamlit 智能客服'
                    );
                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id TEXT NOT NULL
                            REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                        content TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        elapsed_seconds REAL,
                        references_json TEXT
                    );
                    CREATE INDEX IF NOT EXISTS idx_messages_conversation
                        ON messages(conversation_id, id);
                    """
                )
        finally:
            conn.close()

    def create_conversation(
        self,
        title: str | None = None,
        conversation_id: str | None = None,
        source: str = "Streamlit 智能客服",
        created_at: str | None = None,
    ) -> str:
        conversation_id = conversation_id or uuid.uuid4().hex[:10]
        stamp = created_at or now_text()
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO conversations"
                    " (conversation_id, title, created_at, updated_at, source)"
                    " VALUES (?, ?, ?, ?, ?)",
                    (conversation_id, title or "新对话", stamp, stamp, source),
                )
        finally:
            conn.close()
        return conversation_id

    def append_turn(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        hits: list[dict[str, Any]],
        elapsed_seconds: float,
    ) -> None:
        stamp = now_text()
        conn = self._connect()
        try:
            with conn:
                row = conn.execute(
                    "SELECT title FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"会话不存在：{conversation_id}")
                conn.execute(
                    "INSERT INTO messages"
                    " (conversation_id, role, content, created_at, elapsed_seconds, references_json)"
                    " VALUES (?, 'user', ?, ?, NULL, NULL)",
                    (conversation_id, question, stamp),
                )
                conn.execute(
                    "INSERT INTO messages"
                    " (conversation_id, role, content, created_at, elapsed_seconds, references_json)"
                    " VALUES (?, 'assistant', ?, ?, ?, ?)",
                    (
                        conversation_id,
                        answer,
                        stamp,
                        round(float(elapsed_seconds), 3),
                        json.dumps(hits, ensure_ascii=False),
                    ),
                )
                new_title = (
                    _title_from_question(question)
                    if row["title"] in (None, "", "新对话")
                    else row["title"]
                )
                conn.execute(
                    "UPDATE conversations SET title = ?, updated_at = ?"
                    " WHERE conversation_id = ?",
                    (new_title, stamp, conversation_id),
                )
        finally:
            conn.close()

    def list_conversations(self) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT
                    c.conversation_id, c.title, c.created_at, c.updated_at, c.source,
                    COUNT(m.id) AS message_count,
                    SUM(CASE WHEN m.role = 'user' THEN 1 ELSE 0 END) AS turn_count,
                    (
                        SELECT m2.content FROM messages m2
                        WHERE m2.conversation_id = c.conversation_id
                        ORDER BY m2.id DESC LIMIT 1
                    ) AS last_message
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.conversation_id
                GROUP BY c.conversation_id
                ORDER BY c.updated_at DESC, c.rowid DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if row is None:
                return None
            messages = conn.execute(
                "SELECT id, role, content, created_at, elapsed_seconds, references_json"
                " FROM messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
            result = dict(row)
            result["messages"] = [
                {
                    "id": message["id"],
                    "role": message["role"],
                    "content": message["content"],
                    "created_at": message["created_at"],
                    "elapsed_seconds": message["elapsed_seconds"],
                    "references": json.loads(message["references_json"] or "[]"),
                }
                for message in messages
            ]
            return result
        finally:
            conn.close()

    def get_history(
        self, conversation_id: str, max_turns: int = 3
    ) -> list[dict[str, str]]:
        """返回最近若干轮对话，供生成时理解指代，不把历史当作知识来源。"""
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT role, content FROM messages
                WHERE conversation_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (conversation_id, max_turns * 2),
            ).fetchall()
            return [
                {"role": row["role"], "content": row["content"]}
                for row in reversed(rows)
            ]
        finally:
            conn.close()

    def delete_conversation(self, conversation_id: str) -> bool:
        conn = self._connect()
        try:
            with conn:
                cursor = conn.execute(
                    "DELETE FROM conversations WHERE conversation_id = ?",
                    (conversation_id,),
                )
                return cursor.rowcount > 0
        finally:
            conn.close()

    def stats(self) -> dict[str, int]:
        conn = self._connect()
        try:
            conversations = int(
                conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            )
            questions = int(
                conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE role = 'user'"
                ).fetchone()[0]
            )
            return {"conversations": conversations, "questions": questions}
        finally:
            conn.close()
