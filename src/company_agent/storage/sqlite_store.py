"""SQLite WAL 统一持久化存储（会话历史、反馈闭环与查询可观测性）（L2 业务级注释）。

核心工程设计：
    1. **WAL 并发安全**：启用 `PRAGMA journal_mode=WAL` + `foreign_keys=ON` + `busy_timeout=5000`，
       并配合模块级写锁，在 FastAPI 多线程并发与 Streamlit 热刷新场景下彻底避免 `database is locked`；
    2. **会话与证据完整落盘**：将多轮对话正文、推理时间轴 `steps`、SQL/全量 `sql_rows`、AST 沙箱结果、
       研报角标来源与追问胶囊完整序列化入库，浏览器 F5 刷新或服务重启后无损恢复；
    3. **LLMOps 反馈与监控闭环**：
       - `feedback_logs` 按 `msg_id` 幂等 UPSERT，记录 👍/👎 与对应问题、SQL、延迟，便于 Bad-Case 回放与迭代；
       - `query_traces` 记录每次请求的节点耗时、并发模式、Token 与重试次数，为可观测性统计提供真实数据支撑。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from company_agent.config import PROJECT_ROOT


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StateStore:
    """面向 CompanyAgent 的轻量 SQLite 持久化引擎（零外部数据库依赖）。"""

    def __init__(self, db_path: Path | str | None = None) -> None:
        default_path = PROJECT_ROOT / "data" / "state" / "company_agent_state.db"
        self.db_path = Path(db_path) if db_path is not None else default_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    chat_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    msg_id TEXT PRIMARY KEY,
                    chat_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (chat_id) REFERENCES conversations(chat_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_messages_chat_seq ON messages(chat_id, seq);

                CREATE TABLE IF NOT EXISTS feedback_logs (
                    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    msg_id TEXT NOT NULL UNIQUE,
                    chat_id TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    question TEXT NOT NULL DEFAULT '',
                    answer_preview TEXT NOT NULL DEFAULT '',
                    query_type TEXT NOT NULL DEFAULT '',
                    sql_executed TEXT,
                    latency_ms REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_chat ON feedback_logs(chat_id);

                CREATE TABLE IF NOT EXISTS query_traces (
                    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT,
                    question TEXT NOT NULL,
                    query_type TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    tool_latency_ms REAL,
                    parallel_tools INTEGER NOT NULL DEFAULT 1,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    active_tools_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_traces_created ON query_traces(created_at DESC);
                """
            )

    # ------------------------------------------------------------------
    # 会话与消息持久化（CRUD）
    # ------------------------------------------------------------------
    def list_conversations(self, limit: int = 50) -> list[dict[str, Any]]:
        """按最近活跃时间倒序返回会话摘要列表。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.chat_id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.msg_id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON c.chat_id = m.chat_id
                GROUP BY c.chat_id
                HAVING COUNT(m.msg_id) > 0
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_conversation_messages(self, chat_id: str) -> list[dict[str, Any]]:
        """加载指定会话的完整消息列表（还原 steps / sql_rows / calc_results / citations / feedback）。"""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.msg_id, m.role, m.content, m.meta_json, m.created_at, f.rating
                FROM messages m
                LEFT JOIN feedback_logs f ON m.msg_id = f.msg_id
                WHERE m.chat_id = ?
                ORDER BY m.seq ASC, m.created_at ASC
                """,
                (chat_id,),
            ).fetchall()

        out: list[dict[str, Any]] = []
        for r in rows:
            try:
                meta = json.loads(r["meta_json"] or "{}")
            except Exception:
                meta = {}
            msg: dict[str, Any] = {
                "id": r["msg_id"],
                "role": r["role"],
                "content": r["content"],
                **meta,
            }
            if r["rating"] is not None:
                msg["feedback_rating"] = int(r["rating"])
            out.append(msg)
        return out

    def upsert_message(
        self,
        *,
        chat_id: str,
        msg_id: str,
        role: str,
        content: str,
        meta: dict[str, Any] | None = None,
        title: str | None = None,
    ) -> None:
        """写入或更新单条消息，自动维护会话标题与最近活跃时间戳。"""
        now = _utc_now_iso()
        clean_title = (title or content.replace("\n", " ").strip())[:60] or "新对话"
        meta_str = json.dumps(meta or {}, ensure_ascii=False, default=str)

        with self._write_lock, self._connect() as conn:
            existing_chat = conn.execute(
                "SELECT chat_id FROM conversations WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if existing_chat is None:
                conn.execute(
                    "INSERT INTO conversations(chat_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (chat_id, clean_title, now, now),
                )
            else:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE chat_id = ?",
                    (now, chat_id),
                )

            existing_msg = conn.execute(
                "SELECT seq FROM messages WHERE msg_id = ?",
                (msg_id,),
            ).fetchone()
            if existing_msg is not None:
                conn.execute(
                    "UPDATE messages SET content = ?, meta_json = ? WHERE msg_id = ?",
                    (content, meta_str, msg_id),
                )
            else:
                max_seq_row = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM messages WHERE chat_id = ?",
                    (chat_id,),
                ).fetchone()
                next_seq = int(max_seq_row["max_seq"]) + 1 if max_seq_row else 1
                conn.execute(
                    """
                    INSERT INTO messages(msg_id, chat_id, seq, role, content, meta_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (msg_id, chat_id, next_seq, role, content, meta_str, now),
                )

    def delete_conversation(self, chat_id: str) -> bool:
        """彻底删除指定会话及其所有消息与关联反馈。"""
        with self._write_lock, self._connect() as conn:
            conn.execute("DELETE FROM feedback_logs WHERE chat_id = ?", (chat_id,))
            cur = conn.execute("DELETE FROM conversations WHERE chat_id = ?", (chat_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # 用户反馈闭环（thumbs up/down 落库）
    # ------------------------------------------------------------------
    def upsert_feedback(
        self,
        *,
        msg_id: str,
        chat_id: str,
        rating: int,
        question: str = "",
        answer_preview: str = "",
        query_type: str = "",
        sql_executed: str | None = None,
        latency_ms: float | None = None,
    ) -> None:
        """幂等写入或更新单条回复的用户反馈（1=点赞，0=点踩）。"""
        now = _utc_now_iso()
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_logs(
                    msg_id, chat_id, rating, question, answer_preview,
                    query_type, sql_executed, latency_ms, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(msg_id) DO UPDATE SET
                    rating = excluded.rating,
                    question = CASE WHEN excluded.question != '' THEN excluded.question ELSE feedback_logs.question END,
                    answer_preview = CASE WHEN excluded.answer_preview != '' THEN excluded.answer_preview ELSE feedback_logs.answer_preview END,
                    query_type = CASE WHEN excluded.query_type != '' THEN excluded.query_type ELSE feedback_logs.query_type END,
                    sql_executed = COALESCE(excluded.sql_executed, feedback_logs.sql_executed),
                    latency_ms = COALESCE(excluded.latency_ms, feedback_logs.latency_ms),
                    updated_at = excluded.updated_at
                """,
                (
                    msg_id,
                    chat_id,
                    int(rating),
                    question[:1000],
                    answer_preview[:500],
                    query_type,
                    sql_executed,
                    latency_ms,
                    now,
                    now,
                ),
            )

    def delete_feedback(self, msg_id: str) -> bool:
        """用户取消点赞/踩时移除对应反馈记录。"""
        with self._write_lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM feedback_logs WHERE msg_id = ?", (msg_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # 查询链路可观测性（Latency / Token / 并发提速 / Bad-Case）
    # ------------------------------------------------------------------
    def record_query_trace(
        self,
        *,
        question: str,
        query_type: str,
        latency_ms: float,
        chat_id: str | None = None,
        tool_latency_ms: float | None = None,
        parallel_tools: bool = True,
        total_tokens: int = 0,
        retry_count: int = 0,
        active_tools: list[str] | None = None,
    ) -> None:
        """落盘单次 Agent 执行指标，用于延迟/并发收益与拦截率统计。"""
        now = _utc_now_iso()
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO query_traces(
                    chat_id, question, query_type, latency_ms, tool_latency_ms,
                    parallel_tools, total_tokens, retry_count, active_tools_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chat_id,
                    question[:1000],
                    query_type,
                    round(float(latency_ms), 2),
                    round(float(tool_latency_ms), 2) if tool_latency_ms is not None else None,
                    1 if parallel_tools else 0,
                    int(total_tokens),
                    int(retry_count),
                    json.dumps(active_tools or [], ensure_ascii=False),
                    now,
                ),
            )

    def get_observability_summary(self, recent_limit: int = 10) -> dict[str, Any]:
        """聚合会话规模、平均延迟、并发模式分布、CRAG 重试、OOD 拦截与用户满意度。"""
        with self._connect() as conn:
            conv_count = int(conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0])
            trace_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_queries,
                    ROUND(AVG(latency_ms), 1) AS avg_latency_ms,
                    ROUND(AVG(CASE WHEN parallel_tools = 1 THEN tool_latency_ms END), 1) AS avg_parallel_tool_ms,
                    ROUND(AVG(CASE WHEN parallel_tools = 0 THEN tool_latency_ms END), 1) AS avg_serial_tool_ms,
                    SUM(CASE WHEN query_type = 'out_of_domain' THEN 1 ELSE 0 END) AS ood_blocked_count,
                    SUM(CASE WHEN retry_count > 0 THEN 1 ELSE 0 END) AS crag_retry_queries,
                    SUM(total_tokens) AS total_tokens
                FROM query_traces
                """
            ).fetchone()
            fb_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_feedback,
                    SUM(CASE WHEN rating = 1 THEN 1 ELSE 0 END) AS thumbs_up,
                    SUM(CASE WHEN rating = 0 THEN 1 ELSE 0 END) AS thumbs_down
                FROM feedback_logs
                """
            ).fetchone()
            recent_traces = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT question, query_type, latency_ms, tool_latency_ms, parallel_tools, retry_count, created_at
                    FROM query_traces
                    ORDER BY trace_id DESC
                    LIMIT ?
                    """,
                    (recent_limit,),
                ).fetchall()
            ]
            recent_bad_cases = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT msg_id, chat_id, question, query_type, latency_ms, updated_at
                    FROM feedback_logs
                    WHERE rating = 0
                    ORDER BY updated_at DESC
                    LIMIT 5
                    """
                ).fetchall()
            ]

        total_fb = int(fb_stats["total_feedback"] or 0)
        up = int(fb_stats["thumbs_up"] or 0)
        down = int(fb_stats["thumbs_down"] or 0)
        satisfaction = round(up / total_fb * 100.0, 1) if total_fb > 0 else None

        return {
            "conversations_count": conv_count,
            "total_queries": int(trace_stats["total_queries"] or 0),
            "avg_latency_ms": trace_stats["avg_latency_ms"] or 0.0,
            "avg_parallel_tool_ms": trace_stats["avg_parallel_tool_ms"],
            "avg_serial_tool_ms": trace_stats["avg_serial_tool_ms"],
            "ood_blocked_count": int(trace_stats["ood_blocked_count"] or 0),
            "crag_retry_queries": int(trace_stats["crag_retry_queries"] or 0),
            "total_tokens": int(trace_stats["total_tokens"] or 0),
            "feedback": {
                "total": total_fb,
                "thumbs_up": up,
                "thumbs_down": down,
                "satisfaction_pct": satisfaction,
            },
            "recent_traces": recent_traces,
            "recent_bad_cases": recent_bad_cases,
        }

